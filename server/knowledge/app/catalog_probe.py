"""A card's examples run as a plain reader of its source's namespace, and the fields its
source's last complete listing provided (docs/features/knowledge.md, Card examples and
field checks).

An example is a question, the facet tags it filters by, the fields it relies on, and
optionally the read that answers it and what that answer must show (docs/features/
knowledge.md, Example questions). The probe runs the examples the card shows
(`catalog_admin.shown_examples`), so each result indexes the list a reader sees. Each
read runs within PROBE_EXAMPLE_TIMEOUT_S as PROBE_SUBJECT: a viewer of the namespace alone
and of no group, so it finds what any reader of the namespace finds and nothing a mirrored
source's access lists keep to their readers. Called past the transport, it passes the
namespace's gate itself first: a collection or a restricted namespace admits only through
grants, which that viewer holds none of, so there every example is `unknown`. It calls
each op's handler without the read receipts and served keys a request records: its
answers reach no one, only their outcomes.

For each example the probe first searches the catalogue for the question (`_route`) and
records the card's place among the hits, which never flags the card: `hit_at_1` is the
share of examples whose card ranks first. It then makes the example's read
(`call_input`): its expected call, else a search of the source's own copies for the
question. A search hit counts only when it answers the question
(`knowledge_search.answering`), a `search.query` call's knowledge hits as a
`knowledge.search`'s. An example whose hits miss its expected property (one hit from the
source, unless it says otherwise), or whose read is refused for the example's sake (a 4xx
other than 429), flags the card with the reason. One the probe could not run, whose call
sets an argument its op does not take, as a later build's op may, or whose read missed
while it noted a part it could not read (`degraded`), is `unknown` and flags nothing, so
an outage of the embedder or of the mirror's evidence flags no card. A failed check of a
mirror's candidates is noted nowhere, as for any reader, so that it says nothing of what
matched; the example is `no_hit`. The probe runs when the examples change (`start`, after
the card write) and every CARD_PROBE_INTERVAL_S from the catalogue leg's probe lane
(`due`), and writes one `probe` row in the source's namespace, which holds outcomes,
reasons and places, never what a read answered.

When a full listing of a source shown to every reader of its namespace completes,
`record_fields` reads, beside the caller, the fields its live copies carry, which after
that listing are the copies of what it listed, and keeps them in a `fields` row. A field
an example relies on that the row does not hold is missing, which flags the card from the
end of that listing. An incremental turn reads only what changed, so it changes no
verdict, and a field that a few copies carry is never flagged by one. A mirrored source's
fields are never read: they would come from its mirror, which nothing leaves.

Nothing is written until every live replica runs the stats table's migration
(`catalog_stats.require_stats_fleet`).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import Any, Final, cast

from pydantic import BaseModel
from pydantic import ValidationError as ModelError

from server.auth.authz import check_authorized
from server.auth.context import current_auth_var, fanout_memo
from server.auth.jwt import AuthInfo
from server.core import request_work
from server.core.background import create_deferred_task, detached_task, register_deferred_task
from server.core.ch import query_tag, sequential_reads
from server.core.datetimes import as_aware_utc, naive_utc_now_ms
from server.core.errors import (
    AuthInsufficientError,
    BackendUnavailableError,
    LoomServerError,
    ValidationError,
    error_kind,
)
from server.knowledge.api.models_catalog import ExampleResult
from server.knowledge.api.models_knowledge import (
    KnowledgeGetInput,
    KnowledgeListInput,
    KnowledgeSearchInput,
)
from server.knowledge.app import (
    catalog_admin,
    catalog_stats,
    catalog_tags,
    document_reads,
    fetch_items,
    knowledge_search,
)
from server.knowledge.domain.catalog_card import (
    CardExample,
    ExpectedProperty,
    failing,
    is_field,
    missing,
    named_fields,
    probe_line,
)
from server.knowledge.domain.example_questions import (
    CALL_REFUSED,
    Hit,
    card_rank,
    check_property,
    hit_at_1,
    hits_of,
)
from server.knowledge.domain.sources import (
    NAMESPACE_ACCESS,
    KnowledgeSource,
    json_object,
    source_tag,
    unknown_keys,
)
from server.knowledge.store import catalog as catalog_store
from server.knowledge.store.catalog import Clocked, stat_row
from server.llm import customer
from server.memory.api.models_loom_search import SearchInput, SearchOutput
from server.observability import degradations, roots
from server.operations.base import Role

log = logging.getLogger(__name__)

ROUTE = "knowledge.catalog.probe"
FIELDS_ROUTE = "knowledge.catalog.fields"
CARD_PROBE_INTERVAL_S = 86_400  # not a setting: a card's examples run daily, and on a change
PROBE_EXAMPLE_TIMEOUT_S = 20  # not a setting: the bound of each read of one example
RANK_DEPTH = 10  # not a setting: the catalogue hits a routing read asks for
PROBE_SUBJECT = "worker:catalog-probe"
# An example's `reason` when its read missed and noted a part it could not read.
PARTIAL = "partial"
# The `reason` of a card write whose example names a card the probe's reader may be
# shown, which a look-up could not verify (`check_shown`).
CARD_SHOWN_UNVERIFIED: Final = "card_shown_unverified"
# An example's `reason` when its call sets an argument its op does not take. A write
# refuses one, so it is a key a later build's op takes, which this build cannot judge.
UNKNOWN_ARGUMENT = "unknown_argument"
# The read an example with no expected call makes: a search of the source's copies.
DEFAULT_OP = "knowledge.search"
# The reads that rank copies for a question, each of which ranks some copy for any.
_SEARCH_OPS: Final = frozenset({"search.query", "knowledge.search"})
# A `knowledge.get` call's refused `fields`, said without the names it sent.
_UNKNOWN_FIELD: Final = "fields names a field the op does not answer"
# The reason of an example whose expected call sets a value its op refuses.
_UNFIT: Final = CALL_REFUSED + ValidationError.code
# What a `knowledge.list` row shows that the property reads (`check_property`), which a
# call's `fields` cannot leave out of the probe's read.
_LIST_READ: Final = ("tags", "title", "content_preview")
_SEARCH_TOP_K: Final[int] = KnowledgeSearchInput.model_fields["top_k"].default
# The input model of each read an example may make, in `catalog_card.EXPECTED_CALL_OPS`'
# order; `_handler` holds their handlers.
CALL_INPUTS: Final[Mapping[str, type[BaseModel]]] = MappingProxyType(
    {
        "search.query": SearchInput,
        "knowledge.search": KnowledgeSearchInput,
        "knowledge.get": KnowledgeGetInput,
        "knowledge.list": KnowledgeListInput,
    }
)


@dataclass(frozen=True, slots=True)
class Probe:
    """A probe row's body: the examples it ran (their digest), each one's outcome, the
    fields missing then and whether it flags the card."""

    examples_sha256: str
    results: tuple[ExampleResult, ...]
    missing_fields: tuple[str, ...]
    failing: bool

    @property
    def hit_at_1(self) -> float | None:
        return hit_at_1(r.card_rank for r in self.results)

    def body(self) -> str:
        return json.dumps(
            {
                "examples_sha256": self.examples_sha256,
                "examples": [r.model_dump() for r in self.results],
                "missing_fields": list(self.missing_fields),
                "failing": self.failing,
                "hit_at_1": self.hit_at_1,
            },
            separators=(",", ":"),
        )

    def line(self) -> str:
        return probe_line([r.outcome for r in self.results], self.missing_fields)


def examples_sha256(examples: Sequence[CardExample]) -> str:
    """The digest of the examples a probe runs, which its row names: a row made for other
    examples, or for a list the lint has since cut, is due again. Each example is hashed
    without the fields it leaves at their default, so a field a later build adds with a
    default changes no digest of an example that leaves it unset, and a probe row either
    build wrote stays current on both."""
    dumped = [e.model_dump(mode="json", exclude_defaults=True) for e in examples]
    text = json.dumps(dumped, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def parse_probe(body: str) -> Probe | None:
    """The probe a row's body holds; None for one this build cannot read."""
    found = json_object(body)
    try:
        results = tuple(ExampleResult(**r) for r in found.get("examples") or ())
        missing_fields = tuple(str(f) for f in found.get("missing_fields") or ())
    except (ModelError, TypeError):
        return None
    return Probe(
        str(found.get("examples_sha256") or ""),
        results,
        missing_fields,
        bool(found.get("failing")),
    )


def parse_seen(body: str) -> list[str] | None:
    """The fields a `fields` row holds; None for a row that holds none it could read whole
    (a read past `catalog_store.FIELDS_READ_MAX`), which flags nothing."""
    seen = json_object(body).get("seen")
    return [str(f) for f in seen] if isinstance(seen, list) else None


def due(raw: str, newest: Clocked | None, now: datetime) -> bool:
    """Whether a card's examples (`raw`, as stored) are run now, its newest probe row being
    `newest`: a card that shows examples whose row is missing, was made for other examples,
    or is CARD_PROBE_INTERVAL_S old; a card that shows none whose row still flags it, which
    the run clears."""
    probe = parse_probe(newest[1]) if newest else None
    examples = catalog_admin.shown_examples(raw)
    if not examples:
        return probe is not None and probe.failing
    if newest is None or probe is None or probe.examples_sha256 != examples_sha256(examples):
        return True
    return now - as_aware_utc(newest[0]) >= timedelta(seconds=CARD_PROBE_INTERVAL_S)


def viewer(src: KnowledgeSource) -> AuthInfo:
    """The principal a probe searches as: viewer of the source's namespace alone, in no
    group, its role pinned so no grant raises it."""
    return AuthInfo(
        subject=PROBE_SUBJECT,
        org=src.org,
        namespaces=(src.namespace,),
        roles=(Role.VIEWER,),
        ns_roles=((src.namespace, Role.VIEWER.name.lower()),),
        is_service_account=True,
        issued_at=int(time.time()),
    )


@contextmanager
def _as_viewer(src: KnowledgeSource) -> Iterator[AuthInfo]:
    """The probe's viewer (`viewer`) bound as the current principal, with none of the
    fan-outs a principal before it resolved (`fanout_memo`, keyed without the principal);
    both are back afterwards, however the block ends."""
    auth = viewer(src)
    bound = current_auth_var.set(auth)
    resolved = fanout_memo.set(None)
    try:
        yield auth
    finally:
        fanout_memo.reset(resolved)
        current_auth_var.reset(bound)


async def _write(src: KnowledgeSource, probe: Probe) -> None:
    row = stat_row(
        src.org,
        src.namespace,
        src.source_id,
        home_namespace=src.namespace,
        source_name=src.name,
        kind="probe",
        computed_at=naive_utc_now_ms(),
        body=probe.body(),
    )
    await catalog_store.write_stats([row])


async def _card_examples(src: KnowledgeSource) -> str:
    """The card's stored examples, '[]' for a source with no card."""
    key = (src.name, src.source_id)
    card = (await catalog_store.read_shown_cards(src.org, src.namespace, [key])).get(key)
    return str((card or {}).get("examples") or "[]")


async def _seen(src: KnowledgeSource) -> list[str] | None:
    """The fields the source's last complete listing provided; None before one was read,
    and for a mirrored source."""
    if src.access != NAMESPACE_ACCESS:
        return None
    rows = await catalog_store.newest_of(src.org, src.namespace, [src.source_id], ("fields",))
    newest = rows.get((src.source_id, "fields"))
    return parse_seen(newest[1]) if newest else None


def _unknown(i: int, reason: str, rank: int | None = None) -> ExampleResult:
    """Example `i`, which the probe could not judge, noted as such."""
    degradations.partial("catalog_probe", "example_unknown", reason)
    return ExampleResult(example=i, outcome="unknown", reason=reason, card_rank=rank)


def _handler(op: str) -> Callable[[Any], Awaitable[BaseModel]]:
    """The handler of `op`, one of CALL_INPUTS, past the read receipts and served keys a
    request's call records."""
    if op == "search.query":
        from server.memory.app.loom_search.handler import handle_search  # it imports this plane

        return handle_search
    handlers: dict[str, Callable[[Any], Awaitable[BaseModel]]] = {
        "knowledge.search": knowledge_search.handle_knowledge_search,
        "knowledge.get": document_reads.handle_knowledge_get,
        "knowledge.list": document_reads.handle_knowledge_list,
    }
    return handlers[op]


def call_input(src: KnowledgeSource, example: CardExample) -> tuple[str, BaseModel]:
    """The read an example makes and its input, in the source's namespace alone: its
    expected call, with its question as `query` where the op takes one and the arguments
    set none, and a list's `fields` widened to what the property reads; else a search of
    the source's copies for the question, kept to every one of its tags, with no
    reranker, asking for as many hits as its property counts. Raises ValidationError for
    an argument the op does not take and pydantic's for a value the op refuses."""
    call = example.expected_call
    if call is None:
        op = DEFAULT_OP
        args: dict[str, Any] = {
            "query": example.query,
            "tags": [source_tag(src.name), *example.tags],
            "tags_every": True,
            "rerank": "none",
        }
        wanted = (example.expected_property or ExpectedProperty()).min_hits
        if wanted > _SEARCH_TOP_K:
            args["top_k"] = wanted
    else:
        op, args = call.op, dict(call.arguments)
        fields = CALL_INPUTS[op].model_fields
        if unknown := sorted(args.keys() - fields.keys()):
            raise ValidationError(f"the op does not take the {unknown_keys(unknown)}")
        if "query" in fields:
            args.setdefault("query", example.query)
        if op == "knowledge.list" and isinstance(read := args.get("fields"), list):
            args["fields"] = list(dict.fromkeys([*read, *_LIST_READ]))
    model = CALL_INPUTS[op]
    args |= {"org": src.org, "namespace": src.namespace}
    if "namespace_scope" in model.model_fields:
        args["namespace_scope"] = "this"
    return op, model.model_validate(args)


def check_before_read(payload: BaseModel) -> None:
    """Raise ValidationError for a `knowledge.get` input its handler refuses before it
    reads any document, recording no budget shape: `document_reads.check_items`,
    `check_fresh`, `fetch_projection` and, for a call that names no `items`,
    `check_document`."""
    if not isinstance(payload, KnowledgeGetInput):
        return
    document_reads.check_items(payload)
    document_reads.check_fresh(payload)
    try:
        document_reads.fetch_projection(payload)
    except ValidationError as e:
        # The projection's message lists the names sent; this one names the argument alone.
        raise ValidationError(_UNKNOWN_FIELD) from e
    # The handler answers a shown card's address without this check, and the card's answer
    # refuses everything the check refuses (`document_reads._card_answer`).
    if payload.items is None:
        past = payload.known_as_of is not None or payload.revision is not None
        document_reads.check_document(payload, past=past)


async def check_shown(src: KnowledgeSource, payload: BaseModel) -> None:
    """Raise ValidationError for a `knowledge.get` input its handler refuses once it reads
    the card its address names, as the probe's viewer reads it (`viewer`): a field a card
    refuses beside the address of a card that viewer is shown (`catalog_fetch.check_shown`),
    of the one document or of each item in the source's namespace. An item of another
    namespace is read only through a grant, which this does not judge. The card is read
    sequentially, as every read a card write decides by under the sources lease is; the
    viewer's principal and the notes of its read are gone again afterwards. A look-up
    that answers no card shown while it noted a part it could not read, such as a
    composite card whose namespace's reach could not be verified, proves nothing:
    BackendUnavailableError, retryable, once no read refused the input."""
    from server.knowledge.app import catalog_fetch  # catalog_fetch imports this module

    if not isinstance(payload, KnowledgeGetInput):
        return
    reads = (
        [payload]
        if payload.items is None
        else [fetch_items.item_input(payload, item) for item in payload.items]
    )
    with _as_viewer(src), degradations.scoped(), sequential_reads():
        for read in reads:
            if read.namespace == src.namespace:
                await catalog_fetch.check_shown(read)
        unread = degradations.current()
    if unread:
        raise BackendUnavailableError(
            "whether the probe's reader is shown the card an example's call names could not"
            " be read; nothing was written, so resend the call",
            reason=CARD_SHOWN_UNVERIFIED,
            retry_after_s=5,
            retryable=True,
        )


def _refusal(e: Exception) -> str | None:
    """`call_refused:<CODE>` of a read refused for the example's sake: a 4xx other than
    429, or a plain reader's PermissionError. None for one the service could not serve, a
    429, a 5xx, an access check that could not run or any other error, such as a model a
    handler builds from its own data, which proves nothing."""
    if isinstance(e, LoomServerError):
        return None if e.status_code == 429 or e.status_code >= 500 else CALL_REFUSED + e.code
    if isinstance(e, PermissionError) and not getattr(e, "unverified", False):
        return CALL_REFUSED + AuthInsufficientError.code
    return None


def _counted(op: str, payload: BaseModel, answer: BaseModel) -> list[Hit]:
    """The hits of an answer (`hits_of`) its example's property counts: a search's narrowed
    to those that answer its question (`knowledge_search.answering`), since a search ranks
    some copy for any question, however far; but every hit of a search by words alone
    (`search_mode: "lexical"`), which holds only copies that share the question's words."""
    hits = hits_of(op, answer.model_dump(mode="json"))
    if op not in _SEARCH_OPS or getattr(payload, "search_mode", None) == "lexical":
        return hits
    return knowledge_search.answering(hits)


async def _route(src: KnowledgeSource, example: CardExample) -> int | None:
    """The card's place among the catalogue hits of a search for the example's question
    in the source's namespace (`card_rank`); None when that search did not rank every card:
    it failed, ran past its time, served only the cards the question names, as when the
    embedder fails (its catalogue leg not `searched`), or answered no catalogue section, as
    before every replica runs the catalogue index's release."""
    query = SearchInput(
        org=src.org,
        namespace=src.namespace,
        query=example.query,
        sections=["catalog"],
        top_k=RANK_DEPTH,
        namespace_scope="this",
    )
    try:
        with degradations.scoped():
            async with asyncio.timeout(PROBE_EXAMPLE_TIMEOUT_S):
                out = cast(SearchOutput, await _handler("search.query")(query))
    except Exception as e:  # noqa: BLE001 — a place the probe cannot read is none; the example still runs
        degradations.partial("catalog_probe", "route_unknown", error_kind(e))
        return None
    legs = out.coverage.legs if out.coverage is not None else ()
    if out.catalog is None or not any(
        leg.leg == "catalog" and leg.state == "searched" for leg in legs
    ):
        return None
    return card_rank(out.catalog.get("results") or (), src.namespace, src.name)


async def _one(src: KnowledgeSource, i: int, example: CardExample) -> ExampleResult:
    """One example: the card's place for its question (`_route`), then its read
    (`call_input`) and whether the answer shows its expected property. A value its op
    refuses is the example's fault, as a request's 422 is; an argument its op does not
    take is a later build's, which a request would leave unread, so the example is
    `unknown`. A read that missed while it noted a part it could not read, such as a
    mirror's unread evidence, proves nothing: `unknown`."""
    rank = await _route(src, example)
    try:
        op, payload = call_input(src, example)
    except ValidationError:
        return _unknown(i, UNKNOWN_ARGUMENT, rank)
    except ModelError:
        return ExampleResult(example=i, outcome="no_hit", reason=_UNFIT, card_rank=rank)
    try:
        with degradations.scoped():
            async with asyncio.timeout(PROBE_EXAMPLE_TIMEOUT_S):
                answer = await _handler(op)(payload)
            partial = bool(degradations.current())
    except Exception as e:  # noqa: BLE001 — an example that cannot run flags nothing; the next probe runs it
        if (refused := _refusal(e)) is None:
            return _unknown(i, error_kind(e), rank)
        return ExampleResult(example=i, outcome="no_hit", reason=refused, card_rank=rank)
    prop = example.expected_property or ExpectedProperty()
    miss = check_property(_counted(op, payload, answer), prop, source_tag(src.name))
    if not miss:
        return ExampleResult(example=i, outcome="ok", card_rank=rank)
    if partial:
        return _unknown(i, PARTIAL, rank)
    return ExampleResult(example=i, outcome="no_hit", reason=miss, card_rank=rank)


async def _results(src: KnowledgeSource, examples: Sequence[CardExample]) -> list[ExampleResult]:
    """Each example run in turn as the probe's viewer, whose principal is gone again
    afterwards, however the run ends. That viewer passes the namespace's gate first, as a
    request's principal does at the transport: where it may not read, each example is
    `unknown` and none is searched."""
    if not examples:
        return []
    with _as_viewer(src) as auth:
        try:
            await check_authorized(auth, Role.VIEWER, src.org, src.namespace)
        except Exception as e:  # noqa: BLE001 — a namespace no plain reader reads flags nothing
            return [_unknown(i, error_kind(e)) for i in range(len(examples))]
        return [await _one(src, i, e) for i, e in enumerate(examples)]


async def run(src: KnowledgeSource) -> Probe | None:
    """The card's examples run now and its probe row written, with the fields missing from
    the last complete listing; a card with none writes a row that flags nothing. None,
    with nothing written, until every live replica runs the stats table's migration."""
    with query_tag(ROUTE), customer.for_org(src.org, namespace=src.namespace):
        if not await catalog_stats.require_stats_fleet():
            return None
        # A run starts right after the card write or the fields row it reads.
        with sequential_reads():
            examples = catalog_admin.shown_examples(await _card_examples(src))
            seen = await _seen(src) if examples else None
        results = await _results(src, examples)
        absent = missing(named_fields(examples), seen)
        probe = Probe(
            examples_sha256(examples),
            tuple(results),
            tuple(absent),
            failing((r.outcome for r in results), absent),
        )
        await _write(src, probe)
    if results:
        no_hit = sum(r.outcome == "no_hit" for r in results)
        log.info(
            "card probe: %d of %d examples failed, hit@1 %s", no_hit, len(results), probe.hit_at_1
        )
    return probe


async def _run_noted(src: KnowledgeSource) -> None:
    # A work bag of its own, as a worker pass binds: a search marks the bag of a read
    # that may reach a mirror, and one without a bag serves no mirror.
    request_work.begin()
    try:
        with roots.background("catalog_probe"):
            await run(src)
    except Exception as e:  # noqa: BLE001 — the catalogue leg runs a probe that wrote nothing at its next pass
        log.warning("card probe: not run after a change: %s", error_kind(e))


def start(src: KnowledgeSource) -> None:
    """The card's examples run now, beside the call that changed them, which does not wait;
    one that fails is run again by the catalogue leg, its examples having no row. The run
    belongs to no request: the caller's tail closes with its answer, and its marks are its
    own."""
    register_deferred_task(detached_task(_run_noted(src), name="catalog-probe"))


def record_fields(src: KnowledgeSource, *, read: int) -> asyncio.Task[None] | None:
    """After a full listing of `src` that completed having read `read` documents: the
    fields its live copies carry, read beside the caller, which does not wait, and kept in
    a `fields` row; then its card's examples run again when that last probe flags the card
    or the fields now missing changed, so a card flagged before its source's first listing
    is cleared once that listing ends. The task that reads them; None, with nothing read,
    for a mirrored source or an empty listing. A failure changes nothing: the next complete
    listing reads them."""
    if src.access != NAMESPACE_ACCESS or read <= 0:
        return None
    return create_deferred_task(_fields_noted(src), name="catalog-fields")


async def _fields_noted(src: KnowledgeSource) -> None:
    try:
        with query_tag(FIELDS_ROUTE):
            await _record_fields(src)
    except Exception as e:  # noqa: BLE001 — the listing's record stands; the next complete one reads the fields again
        log.warning("card fields: not read after a complete listing: %s", error_kind(e))


async def _record_fields(src: KnowledgeSource) -> None:
    owner = catalog_tags.source_owner(src)
    if owner is None or not await catalog_stats.require_stats_fleet():
        return
    namespace, tag = owner.copies
    with sequential_reads():  # the listing's last copies were written just before
        prefixes = await catalog_store.copy_fields(src.org, namespace, tag=tag, actor=owner.actor)
    seen = (
        sorted(p for p in prefixes if is_field(p))
        if len(prefixes) <= catalog_store.FIELDS_READ_MAX
        else None
    )
    row = stat_row(
        src.org,
        src.namespace,
        src.source_id,
        home_namespace=src.namespace,
        source_name=src.name,
        kind="fields",
        computed_at=naive_utc_now_ms(),
        body=json.dumps({"seen": seen}, separators=(",", ":")),
    )
    await catalog_store.write_stats([row])
    rows = await catalog_store.newest_of(src.org, src.namespace, [src.source_id], ("probe",))
    newest = rows.get((src.source_id, "probe"))
    probe = parse_probe(newest[1]) if newest else None
    if probe is None:
        return  # no probe ran yet: the catalogue leg runs the first
    shown = catalog_admin.shown_examples(await _card_examples(src))
    absent = tuple(missing(named_fields(shown), seen))
    if probe.failing or absent != probe.missing_fields:
        start(src)
