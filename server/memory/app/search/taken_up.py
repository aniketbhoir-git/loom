"""`namespace_scope: taken_up`: up to three hits of the namespaces the caller took up,
answered in `taken_up_results`, apart from the home results.

`launch_take_up_read` asks which namespaces the caller took up, beside the pass's other
scope reads. `launch` reads those namespaces beside the home legs, and `finish` joins the
read after the home answer's page, trace, knowledge-gap and exposure records are
written, so those and `results` are the ones of scope `this`. From then on the home
answer waits `BUDGET_S` at most for the reads still running and the row read together.
A failed or slow read answers fewer taken-up hits: never a wider read, and never a
failed search.

What the reads cost beside the home search is bounded three ways. A namespace past the
scope ceiling is not read by a search that would read it whole
(`scan_ceiling.past_search_ceiling`). A read starts only when the ClickHouse pool has a
free slot for each statement it sends at once (`pool_has_room`): under a full pool it is
not sent, and takes no place in the pool's queue ahead of a home statement. And a
namespace's dense read is sent so that ClickHouse stops it when `finish` cuts it
(`_dense`).

A caller that has read the take-up itself hands it over with `resolved`, with the time
the scope may add to its own answer and the time that answer is due.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any

from server.core.background import create_deferred_task, gather_or_cancel
from server.core.ch import NoRoom, pool_has_room, stops_when_cut
from server.identity.app.request_scope import request_narrowed
from server.memory.api.models_search import (
    MemorySearchInput,
    MemorySearchOutput,
    TypeCheck,
    _MemorySearchHit,
)
from server.memory.app import retrieval, scan_ceiling
from server.memory.app.instruction_hide import count_stated, drop_stated
from server.memory.app.search import date_window, pg_validation, type_check, vector_legs, verdict
from server.memory.app.search.context import SearchContext
from server.memory.app.search.guidance import _memory_evidence, attach_stage
from server.memory.app.search.review_filter import head_passes
from server.memory.app.search.scope import _retain_task_result
from server.memory.app.serve_line import (
    OUT_OF_LINE_SLACK,
    UNSETTLED_SLACK,
    current_serve_line,
    mark_hits,
    on_line,
    settled,
)
from server.memory.domain.fact_scope import DROP_STAGE, ServeLine
from server.memory.domain.search_sql import reads_whole_namespace
from server.memory.store.reads import guidance_heads
from server.memory.store.rows import IdentityKey
from server.observability import degradations
from server.observability.metrics import record_memory_drop

log = logging.getLogger(__package__)

# Bounds of the feature, not settings: the list is a short addition to the home
# results, and a read that does not finish inside the budget is dropped.
TAKEN_UP_NAMESPACES = 3  # not a setting: the taken-up namespaces one search reads
HITS_PER_NAMESPACE = 3  # not a setting: the rows one namespace's read returns
TAKEN_UP_HITS = 3  # not a setting: the hits `taken_up_results` answers
BOUND_S = 0.3  # not a setting: the documented time the scope adds to a search at most
# not a setting: the share of `BOUND_S` the home answer waits, less room to build the answer
BUDGET_S = 0.25
# not a setting: the end of the budget kept for the row read, its p95 beside three reads
ROW_READ_RESERVE_S = 0.1
# not a setting: the statements the take-up read sends at once, the fan-out's and the grants'
TAKE_UP_READ_SLOTS = 2
# not a setting: the statements one namespace's read sends at once, dense and calibration
NAMESPACE_READ_SLOTS = 2

# The effect of the `degraded` note of a taken-up namespace whose read did not answer,
# its reason the namespace (`finish`).
DROPPED = "taken_up_namespace_dropped"

# Accepted rows only: the caller's widening flags stay with the home read.
_ACCEPTED_ONLY = {
    "include_proposed": False,
    "include_superseded": False,
    "include_duplicates": False,
}


@dataclass(frozen=True, slots=True)
class _Resolved:
    """What `resolved` hands the searches inside it."""

    namespaces: list[str]
    seconds: float
    due: float | None


_RESOLVED: ContextVar[_Resolved | None] = ContextVar("taken_up_resolved", default=None)


@contextmanager
def resolved(namespaces: list[str], *, seconds: float, due: float | None = None) -> Iterator[None]:
    """A search inside this block reads `namespaces` as the ones the caller took up, in
    that order, with no take-up read of its own, and holds its home answer for the
    taken-up hits `seconds` at most where it would hold it `BOUND_S`. `due` is the loop
    time the caller's own answer is due: the hold is then also at most half of the time
    left to it when the home answer is built, and the other half is the caller's, for
    what it does with the answer. The caller read the list for this request
    (`taken_up_memory_namespaces`). The search keeps its own cut: of the first three,
    those the scope ceiling does not leave unread are read, and the others are named in
    `namespaces_skipped`."""
    token = _RESOLVED.set(_Resolved(list(namespaces), min(seconds, BOUND_S), due))
    try:
        yield
    finally:
        _RESOLVED.reset(token)


async def _handed_over(namespaces: list[str]) -> list[str]:
    return list(namespaces)


async def _take_up_read(input: MemorySearchInput) -> list[str]:
    from server.identity.app.namespace_membership import taken_up_memory_namespaces

    # A statement that waits for a slot stands in the pool's queue ahead of the home
    # statements sent after it; a failed task is what `_read` notes as `taken_up_unread`.
    if not pool_has_room(TAKE_UP_READ_SLOTS):
        raise NoRoom(f"no {TAKE_UP_READ_SLOTS} free ClickHouse pool slots")
    return await taken_up_memory_namespaces(input.org, input.namespace)


def _budget() -> tuple[float, float]:
    """The time the home answer waits for the taken-up hits and, of it, the end kept
    for the row read: `BUDGET_S` and `ROW_READ_RESERVE_S`, each cut to the share of
    `BOUND_S` that `resolved` gives now, when the home answer is built."""
    given = _RESOLVED.get()
    if given is None:
        return BUDGET_S, ROW_READ_RESERVE_S
    seconds = given.seconds
    if given.due is not None:
        seconds = min(seconds, (given.due - asyncio.get_running_loop().time()) / 2)
    share = max(0.0, seconds) / BOUND_S
    return BUDGET_S * share, ROW_READ_RESERVE_S * share


@dataclass(slots=True)
class _Read:
    """The taken-up read of one search, filled while its task runs so that `finish` can
    cut it: the namespaces it reads and the ones it leaves unread, past the third or past
    the scope ceiling, in fan-out order, the kept hits of each namespace that answered,
    the counters of its dense reads, and the notes it made, which `finish` lists in the
    request's own."""

    work: dict[str, Any]
    task: asyncio.Task[None] | None = None
    # None until the take-up read answered: the namespaces it reads, those of the first
    # three that the scope ceiling does not leave unread. `skipped` names the others, and
    # `checked` how an `entity_type` applies to them (`type_check.widen`): those it names
    # no accepted type in are not read.
    read: list[str] | None = None
    skipped: list[str] = field(default_factory=list)
    checked: TypeCheck = field(default_factory=TypeCheck)
    # The type scope the read's namespaces were read under, which judges their hits.
    types: type_check.TypeScope | None = None
    # The kept hits of each namespace whose read ended; None for one that failed.
    answers: dict[str, list[_MemorySearchHit] | None] = field(default_factory=dict)
    noted: list[Any] = field(default_factory=list)


def answers_beside(input: MemorySearchInput) -> bool:
    """Whether the search of the settled `input` may answer hits of other namespaces apart
    from its own: not a read below the whole namespace, a promoted-scope read, whose rows
    have no head `current_rows` reads, a pass its parent merges, or a re-read of the home pool,
    whose parent holds the request's one read of them."""
    return (
        input.read_scope == "namespace"
        and input.scope != "shared"
        and not input._merged_into_parent
        and not input._pass_depth
    )


def launch_take_up_read(input: MemorySearchInput) -> asyncio.Task[list[str]] | None:
    """Start the read of which memory namespaces the caller took up, for the settled
    `input`. None when the request gets no taken-up hit: another scope, a request narrowed
    to one user or session, or a search that answers none (`answers_beside`). Inside
    `resolved` the task answers the list handed over."""
    if input.namespace_scope != "taken_up" or not answers_beside(input) or request_narrowed():
        return None
    given = _RESOLVED.get()
    task = create_deferred_task(
        _take_up_read(input) if given is None else _handed_over(given.namespaces)
    )
    task.add_done_callback(_retain_task_result)
    return task


def nested_context(ctx: SearchContext, *, private_tag: str, **fields: Any) -> SearchContext:
    """The context `namespace_hits` reads another namespace with: the request's query
    vector and filters, less what `fields` replaces, the private notes `private_tag` asks
    for, and counters of its own."""
    # The dense leg alone, so a hit's distance is a cosine its namespace's verdict can
    # judge, and no reinforcement or recency weight: the rows are ranked by that cosine,
    # so the leg is one statement. A pack asks for a few more rows, as `answered` drops
    # some of them.
    slack = UNSETTLED_SLACK + OUT_OF_LINE_SLACK if ctx.input._serve_line is not None else 0
    input = ctx.input.model_copy(
        update={
            "search_mode": "semantic",
            "include_top_n_unmatched": 0,
            "reinforcement_weight": 0.0,
            "recency_pool_weight": 0.0,
            **_ACCEPTED_ONLY,
            **fields,
        }
    )
    input._private_tag = private_tag
    return replace(
        ctx,
        input=input,
        search_plan=replace(ctx.search_plan, planes=["fact"]),
        pool_top_k=HITS_PER_NAMESPACE + slack,
        actual_work={"vector_queries": 0},
    )


def launch(
    ctx: SearchContext, namespaces: asyncio.Task[list[str]] | None
) -> asyncio.Task[None] | None:
    """Start the read of the caller's taken-up namespaces, which `namespaces` names, beside
    the home legs; `ctx.taken_up` keeps it for `finish`. None when the request gets no
    taken-up hit."""
    if namespaces is None:
        return None
    # A person's private note is only ever shown to them, by `search.private`.
    nested = nested_context(ctx, private_tag="")
    read = _Read(work=nested.actual_work)
    read.task = create_deferred_task(_read(read, nested, namespaces))
    read.task.add_done_callback(_retain_task_result)
    ctx.taken_up = read
    return read.task


async def _read(
    read: _Read, nested: SearchContext, taken_up_namespaces: asyncio.Task[list[str]]
) -> None:
    # Notes of its own until `finish` lists them: the home pool's notes are parked with
    # its pages, and this read runs while that pool is built.
    with degradations.scoped() as read.noted:
        try:
            namespaces = await taken_up_namespaces
        except Exception as e:  # noqa: BLE001 — a failed take-up read answers no taken-up hit
            log.warning("memory.search: the taken-up namespaces were not read: %r", e)
            degradations.partial("memory.search", "taken_up_unread", e)
            return
        first = namespaces[:TAKEN_UP_NAMESPACES]
        # The ceiling bounds a read of the whole namespace, as for the addressed one: a
        # read narrowed by agent, user or session reads its slice by the sort key. Past
        # the ceiling a whole read would be cut at every search: it is not sent, on the
        # count the home search's own ceiling check keeps.
        whole = reads_whole_namespace(nested.input)
        over = [
            ns for ns in first if whole and scan_ceiling.past_search_ceiling(nested.input.org, ns)
        ]
        asked = [ns for ns in first if ns not in over]
        read.skipped = [*over, *namespaces[TAKEN_UP_NAMESPACES:]]
        try:
            # Under `entity_type`, each namespace's own tree and entity set.
            nested, read.checked = await type_check.widen(nested, asked)
            read.types = nested.type_scope
        except Exception as e:  # noqa: BLE001 — an unread type set answers no hit of these namespaces
            log.warning("memory.search: taken-up namespaces %s dropped: %r", asked, e)
            read.read = asked
            read.answers.update(dict.fromkeys(asked))
            return
        asked = read.read = [ns for ns in asked if ns not in read.checked.skipped]
        if not asked:
            return
        if not pool_has_room(NAMESPACE_READ_SLOTS * len(asked)):
            log.warning(
                "memory.search: taken-up namespaces %s dropped: no free ClickHouse pool slots",
                asked,
            )
            read.answers.update(dict.fromkeys(asked))
            return
        await asyncio.gather(*(_guarded(read, nested, ns) for ns in asked))


async def _guarded(read: _Read, nested: SearchContext, ns: str) -> None:
    """One namespace's kept hits, onto `read.answers`; None when its read failed."""
    try:
        read.answers[ns] = (await namespace_hits(nested, ns)).hits
    except Exception as e:  # noqa: BLE001 — one namespace's read never fails the search
        log.warning("memory.search: taken-up namespace %s dropped: %r", ns, e)
        read.answers[ns] = None


async def _dense(nested: SearchContext, ns: str) -> list[Any]:
    """The dense read of one namespace, which scans the namespace's vectors. ClickHouse
    stops it when `finish` cuts it: left running, it would scan to the read deadline
    after the search answered. It does not fail open as a home leg does: an empty leg
    would read as a namespace that holds no match."""
    nested.actual_work["vector_queries"] += 1
    with stops_when_cut():
        return await retrieval.vector_search(vector_legs._search_query_for(nested, ns))


@dataclass(frozen=True, slots=True)
class NamespaceHits:
    """What one namespace answered beside the addressed one: the hits its own verdict kept
    and its confidence, or that it was not read (`untyped`)."""

    hits: list[_MemorySearchHit] = field(default_factory=list)
    confidence: float = 0.0
    # The namespace, when the search's `entity_type` names no accepted type in it.
    untyped: str = ""
    # The namespace, when its legs read every type and the search's `entity_type` was
    # checked on its ranked hits alone.
    ranked_only: str = ""
    # The type scope the namespace was read under, which judges its hits.
    types: type_check.TypeScope | None = None


async def namespace_hits(nested: SearchContext, ns: str) -> NamespaceHits:
    """The hits of one namespace that its own verdict keeps: none when it abstains, else
    the ones at or above its abstain threshold, less the ones the Postgres authority no
    longer serves."""
    from server.memory.app.embedder_calibration import (
        effective_abstain_threshold,
        resolve_calibration,
    )
    from server.memory.domain.retrieval_calibration import calibrate_retrieval
    from server.settings import settings

    input = nested.input
    # The calibration is read while the dense read runs: neither needs the other's answer,
    # and neither outlives the other's failure.
    dense = asyncio.ensure_future(_dense(nested, ns))
    calibrated = asyncio.ensure_future(resolve_calibration(input.org, ns))
    await gather_or_cancel(dense, calibrated)
    leg_hits, calibration = dense.result(), calibrated.result()
    hits = [
        vector_legs._wire_hit(
            nested,
            ns,
            h,
            rank_score=1.0 - h.distance,
            score_components={"foreign": 1.0},
            include_tags=input.include_tags,
        )
        for h in leg_hits
    ]
    threshold = effective_abstain_threshold(settings.memory_search_abstain_threshold, calibration)
    judged = calibrate_retrieval(
        top_similarity=verdict._gate_top_sim(hits) or 0.0,
        second_similarity=1.0 - hits[1].distance if len(hits) > 1 else 0.0,
        result_count=len(hits),
        abstain_threshold=threshold,
    )
    abstain, _, _ = verdict._finalize_abstain(
        hits, calibration=judged, abstain_threshold=threshold, query_text=input.query
    )
    if abstain:
        return NamespaceHits(confidence=judged.confidence)
    hits = [h for h in hits if not h.below_threshold]
    stale = await pg_validation.stale_flags(input.org, ns, hits)
    kept = [h for h, gone in zip(hits, stale, strict=True) if not gone]
    return NamespaceHits(kept, judged.confidence)


def dropped_namespace(note: object) -> str:
    """The namespace a `degraded` note names as a taken-up one whose read did not answer
    (`finish`); "" for any other note."""
    text, head = str(note), f"memory.search: {DROPPED} ("
    return text[len(head) : -1] if text.startswith(head) and text.endswith(")") else ""


async def finish(ctx: SearchContext, output: MemorySearchOutput) -> None:
    """Join the read `launch` started and set `taken_up_results`, the namespaces it
    searched and skipped, and their `retrieval_work` counters on `output`. The home
    answer is built when this runs, and waits `BUDGET_S` from here at most (`_budget`): a
    namespace with no answer `ROW_READ_RESERVE_S` before that end is cut and named, and
    the rest of the budget is the row read's. That one read of the current rows of the
    hits, with the read of their dates under a window, says which hit is still served and
    who wrote it; without it no taken-up hit is answered. Each answered hit carries its
    scope label, as a home hit does."""
    read: _Read | None = ctx.taken_up
    if read is None or read.task is None:
        return
    input = ctx.input
    loop = asyncio.get_running_loop()
    budget, reserve = _budget()
    deadline = loop.time() + budget
    await asyncio.wait([read.task], timeout=budget - reserve)
    cut = not read.task.done()
    if cut:
        read.task.cancel()
        await asyncio.wait([read.task])
    else:
        read.task.result()
    degradations.restore(read.noted)
    if cut and read.read is None:
        degradations.partial("memory.search", "taken_up_unread", TimeoutError())
    kept = {ns: read.answers.get(ns) for ns in read.read or []}
    searched = [ns for ns, hits in kept.items() if hits is not None]
    for ns in kept:
        if ns not in read.answers:
            log.warning("memory.search: taken-up namespace %s dropped: no answer in time", ns)
        if kept[ns] is None:
            degradations.partial("memory.search", DROPPED, ns)
            output._looked.failed.append(ns)
    # By similarity, a tie in the order the hits came: a namespace's fan-out position,
    # then its leg's order.
    hits = sorted((h for ns in searched for h in kept[ns] or []), key=lambda h: -h.similarity)
    # Before the cut to TAKEN_UP_HITS, so a memory the repository's instruction file
    # already carries gives its place to the next hit.
    stated = await drop_stated(
        input.org, input.namespace, hits, op="memory.search", surface="search"
    )
    if output.type_check is not None:
        type_check.add(output.type_check, read.checked)
    rows: dict[int, dict[str, Any]] = {}
    if hits:
        try:
            rows = await asyncio.wait_for(
                current_rows(input, hits, read.types, output.type_check), deadline - loop.time()
            )
        except Exception as e:  # noqa: BLE001 — without its row a hit's sensitivity is unknown
            log.warning("memory.search: the rows of the taken-up hits were not read: %r", e)
            degradations.partial("memory.search", "taken_up_rows_unread", e)
            output._looked.failed += dict.fromkeys(h.namespace for h in hits)
    output.taken_up_results = answered(
        hits, output.results, rows, input._serve_line, input._repo_tags
    )
    mark_hits(
        input.org, output.taken_up_results, await current_serve_line(input.org, input.namespace)
    )
    # Each namespace once, in the order read.
    output.namespaces_searched = list(dict.fromkeys([*output.namespaces_searched, *searched]))
    output.namespaces_skipped = [*output.namespaces_skipped, *read.skipped]
    # A new dict: the trace row was built from the home pass's counters.
    work = output.retrieval_work
    output.retrieval_work = {
        **work,
        "vector_queries": int(work.get("vector_queries") or 0) + int(read.work["vector_queries"]),
        "taken_up_namespaces": len(searched),
    }
    count_stated(output.retrieval_work, stated)


async def current_rows(
    input: MemorySearchInput,
    hits: list[_MemorySearchHit],
    types: type_check.TypeScope | None = None,
    answer: TypeCheck | None = None,
) -> dict[int, dict[str, Any]]:
    """The current row of each hit, by its position, that is accepted and holds the body
    the hit read: its recorded writer, tags, pin and attestation. A hit is left out when
    its leg read no row identity, when its row is gone, expired, redacted, graded high or
    of a status a search does not serve, and when the row holds another body, or is
    another revision of a hit whose vector row carries no hash. Under `reviewed_only` a
    hit whose row does not pass the review rule is left out too, judged on the same
    read, under `since` or `until` one whose head is dated outside the window, judged
    on a date read made beside it (`date_window.keys_inside`), and under `entity_type` one
    the type check does not pass in `types`, the type scope the hits were read under,
    judged beside them too (`type_check.typed_hits`, which marks `answer` partial after a
    capped vote)."""
    keys: dict[int, IdentityKey] = {
        i: (input.org, *pg_validation.doc_key(h, input.namespace))
        for i, h in enumerate(hits)
        if h._row_identity is not None
    }
    wanted = sorted(set(keys.values()))
    heads_read = asyncio.ensure_future(guidance_heads(wanted))
    dates_read = asyncio.ensure_future(date_window.keys_inside(input, wanted))
    typed_read = asyncio.ensure_future(type_check.typed_hits(input, hits, types, answer))
    await gather_or_cancel(heads_read, dates_read, typed_read)
    heads, inside, typed = heads_read.result(), dates_read.result(), typed_read.result()
    accepted = input.model_copy(update=_ACCEPTED_ONLY)
    _, served = _memory_evidence(accepted, hits, keys, heads, parked=False)
    return {
        i: row
        for i, row in served.items()
        if (not input.reviewed_only or head_passes(row))
        and (inside is None or keys[i] in inside)
        and (typed is None or i in typed)
    }


def answered(
    hits: list[_MemorySearchHit],
    home: Sequence[Any],
    rows: dict[int, dict[str, Any]],
    line: ServeLine | None,
    repo_tags: Collection[str],
) -> list[_MemorySearchHit]:
    """The first `TAKEN_UP_HITS` of `hits`, in their order, each with its `author`, and
    its `said_by`, `stage` and scope read from its current row, as a home hit's are
    (`attach_stage`). A hit with no row in `rows` is left out, and so is a copy: a hit
    whose content hash is that of a home hit or of a taken-up hit before it. A hit whose
    vector row holds no hash matches nothing. With a `line` (a pack's), a hit off it, an
    undecided one and one of repositories other than `repo_tags` are left out too, on the
    current row's tags, and the next one takes the place; they are counted with the ones
    `serve_line.pack_hits` drops, which sees none of them."""
    seen = {h._row_content_sha256 for h in home} - {""}
    out: list[_MemorySearchHit] = []
    dropped = 0
    for i, hit in enumerate(hits):
        digest = hit._row_content_sha256
        if i not in rows or digest in seen:
            continue
        attach_stage(hit, rows[i])
        if line is not None and not (settled(hit, repo_tags) and on_line(hit, line)):
            dropped += 1
            continue
        if digest:
            seen.add(digest)
        hit.author = str(rows[i].get("actor") or "")
        out.append(hit)
        if len(out) == TAKEN_UP_HITS:
            break
    if dropped:
        record_memory_drop(stage=DROP_STAGE, reason="context_pack", n=dropped)
    return out
