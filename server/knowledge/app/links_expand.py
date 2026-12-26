"""Search hits expanded with their readable linked items
(docs/features/knowledge.md#expanding-hits-with-links).

`search.query` and `knowledge.search` take `expand.links`. Once an answer's hits are
ranked, trimmed and cut, each knowledge hit carries under `linked` the links of its item
the caller may read, each with the item at its other end, built as `knowledge.get` with
`links` builds them in the hit's namespace (`item_links_read.expand`), and under
`linked_cut` the fetch that reads the rest. The expansion moves, adds and drops no hit
and changes no score, cut or count of the answer: it is a coverage leg of its own,
`links_expand`, one that fails or runs out of time leaves the hits as ranked, and a
reply budget gives the linked items up before any hit (`shed_linked`).
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any, Final

from server.auth import reach
from server.core import request_work
from server.core.background import bounded_gather
from server.core.ch import plain_reads, query_tag
from server.core.diagnostics import private_work
from server.core.errors import LoomServerError, ValidationError, error_code
from server.core.instances import fleet_at_cached
from server.core.read_envelope import Applied, LegCoverage, NextCall, audience_marked
from server.core.request_work import ms_since
from server.identity.app.namespace_ontology import load_relations, load_relations_of
from server.identity.domain import relations
from server.identity.domain.relations import RelationIndex
from server.knowledge.api.models_knowledge import _SearchHit
from server.knowledge.api.models_links import ExpandLinks, ExpandRequest
from server.knowledge.app import item_links_read
from server.knowledge.app.item_links_read import Following, HitAt
from server.knowledge.domain.item_links import LINK_STORE_MIGRATION
from server.observability import degradations
from server.observability.budgets import request_time_left_s
from server.settings import settings

log = logging.getLogger(__name__)

# The coverage leg of an expansion.
LEG: Final = "links_expand"
# What `system.query_log` names an expansion's reads by.
QUERY_TAG: Final = "knowledge.links.expand"
# The request field that names the relations an expansion follows.
RELATIONS_FIELD: Final = "expand.links.relations"
# not a setting: one request's relation registry reads in flight, each cached a process
_REGISTRY_READS_AT_ONCE: Final = 8


@dataclass(frozen=True, slots=True)
class Expanding:
    """A request's `expand.links` as this server serves it: the linked items per hit
    after the setting, the clamp `applied` names, and the error of a relation check that
    could not read its registries, or ran out of the op's budget (`expired`), which
    leaves every hit unexpanded."""

    req: ExpandLinks
    limit: int
    applied: tuple[Applied, ...]
    failed: Exception | None = None
    expired: bool = False


# Resolves the namespaces whose hits a search may serve, once a check needs them.
Reads = Callable[[], Awaitable[Collection[str]]]


async def prepare(
    org: str, namespace: str, expand: ExpandRequest | None, *, op: str, reads: Reads
) -> Expanding | None:
    """`expand` as this server serves it, None when it asks nothing: a `limit` past
    `knowledge_links_expand_max` is served at the setting and named in `applied`. `reads`
    resolves the namespaces whose hits `op` may serve. Before the search runs, a relation
    registered neither by the addressed `namespace` nor by any of those is refused, with
    the names the addressed namespace offers instead (`_unregistered`). The check runs within
    `op`'s latency budget. One that fails or runs out of it refuses nothing: the search
    runs, and `decorate` answers the leg with the hits as ranked."""
    if expand is None or expand.links is None:
        return None
    req = expand.links
    cap = settings.knowledge_links_expand_max
    failed, expired = None, False
    if cap and req.relations is not None:
        budget = _budget(op)
        try:
            async with budget:
                home, unknown = await _unregistered(org, namespace, req.relations, reads)
        except Exception as e:  # noqa: BLE001 — a relation check that cannot finish fails the expansion, not the search
            failed, expired = e, _expired(e, budget)
        else:
            if unknown:
                raise ValidationError(
                    f"{RELATIONS_FIELD}: " + relations.unknown_text(unknown[0], home),
                    reason="relation_unknown",
                    field=RELATIONS_FIELD,
                )
    if req.limit is None or req.limit <= cap:
        return Expanding(req, cap if req.limit is None else req.limit, (), failed, expired)
    clamp = Applied(
        field="expand.links.limit",
        requested=req.limit,
        served=cap,
        setting="knowledge_links_expand_max",
    )
    return Expanding(req, cap, (clamp,), failed, expired)


def _budget(op: str) -> asyncio.Timeout:
    """A bound of what is left of `op`'s latency budget, none without one."""
    left = request_time_left_s(op)
    return asyncio.timeout(None if math.isinf(left) else left)


def _expired(e: Exception, budget: asyncio.Timeout) -> bool:
    """Whether `e` is `budget` running out: only that is a deadline, a read that times
    out on its own fails."""
    return isinstance(e, TimeoutError) and budget.expired()


async def _registries(org: str, namespaces: Collection[str]) -> dict[str, RelationIndex]:
    """The relation registry of each of `namespaces`, `_REGISTRY_READS_AT_ONCE` read at
    once, each cached a process (`load_relations`)."""
    order = tuple(namespaces)
    found = await bounded_gather(_REGISTRY_READS_AT_ONCE, (load_relations(org, ns) for ns in order))
    return dict(zip(order, found, strict=True))


async def _unregistered(
    org: str, namespace: str, names: Sequence[str], reads: Reads
) -> tuple[RelationIndex, list[str]]:
    """The addressed `namespace`'s relation registry, and those of `names` that neither it
    nor any namespace `reads` resolves registers, so whichever hits rank, a name one of
    them registers is served. Every registry holds the seed relations, so `reads` is
    resolved, and the registries of its namespaces read in one statement
    (`load_relations_of`), only for a name the addressed one lacks. Only the registry
    reads are tagged as the expansion's: `reads` may resolve the search's own scope."""
    with query_tag(QUERY_TAG):
        home = await load_relations(org, namespace)
    missing = [name for name in names if relations.fold(name) not in home.spellings]
    if missing:
        read = set(await reads()) - {namespace}
        with query_tag(QUERY_TAG):
            others = (await load_relations_of(org, read)).values()
        missing = [
            name
            for name in missing
            if not any(relations.fold(name) in ix.spellings for ix in others)
        ]
    return home, missing


def following(
    ixs: Mapping[str, RelationIndex], names: Sequence[str] | None
) -> dict[str, Following]:
    """How the items shown in each namespace of `ixs` follow the relation `names` in both
    directions, as `knowledge.get` there reads them. A namespace whose registry lacks
    one of the names is left out, as the fetch there refuses it, so its hits carry no
    linked item."""
    if names is None:
        return {ns: Following(ix) for ns, ix in ixs.items()}
    folded = [relations.fold(name) for name in names]
    return {
        ns: Following(ix, tuple(item_links_read.stored_pairs(ix, names, "both")))
        for ns, ix in ixs.items()
        if all(fold in ix.spellings for fold in folded)
    }


def _hit_at(hit: Any, namespace: str) -> HitAt:
    """The item a hit names: a search model of a mirrored copy knows where the copy is
    stored; any other hit only the namespace and address it shows (none: no link names
    it)."""
    if isinstance(hit, _SearchHit):
        return HitAt(hit.namespace, hit.source_uri, hit._stored_at)
    return HitAt(str(hit.get("namespace") or namespace), str(hit.get("source_uri") or ""))


def _privately() -> AbstractContextManager[None]:
    """Private work once the request reads a mirror, which the scope's source plan may be
    the first read to mark: logs reduced to codes and no instrumentation."""
    return private_work() if request_work.mirror_marked() else nullcontext()


def _set(hit: Any, name: str, value: Any) -> None:
    if isinstance(hit, dict):
        hit[name] = value
    else:
        setattr(hit, name, value)


async def decorate(
    org: str, namespace: str, expanding: Expanding | None, hits: Sequence[Any], *, op: str
) -> LegCoverage | None:
    """Add each hit's linked items in place, `linked` and `linked_cut` on a hit with any,
    and answer the expansion's coverage leg; None when the request asks none or the
    answer holds no hit. `hits` are the answer's final knowledge hits, search models or
    their dumps: nothing else of them is read or changed. The reads run within what is
    left of `op`'s latency budget. When no hit's namespace registers the relations sent,
    the leg is searched with no hit expanded and no scope is built. Past the budget, or
    past it in `prepare`'s relation check, the leg is cut off and no hit is expanded, so
    the outcome names no hit. When they fail, or `prepare` could not check the
    relations, the leg is `unavailable` and no hit is expanded. Run it outside the
    answer's coverage tally, so the copies its reads leave out count nowhere."""
    if expanding is None or not hits:
        return None
    if expanding.limit == 0:
        return LegCoverage(leg=LEG, state="skipped", reason="not_configured")
    if expanding.failed is not None:
        return _failed(expanding.failed, expanding.expired, None)
    if not await fleet_at_cached(LINK_STORE_MIGRATION):
        return LegCoverage(leg=LEG, state="searched", hits=0)  # no link row can exist yet
    started = time.perf_counter()
    at = [_hit_at(hit, namespace) for hit in hits]
    shown = {a.namespace for a in at}
    budget = _budget(op)
    try:
        async with budget:
            with query_tag(QUERY_TAG), plain_reads():
                follows = following(await _registries(org, shown), expanding.req.relations)
                if not follows:
                    # No hit's namespace registers the relations sent: no hit carries a
                    # linked item, so no scope is built and no link is read.
                    return LegCoverage(leg=LEG, state="searched", hits=0, ms=ms_since(started))
                # Only the namespaces whose hits it expands: another hit carries nothing.
                scope = await item_links_read.scope_for(org, namespace, also=follows)
                with _privately():
                    found = await item_links_read.expand(
                        scope, at, expanding.req, expanding.limit, follows
                    )
    except Exception as e:  # noqa: BLE001 — a failed expansion leaves the hits as ranked, unexpanded
        return _failed(e, _expired(e, budget), ms_since(started))
    for hit, expansion in zip(hits, found, strict=True):
        if expansion.linked:
            _set(hit, "linked", expansion.linked)
            if expansion.cut is not None:
                _set(hit, "linked_cut", expansion.cut)
    leg = LegCoverage(
        leg=LEG,
        state="searched",
        hits=sum(1 for expansion in found if expansion.linked),
        ms=ms_since(started),
    )
    return audience_marked(leg, reach.audience_cut())


def _failed(e: Exception, expired: bool, ms: int | None) -> LegCoverage:
    """The leg of an expansion that failed with `e`, its hits left as ranked: cut off
    when the op's budget ran out (`expired`), else unavailable with the failure noted
    (`_privately`)."""
    if expired:
        return LegCoverage(leg=LEG, state="cut_off", reason="deadline", ms=ms)
    with _privately():
        degradations.partial("search", "links_expand_dropped", e)
        if not isinstance(e, LoomServerError):
            log.warning("search: the links expansion failed: %s: %s", type(e).__name__, e)
    return LegCoverage(leg=LEG, state="unavailable", reason=error_code(e), ms=ms)


def shed_linked(
    args: Mapping[str, Any],
    hit: Any,
    render: Callable[[NextCall], dict[str, Any] | None],
) -> Any | None:
    """A served knowledge hit with less of its linked items, which a reply budget gives up
    before any hit (`ReplyShape.shed`): first its `linked`, its `linked_cut` then counting
    them with the links past them and keeping the fetch that reads them all from the
    first, rendered by `render` for the connection; then that cut, which leaves the hit as
    a search without `expand` serves it. None for a hit that carries neither."""
    if not isinstance(hit, dict):
        return None
    if not hit.get("linked"):
        if "linked_cut" not in hit:
            return None
        return {k: v for k, v in hit.items() if k != "linked_cut"}
    shown = len(hit["linked"])
    held = hit.get("linked_cut")
    if isinstance(held, dict):
        cut = {**held, "reason": "reply_budget"}
        if held.get("remaining") is not None:
            cut["remaining"] = held["remaining"] + shown
    else:
        cut = {"reason": "reply_budget", "remaining": shown}
        req = ExpandLinks.model_validate((args.get("expand") or {}).get("links") or {})
        rest = render(item_links_read.rest_call(hit.get("namespace"), hit["source_uri"], req))
        if rest is not None:
            cut["next"] = rest
    return {**{k: v for k, v in hit.items() if k != "linked"}, "linked_cut": cut}
