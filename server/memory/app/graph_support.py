"""Whether a namespace's graph facts are all linked to the rows that hold them, by
links that name their row's sort key, and whether the current request reads a
namespace's graph at all.

The relink worker (`memory.app.graph_relink`) links the facts of values written before
rows were linked, and gives the links written without their row's key that key. Until
a sweep that keys links has gone past a namespace, a read of that namespace cannot
decide what a row holds from row links alone, unless every link of the namespace was
written keyed from its first one: the write path records that before the namespace's
first row link (`claim`), as its link format (`store.graph_projections`).

No graph read tests a row's removals, and the graph keeps the entities, names and edges
a build that does not run migration 420 projected from rows that carry them, so a request
whose label scope leaves out rows of a namespace reads none of its graph (`withheld`)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterable
from typing import Any

from server.core import label_scope
from server.core.ttl_cache import ENTRY_LIFE_MAX_S, TtlCache
from server.memory.domain.graph_relink import WORKER, Cursor, furthest
from server.memory.store import graph_projections
from server.memory.store import graph_relink as relink_store
from server.workers import status_store

# Seconds one read of the worker's cursor is trusted for.
_REFRESH_SECONDS = 30.0  # not a setting: bounds how late a namespace's switch is seen

# The furthest place a read of the worker's cursor has shown, and when it was read. Kept
# per process: it only delays a namespace's switch, and never moves back.
_seen = Cursor()
_read_at = float("-inf")
# (org, namespace) -> whether its recorded link format is `LINK_FORMAT`, for the
# namespaces whose format this process has read: a recorded format never changes. That
# a namespace has none is never kept: another replica's first write records one, and a
# read that trusted an older answer would follow that write's facts unsupported.
_formats: TtlCache[tuple[str, str], bool] = TtlCache(
    ENTRY_LIFE_MAX_S, name="memory.graph_link_formats", maxsize=10_000
)
# (org, namespace) -> True, for the namespaces this process has claimed: their format is
# recorded and kept beside the links, where a restore of the links or a switch of the
# memory authority finds it.
_kept: TtlCache[tuple[str, str], bool] = TtlCache(
    ENTRY_LIFE_MAX_S, name="memory.graph_link_formats_kept", maxsize=10_000
)


async def applies(org: str, namespace: str) -> bool:
    """Whether a graph read of the namespace serves a fact only while a row stands
    behind it: a relink sweep that keys links has gone past it, or its links are keyed
    from its first one."""
    return await swept(org, namespace) or await born_keyed(org, namespace)


async def applying(org: str, namespaces: Iterable[str]) -> frozenset[str]:
    """Those of `namespaces` that `applies` holds for, each asked once: what a request
    that tests the same namespaces many times (a graph expansion's search per namespace)
    reads first and passes on. The answer is the caller's for that request alone, so a
    namespace with no format recorded is read again by the next request, which then
    follows another replica's first write."""
    names = sorted(set(namespaces))
    if not names:
        return frozenset()
    # The first alone: it reads the worker's cursor, which the others then reuse.
    found = [await applies(org, names[0])]
    found += await asyncio.gather(*(applies(org, ns) for ns in names[1:]))
    return frozenset(ns for ns, yes in zip(names, found, strict=True) if yes)


async def swept(org: str, namespace: str) -> bool:
    """Whether a relink sweep that keys links has gone past the namespace. Read from
    the worker's newest `loom.worker_status` rows, of which the furthest place counts
    (`furthest`); once true for a namespace it stays true in this process. A read that
    fails raises, and the next call reads again: a row that could not be read never
    answers as before the sweep."""
    global _seen, _read_at
    if not _seen.passed(org, namespace) and time.monotonic() - _read_at >= _REFRESH_SECONDS:
        cursor = Cursor.parse(furthest(await status_store.read_resume_cursors(WORKER)))
        _read_at = time.monotonic()
        if cursor.place() > _seen.place():
            _seen = cursor
    return _seen.passed(org, namespace)


async def born_keyed(org: str, namespace: str) -> bool:
    """Whether the namespace's recorded link format is `LINK_FORMAT`. One point read,
    whose answer is kept once a format is recorded; while none is, every call reads
    again. A read that fails raises, as `swept`'s does: with no format recorded under
    the serving authority that covers the sequential read of the format kept beside the
    links, which a replica behind the one that stored it refuses."""
    at = (org, namespace)
    known = _formats.get(at)
    if known is not None:
        return known
    return _note(at, await graph_projections.link_format(org, namespace))


async def claim(org: str, namespace: str, *, ch: Any) -> None:
    """Record the namespace's link format before this process writes its first key link
    or row link there: `LINK_FORMAT` when the namespace holds no link yet, `LEGACY` when
    it does. Every link this build writes carries its row's key, and no build that
    writes one without it serves beside this one, so a namespace with no link has keyed
    links only from then on. Of two first writes the first claim wins and both read its
    value. A failure raises, and the caller writes no link: a namespace with no format
    recorded then holds only the links of builds before this one, so the next claim,
    which the write's replay makes, probes it truly."""
    at = (org, namespace)
    if _kept.get(at):
        return
    found = await graph_projections.link_format(org, namespace, ch=ch)
    if found is None:
        held = await relink_store.holds_links(ch, org=org, namespace=namespace)
        value = graph_projections.LEGACY if held else graph_projections.LINK_FORMAT
        found = await graph_projections.claim_link_format(org, namespace, value, ch=ch)
    # Before the caller's first link, whichever process claimed: a claim whose process
    # stopped before it kept the format, or whose quorum insert was refused, is kept by
    # the next writer or by this write's replay.
    await graph_projections.keep_link_format(org, namespace, found, ch=ch)
    _note(at, found)
    _kept.put(at, True)


def _note(at: tuple[str, str], found: int | None) -> bool:
    """Keep what a read of the namespace's link format found; whether it is
    `LINK_FORMAT`."""
    if found is None:
        return False
    keyed = found == graph_projections.LINK_FORMAT
    _formats.put(at, keyed)
    return keyed


async def withheld(org: str, namespaces: Iterable[str]) -> frozenset[str]:
    """Those of `namespaces` whose entity graph the current request reads none of: the ones
    whose rows its label scope leaves out (`LabelScope.leaves_out`: a removal of the
    namespace lapsed for it, or the removals could not be read). Such a request is served
    no fact, edge, entity, name, alias or community of them, whatever rows back it
    (docs/architecture/labels.md, "Derived rows"). None for a worker or with auth off,
    which hide no row."""
    names = sorted(set(namespaces))
    if not names:
        return frozenset()
    scope = await label_scope.scope(org, names)
    return frozenset(ns for ns in names if scope.leaves_out(ns))


def forget() -> None:
    """Drop what this process has seen (tests)."""
    global _seen, _read_at
    _seen, _read_at = Cursor(), float("-inf")
    _formats.clear()
    _kept.clear()
