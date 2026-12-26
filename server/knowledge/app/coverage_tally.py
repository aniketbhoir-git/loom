"""The readable copies one answer's reads left out, counted for its coverage.

An op that answers with coverage opens one tally around its reads (`collect`); every
read under it, in the tasks it starts too, adds the addresses it withheld for a reason
(`add_withheld`), and the answer counts each address once a reason
(`Tally.counts`). Outside an open tally a read counts nothing, and a statement that only
counts is not sent (`counting`). Only what the caller could read is added: a copy whose
access list excludes the caller is counted nowhere.

Under an audience the reads also count, under `audience`, the candidates of the namespaces
the caller reads and the audience does not. A count of them that fails, is not sent beside
the read it counts for, or is still running `COUNT_WAIT_S` after that read's page, leaves
the read served, is named in the answer's `degraded` and marks the tally
(`audience_count_failed`, `count_beside`); cut namespaces past the search's cap, which are
not read, mark it too (`note_audience_uncounted`), and so does what else the audience cost
a read that no count covers, such as the mirrored copies of the namespaces it reads.
Label admission, which runs outside the planes, marks it through the request's reach
(`reach.note_uncounted`) for the labelled rows a cut namespace costs a read under it. The
leg then reports that it lost part of its scope to the audience. A leg that ranks those
candidates beside its page hands them over with the page (`rank_withheld`); a search of
several passes counts them once, after its last pass, against the page its passes serve
together (`passes`).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from server.auth import reach
from server.core.ch import pool_has_room
from server.core.read_envelope import WithheldReason
from server.observability import degradations

# A withheld copy: its namespace and address.
Address = tuple[str, str]
# not a setting: how long a read waits, once its page is read, for the count of what the
# request's audience cut that runs beside it; a count still running then is stopped.
COUNT_WAIT_S = 0.25
# A leg's ranking of what an audience withheld (`rank_withheld`), by the leg and the
# namespaces its page served.
_Leg = tuple[str, tuple[str, ...]]


@dataclass
class Tally:
    """The addresses an answer's reads withheld, by reason."""

    withheld: dict[WithheldReason, set[Address]] = field(default_factory=dict)
    # Part of what the request's audience withheld went uncounted: how many is unknown.
    audience_uncounted: bool = False
    # The namespaces whose mirrored sources a read for the audience asked about
    # (`mirrors_unasked`): an answer of several searches asks about each once.
    mirrors_asked: set[str] = field(default_factory=set)

    def counts(self) -> dict[WithheldReason, int]:
        """How many distinct addresses were withheld, by reason; a reason with none is
        left out."""
        return {reason: len(held) for reason, held in self.withheld.items() if held}


_tally: ContextVar[Tally | None] = ContextVar("loom_coverage_tally", default=None)


@contextmanager
def collect(tally: Tally | None = None) -> Iterator[Tally]:
    """Count what the reads inside the block withhold into `tally`, a new one when None,
    and yield it: an answer whose reads run apart counts them into one tally. A task
    started inside shares it: a task copies the context, and the tally is one object. The
    labelled rows the audience cost a read inside mark it too (`reach.counting_uncounted`);
    a block opened inside counts its own reads alone."""
    tally = Tally() if tally is None else tally
    token = _tally.set(tally)
    try:
        with reach.counting_uncounted(lambda: _mark(tally)):
            yield tally
    finally:
        _tally.reset(token)


def _mark(tally: Tally) -> None:
    tally.audience_uncounted = True


def counting() -> bool:
    """Whether a tally is open: what a read withholds is counted."""
    return _tally.get() is not None


def add_withheld(reason: WithheldReason, addresses: Iterable[Address]) -> None:
    """Count `addresses` withheld for `reason`; nothing without an open tally."""
    tally = _tally.get()
    if tally is not None:
        tally.withheld.setdefault(reason, set()).update(addresses)


def withheld() -> dict[WithheldReason, int]:
    """The open tally's counts so far; {} without one."""
    tally = _tally.get()
    return tally.counts() if tally is not None else {}


@dataclass(frozen=True)
class _Ranking:
    """A leg's candidates the request's audience withheld, beside the page it served."""

    # Each candidate's address and rank key, the higher ranked first.
    held: tuple[tuple[Address, float], ...]
    # The rank keys of the page the leg served.
    page: tuple[float, ...]
    top_k: int


_passes: ContextVar[dict[_Leg, _Ranking] | None] = ContextVar(
    "loom_coverage_audience_passes", default=None
)


def rank_withheld(
    leg: str,
    namespaces: Iterable[str],
    held: Iterable[tuple[Address, float]],
    page: Iterable[float],
    top_k: int,
) -> None:
    """Count under `audience` each of the `held` candidates the request's audience
    withheld, each given with its rank key (the higher ranked first), that ranks at or
    above the `top_k`-th of the `page` keys the leg served over `namespaces`, or every one
    when the page holds fewer. Inside `passes()` the count waits for the block's end, and
    a later ranking of the same leg over the same namespaces, a deeper page, replaces this
    one."""
    ranking = _Ranking(tuple(held), tuple(page), top_k)
    pending = _passes.get()
    if pending is None:
        _count_ranked([ranking])
    else:
        pending[(leg, tuple(namespaces))] = ranking


@contextmanager
def passes() -> Iterator[None]:
    """Count what the audience withheld from the legs run inside the block once, when it
    ends: the passes of one search, whose pages are served together. Each leg's candidates
    of every pass are counted against its pages merged, at or above their `top_k`-th key
    for the smallest `top_k` of its passes, so a pass whose own page is short counts
    nothing the merged page outranks. Nothing is counted when the block raises."""
    pending: dict[_Leg, _Ranking] = {}
    token = _passes.set(pending)
    try:
        yield
    finally:
        _passes.reset(token)
    by_leg: dict[str, list[_Ranking]] = {}
    for (leg, _namespaces), ranking in pending.items():
        by_leg.setdefault(leg, []).append(ranking)
    for rankings in by_leg.values():
        _count_ranked(rankings)


def _count_ranked(rankings: list[_Ranking]) -> None:
    """Count the held candidates of one leg's `rankings` that rank at or above the
    `top_k`-th key of their pages merged, every one when those hold fewer."""
    top_k = min(ranking.top_k for ranking in rankings)
    page = sorted((key for ranking in rankings for key in ranking.page), reverse=True)
    floor = page[top_k - 1] if 0 < top_k <= len(page) else float("-inf")
    add_withheld(
        "audience",
        {address for ranking in rankings for address, key in ranking.held if key >= floor},
    )


def note_audience_uncounted() -> None:
    """Mark the open tally: part of what the request's audience withheld went uncounted.
    Nothing without an open tally."""
    tally = _tally.get()
    if tally is not None:
        _mark(tally)


def audience_count_failed(provider: str, reason: object) -> None:
    """A count of what the request's audience withheld failed or was not sent: name it in
    the answer's `degraded` (`<provider>: audience_uncounted`) and mark the open tally."""
    degradations.partial(provider, "audience_uncounted", reason)
    note_audience_uncounted()


def audience_uncounted() -> bool:
    """Whether part of what the request's audience withheld went uncounted under the open
    tally; False without one."""
    tally = _tally.get()
    return tally is not None and tally.audience_uncounted


def mirrors_unasked(namespaces: Iterable[str]) -> list[str]:
    """Of `namespaces`, sorted, those whose mirrored sources no read under the open tally
    asked about yet, recorded as asked now; [] without an open tally."""
    tally = _tally.get()
    if tally is None:
        return []
    fresh = sorted(set(namespaces) - tally.mirrors_asked)
    tally.mirrors_asked.update(fresh)
    return fresh


async def count_beside[P, T](
    page: Awaitable[P], count: Callable[[], Awaitable[T]], *, provider: str, slots: int
) -> tuple[P, T | None]:
    """`page`, read with `count()`, a count of what the request's audience withheld,
    beside it, and what that count returned: None when it was not sent, failed or ran past
    the wait. It is sent only when the ClickHouse pool has a free slot for each of the
    `slots` statements it sends at once (`pool_has_room`), and the page waits for it
    `COUNT_WAIT_S` at most once it is read, then stops it. A count not sent, failed or
    stopped leaves the page served and is named for `provider` (`audience_count_failed`).
    A page that raises stops the count."""
    if not pool_has_room(slots):
        audience_count_failed(provider, f"no {slots} free ClickHouse pool slots")
        return await page, None
    counting = asyncio.ensure_future(count())
    try:
        served = await page
    except BaseException:
        counting.cancel()
        await asyncio.gather(counting, return_exceptions=True)
        raise
    try:
        return served, await asyncio.wait_for(counting, COUNT_WAIT_S)
    except Exception as e:  # noqa: BLE001 — a count that fails must not fail the page it counts for
        audience_count_failed(provider, e)
        return served, None
