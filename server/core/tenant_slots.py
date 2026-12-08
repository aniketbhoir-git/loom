"""Each org's in-flight requests in this process, capped at its share of
LOOM_TENANT_MAX_CONCURRENT_REQUESTS. The transports hold a slot around every
op (`server.transport.gates.tenant_slot`); a route outside the op registry that
does comparable work (an upload) holds one around its own.

Each org's requests scanning memory vectors in this process, capped the same way at its
share of LOOM_MEMORY_SEARCH_ORG_VECTOR_SLOTS (`vector_scan`). A request holds one slot
while any of its memory vector scans runs, however many run at once: the request's scans
(`_RequestScans`, bound by `hold` at the op boundary) share it, sibling searches of one
request included. Between its scans a request holds none, and only its first scan can
be refused: a search refused halfway would throw away the scans it already ran, so a
request admitted once takes the slot again over the cap. A scan outside a request (a
worker's, or one a task of the request runs after the request ended) is not capped."""

from __future__ import annotations

import contextvars
from collections.abc import Iterator
from contextlib import contextmanager

from server.core.errors import RateLimitedError
from server.settings import settings

# Requests each org has running in this process (org -> count).
_IN_FLIGHT: dict[str, int] = {}
# Requests each org has scanning memory vectors in this process (org -> count).
_VECTOR_SCANS: dict[str, int] = {}


class _RequestScans:
    """One request's vector scans running now per org, the orgs a scan of the request was
    admitted for, whether the request ended, and the request it runs inside."""

    __slots__ = ("active", "admitted", "ended", "outer")

    def __init__(self, outer: _RequestScans | None) -> None:
        self.active: dict[str, int] = {}
        self.admitted: set[str] = set()
        self.ended = False
        self.outer = outer


# The request's scans: every task the request starts sees the same object.
_REQUEST_SCANS: contextvars.ContextVar[_RequestScans | None] = contextvars.ContextVar(
    "loom_request_scans", default=None
)


def _share(configured: int) -> int:
    """This process's share of a deployment-wide cap, divided the way the rate limits
    are (replicas × web workers, at least 1); 0 = no cap."""
    if configured <= 0:
        return 0
    from server.core.ratelimit import effective_divisor

    return max(1, configured // effective_divisor(shared=False))


def inflight_cap() -> int:
    """This process's share of LOOM_TENANT_MAX_CONCURRENT_REQUESTS; 0 = no cap."""
    return _share(int(settings.tenant_max_concurrent_requests))


def vector_scan_cap() -> int:
    """This process's share of LOOM_MEMORY_SEARCH_ORG_VECTOR_SLOTS; 0 = no cap."""
    return _share(int(settings.memory_search_org_vector_slots))


def _refuse_when_full(slots: dict[str, int], org: str, cap: int, what: str) -> None:
    """RateLimitedError (429 RATE_LIMITED) when `org`'s `cap` slots in `slots` are all in
    use; a `cap` of 0 refuses nothing."""
    if cap and slots.get(org, 0) >= cap:
        raise RateLimitedError(
            f"org {org!r} already has {cap} {what} on this server; retry shortly",
            retry_after_s=1,
        )


def _take(slots: dict[str, int], org: str, cap: int, what: str) -> None:
    """Take one of `org`'s `cap` slots in `slots`, refused when they are all in use."""
    _refuse_when_full(slots, org, cap, what)
    slots[org] = slots.get(org, 0) + 1


def _give_back(slots: dict[str, int], org: str) -> None:
    left = slots[org] - 1
    if left > 0:
        slots[org] = left
    else:
        del slots[org]


@contextmanager
def hold(org: str | None) -> Iterator[None]:
    """Hold one of `org`'s in-flight slots, released however the block ends, and start
    the request's vector-scan count. RateLimitedError (429 RATE_LIMITED) when the org's
    share is all in use."""
    # Set back by value, not by token: a streamed answer may end the block in another
    # context than the one it started in.
    outer = _REQUEST_SCANS.get()
    scans = _RequestScans(outer)
    _REQUEST_SCANS.set(scans)
    try:
        cap = inflight_cap()
        if not org or cap <= 0:
            yield
            return
        _take(_IN_FLIGHT, org, cap, "requests running")
        try:
            yield
        finally:
            _give_back(_IN_FLIGHT, org)
    finally:
        # A task the request started and did not join keeps this object, as does the
        # starting context when the block ended in another: their scans then count on the
        # outer request, or run as a worker's do when there is none.
        scans.ended = True
        _REQUEST_SCANS.set(outer)


@contextmanager
def uncounted() -> Iterator[None]:
    """Run the block's scans outside the request's count, as a worker's scans run: a write's
    read of the rows it may restate, which a refusal would turn into a duplicate."""
    outer = _REQUEST_SCANS.get()
    _REQUEST_SCANS.set(None)
    try:
        yield
    finally:
        _REQUEST_SCANS.set(outer)


_SCANNING = "requests scanning memory vectors"


def _request_scans() -> _RequestScans | None:
    """The running request's scan count: past a request that ended, the one it ran
    inside; None outside any."""
    scans = _REQUEST_SCANS.get()
    while scans is not None and scans.ended:
        scans = scans.outer
    return scans


def check_vector_scan(org: str) -> None:
    """Refuse now what the request's first scan of `org` would refuse, so a search spends
    no model call (query enrichment, HyDE, the query embedding) on a request its scan
    then turns away. Takes no slot."""
    scans = _request_scans()
    if scans is None or not org or scans.active.get(org) or org in scans.admitted:
        return
    _refuse_when_full(_VECTOR_SCANS, org, vector_scan_cap(), _SCANNING)


@contextmanager
def vector_scan(org: str) -> Iterator[None]:
    """Run one memory vector scan on the request's slot: the first of the request's scans
    running takes one of `org`'s slots, the last to end gives it back. A scan outside a
    request (a worker's, or after the request ended) runs uncapped. RateLimitedError (429
    RATE_LIMITED) when it is the request's first scan of the org and the org's share is all
    in use."""
    scans = _request_scans()
    if scans is None or not org:
        yield
        return
    if not scans.active.get(org):
        cap = vector_scan_cap()
        if cap <= 0:
            # admitted all the same: a cap raised before its next scan does not refuse it
            scans.admitted.add(org)
            yield
            return
        _take(_VECTOR_SCANS, org, 0 if org in scans.admitted else cap, _SCANNING)
        scans.admitted.add(org)
    scans.active[org] = scans.active.get(org, 0) + 1
    try:
        yield
    finally:
        scans.active[org] -= 1
        if not scans.active[org]:
            _give_back(_VECTOR_SCANS, org)
