"""Each org's in-flight requests in this process, capped at its share of
LOOM_TENANT_MAX_CONCURRENT_REQUESTS. The transports hold a slot around every
op (`server.transport.gates.tenant_slot`); a route outside the op registry that
does comparable work (an upload) holds one around its own.

Each org's memory searches scanning vectors in this process, capped the same way at
its share of LOOM_MEMORY_SEARCH_ORG_VECTOR_SLOTS (`vector_scan`): one slot per
request, so a search pass that re-enters the search (a fallback, a re-read, a
sub-query) runs on the slot its request holds."""

from __future__ import annotations

import contextvars
from collections.abc import Iterator
from contextlib import contextmanager

from server.core.errors import RateLimitedError
from server.settings import settings

# Requests each org has running in this process (org -> count).
_IN_FLIGHT: dict[str, int] = {}
# Memory searches each org has scanning vectors in this process (org -> count).
_VECTOR_SCANS: dict[str, int] = {}
# Whether this request already holds one of its org's vector-scan slots.
_HOLDS_VECTOR_SCAN: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "loom_holds_vector_scan", default=False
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


@contextmanager
def _taken(slots: dict[str, int], org: str, cap: int, what: str) -> Iterator[None]:
    """One of `org`'s `cap` slots in `slots`, released however the block ends.
    RateLimitedError (429 RATE_LIMITED) when they are all in use."""
    if slots.get(org, 0) >= cap:
        raise RateLimitedError(
            f"org {org!r} already has {cap} {what} running on this server; retry shortly",
            retry_after_s=1,
        )
    slots[org] = slots.get(org, 0) + 1
    try:
        yield
    finally:
        left = slots[org] - 1
        if left > 0:
            slots[org] = left
        else:
            del slots[org]


@contextmanager
def hold(org: str | None) -> Iterator[None]:
    """Hold one of `org`'s in-flight slots, released however the block ends.
    RateLimitedError (429 RATE_LIMITED) when the org's share is all in use."""
    cap = inflight_cap()
    if not org or cap <= 0:
        yield
        return
    with _taken(_IN_FLIGHT, org, cap, "requests"):
        yield


@contextmanager
def vector_scan(org: str) -> Iterator[None]:
    """Hold one of `org`'s vector-scan slots for this request's memory search, released
    however the block ends; a request that holds one already takes no second.
    RateLimitedError (429 RATE_LIMITED) when the org's share is all in use."""
    cap = vector_scan_cap()
    if not org or cap <= 0 or _HOLDS_VECTOR_SCAN.get():
        yield
        return
    with _taken(_VECTOR_SCANS, org, cap, "memory searches scanning vectors"):
        mark = _HOLDS_VECTOR_SCAN.set(True)
        try:
            yield
        finally:
            _HOLDS_VECTOR_SCAN.reset(mark)
