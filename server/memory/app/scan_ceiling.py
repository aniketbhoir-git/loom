"""The scope-size flag: a namespace whose vectors pass `namespace_scan_ceiling_rows` is
past the size its exact vector scan is sized for (about a million rows), and a
`memory.set` into it says so on `degraded` (`namespace_over_scan_ceiling`). A flag, not a
bound: the write is stored as before.

The write never waits for the count. Each process keeps the namespace's count for
`namespace_scan_size_ttl_s`; a write that finds none, or an expired one, starts a
refresh beside its answer and is judged on what was kept, so the first writes after a
start or an expiry say nothing. `namespace.audit` reports the same ceiling from its own
read (`namespace_over_scan_ceiling`)."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable

from server.core.background import create_deferred_task
from server.memory.store.embeddings import namespace_vector_rows
from server.observability import degradations
from server.settings import settings

log = logging.getLogger(__name__)

# (org, namespace) -> (counted at on the monotonic clock, vector rows)
_counts: dict[tuple[str, str], tuple[float, int]] = {}
# The refreshes running, one per (org, namespace).
_refreshing: dict[tuple[str, str], asyncio.Task[None]] = {}
# Namespaces kept per process; past it the oldest count is dropped. Not a setting: it
# bounds the memory of an advisory cache.
_MAX_ENTRIES = 4096


def reset() -> None:
    _counts.clear()
    _refreshing.clear()


async def refresh(org: str, namespace: str, *, clock: Callable[[], float] = time.monotonic) -> None:
    """Count the namespace's vector rows again and keep the count. A failed count keeps
    the old one: the flag is advisory."""
    key = (org, namespace)
    try:
        rows = await namespace_vector_rows(org, namespace)
    except Exception as e:  # noqa: BLE001 — an advisory count must not fail anything
        log.warning("scan ceiling count %s/%s failed: %s", org, namespace, e)
        return
    if key not in _counts and len(_counts) >= _MAX_ENTRIES:
        _counts.pop(min(_counts, key=lambda k: _counts[k][0]), None)
    _counts[key] = (clock(), rows)


def flag_write(org: str, namespace: str, *, clock: Callable[[], float] = time.monotonic) -> None:
    """Note `namespace_over_scan_ceiling` on this write's `degraded` when the kept count
    of the namespace's vector rows is past the ceiling; refresh a missing or expired
    count beside the answer."""
    ceiling = int(settings.namespace_scan_ceiling_rows)
    if ceiling <= 0:
        return
    key = (org, namespace)
    kept = _counts.get(key)
    if (kept is None or clock() - kept[0] >= settings.namespace_scan_size_ttl_s) and (
        key not in _refreshing
    ):
        task = create_deferred_task(refresh(org, namespace, clock=clock), name="scan-ceiling-count")
        _refreshing[key] = task
        task.add_done_callback(lambda _: _refreshing.pop(key, None))
    if kept is not None and kept[1] > ceiling:
        degradations.partial(
            "search",
            "namespace_over_scan_ceiling",
            f"the namespace's vectors are past {ceiling} rows; its exact scan slows",
        )
