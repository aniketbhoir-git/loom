"""The scope-size flag: a namespace whose vectors pass `namespace_scan_ceiling_rows` is
past the size its exact vector scan is sized for (about a million rows), and a
`memory.set` into it says so on `degraded` (`namespace_over_scan_ceiling`). A flag, not a
bound: the write is stored as before.

The note rides the request's `degraded`, so an op that writes through `memory.set`'s path
(`memory.pin`, `memory.move`, a procedure save, ...) carries it too: the namespace it
wrote into is past what its search is sized for.

The write never waits for the count. Each process keeps the namespace's count for
`namespace_scan_size_ttl_s`; a write that finds none, or an expired one, starts a
refresh beside its answer and is judged on what was kept: an expired count until the new
one lands, nothing when there is none yet (after a start, or once the namespace's count
was evicted). At most `_MAX_REFRESHING` counts run at once, so a process writing into
more namespaces than it keeps does not send a count with every write. `namespace.audit`
reports the same ceiling from the same count (`vector_rows`, finding
`namespace_over_scan_ceiling`)."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from server.core.background import create_deferred_task
from server.embedding import get_embedder
from server.memory.store import embeddings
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
# Counts running at once per process; a write that finds this many skips its refresh.
# Not a setting: it bounds the ClickHouse load of an advisory cache.
_MAX_REFRESHING = 8


def reset() -> None:
    _counts.clear()
    _refreshing.clear()


async def vector_rows(org: str, namespace: str, *, ch: Any = None) -> int:
    """The namespace's vector rows its exact scan reads (`namespace_vector_rows`), of the
    model searches embed with."""
    return await embeddings.namespace_vector_rows(org, namespace, get_embedder().model_name, ch=ch)


async def refresh(org: str, namespace: str) -> None:
    """Count the namespace's vector rows again and keep the count. A failed count keeps
    the old one: the flag is advisory."""
    key = (org, namespace)
    try:
        rows = await vector_rows(org, namespace)
    except Exception as e:  # noqa: BLE001 — an advisory count must not fail anything
        log.warning("scan ceiling count %s/%s failed: %s", org, namespace, e)
        return
    if key not in _counts and len(_counts) >= _MAX_ENTRIES:
        _counts.pop(min(_counts, key=lambda k: _counts[k][0]), None)
    _counts[key] = (time.monotonic(), rows)


def flag_write(org: str, namespace: str) -> None:
    """Note `namespace_over_scan_ceiling` on this write's `degraded` when the kept count
    of the namespace's vector rows is past the ceiling; refresh a missing or expired
    count beside the answer."""
    ceiling = int(settings.namespace_scan_ceiling_rows)
    if ceiling <= 0:
        return
    key = (org, namespace)
    kept = _counts.get(key)
    stale = kept is None or time.monotonic() - kept[0] >= settings.namespace_scan_size_ttl_s
    if stale and key not in _refreshing and len(_refreshing) < _MAX_REFRESHING:
        task = create_deferred_task(refresh(org, namespace), name="scan-ceiling-count")
        _refreshing[key] = task
        task.add_done_callback(lambda _: _refreshing.pop(key, None))
    if kept is not None and kept[1] > ceiling:
        degradations.partial(
            "search",
            "namespace_over_scan_ceiling",
            f"the namespace's vectors are past {ceiling} rows; its exact scan slows",
        )
