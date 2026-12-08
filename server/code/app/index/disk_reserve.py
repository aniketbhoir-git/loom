"""The free-space reserve a code-index job keeps on the filesystems it writes: checked
before the job starts and sampled while it runs, so a job that would fill a disk shared
with the rest of the deployment stops first. A sample, not a reservation: other writers
can use the space between two samples."""

from __future__ import annotations

import asyncio
import logging
import math
import shutil
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

from server.code.app.index.tier_health import ToolOutputError
from server.core.ch import set_query_tag
from server.core.shielded import finish_cleanup
from server.settings import settings

logger = logging.getLogger("loom.code_index.disk_reserve")

GIB = 1024**3


class DiskReserveReached(ToolOutputError):
    """A filesystem the job writes is at or below `code_min_free_disk_gb` (record kind
    `disk`), or its free space could not be read (kind `unknown`: nothing says the disk
    is full)."""

    def __init__(self, message: str, *, kind: str = "disk") -> None:
        super().__init__(message, kind=kind)


async def check(paths: tuple[Path, ...]) -> None:
    """Raise `DiskReserveReached` when any of `paths` has no more than the reserve free,
    or when its free space cannot be read (kind `unknown`)."""
    reserve_gb = settings.code_min_free_disk_gb  # once: a live override may land mid-check
    reserve = math.ceil(reserve_gb * GIB)
    for path in paths:
        try:
            free = (await asyncio.to_thread(shutil.disk_usage, path)).free
        except OSError as exc:
            logger.warning("cannot read the free space at %s", path, exc_info=True)
            raise DiskReserveReached(
                f"cannot read the free space at {path}", kind="unknown"
            ) from exc
        if free <= reserve:
            raise DiskReserveReached(
                f"{math.floor(free / GIB * 10) / 10:.1f} GiB free at {path}, at or below the "
                f"{reserve_gb:g} GiB reserve (LOOM_CODE_MIN_FREE_DISK_GB)"
            )


async def _watch(paths: tuple[Path, ...]) -> None:
    set_query_tag("code.disk_reserve")
    while True:
        await asyncio.sleep(settings.code_disk_check_interval_s)
        await check(paths)


async def _stop(*tasks: asyncio.Task[Any]) -> None:
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def guarded[T](work: Coroutine[Any, Any, T], paths: tuple[Path, ...]) -> T:
    """Run `work` while the reserve holds on `paths`: checked before it starts, sampled
    every `code_disk_check_interval_s` while it runs and once after it returns, since
    output written under pressure may be cut short. A breach cancels `work`, waits for
    its own cleanup (a repository job reaps its children) and raises
    `DiskReserveReached`."""
    try:
        await check(paths)
    except BaseException:
        work.close()  # never started: nothing to clean up, and no un-awaited warning
        raise
    job = asyncio.create_task(work)
    monitor = asyncio.create_task(_watch(paths))
    try:
        done, _ = await asyncio.wait({job, monitor}, return_when=asyncio.FIRST_COMPLETED)
        if monitor in done:
            await monitor
        result = await job
        await check(paths)
    finally:
        # A caller's cancellation must not cut the job's cleanup short, nor let the
        # caller remove the job's files while its children still write them.
        await finish_cleanup(_stop(job, monitor), name="code.disk_reserve.stop")
    if not monitor.cancelled():
        monitor.result()  # a breach the monitor saw while the last check ran
    return result
