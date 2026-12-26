"""`loom backup prepare | run | restore`: native ClickHouse backups of the three table
groups (`server/core/backup_groups.py`) to `backup_destination`, each recorded in
`loom.backup_points` (`server/core/backup_points.py`), and the restore of one path per
group into a fresh database.

`BACKUP` copies no lightweight-update patch part, so a run first folds the patches of its
group's tables and probes that every part reads the same with and without them. The part
log then shows whether a patch part was written while the backup ran; such a backup is
taken once more. A mutation in flight does not hold a backup back: the path names the
creation of the oldest one, where the reconcile after a restore starts its replay. Only a
patch left in a partition such a mutation has still to do fails the run at once, since its
fold would run after the mutation.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import getpass
import hashlib
import json
import logging
import re
import sys
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Final, NamedTuple

from server import __version__
from server.cli._apply import add_apply_flags
from server.cli._ch import run_connected, run_restore_step, writes
from server.cli.restore import StepTime, timed
from server.core import backup_points, patch_parts, replicas
from server.core.backup_groups import (
    DESTINATION_RE,
    FULL_EVERY,
    GROUPS,
    LAYOUT,
    PATH_RE,
    RESTORE_PREFIX,
    RUNNING_STALE,
    BackupPath,
    Group,
    Restore,
    backup_path,
    backup_statement,
    destination,
    parse_path,
    restore_statement,
    structure_copies,
    structure_statement,
    tables_of,
    truncate_statement,
)
from server.core.backup_points import Attempt, PointRow, PointStatus
from server.core.ch import query_tag, set_query_tag
from server.core.ch_names import database
from server.core.datetimes import iso_utc_ms
from server.core.past_time import CLOCK_MARGIN_S
from server.core.patch_parts import Mutation
from server.core.replicas import FIRST_SEEN_S, REPLICA_SKEW_S
from server.core.retention_stamps import EPOCH, read_time
from server.settings import settings

log = logging.getLogger(__name__)

POLL_S: Final = 5.0  # not a setting: the pace of a wait's reads, which changes no outcome
# How long a run waits for its folds, for a lightweight update already running, or for
# another backup or restore where the server runs one at a time.
WAIT_S: Final = 600.0  # not a setting: a run that gives up runs again at its next schedule
FOLD_ROUNDS: Final = 3
BACKUP_ENDS: Final = frozenset({"BACKUP_CREATED", "BACKUP_FAILED"})
RESTORE_ENDS: Final = frozenset({"RESTORED", "RESTORE_FAILED"})
NO_DESTINATION: Final = (
    "LOOM_BACKUP_DESTINATION is not set: name a named collection on a bucket "
    "(s3:<collection>) or a backup disk (disk:<disk>)"
)
SCHEDULE: Final = (
    "schedule: governance and memory every 30 minutes "
    "(loom backup run --group governance --group memory); content daily "
    "(loom backup run --group content); a full every 7 days or with --full"
)
ONE_AT_A_TIME: Final = (
    "this server takes one backup or restore at a time (allow_concurrent_backups off)"
)
# On such a server each 30-minute run fails once a content backup has held it WAIT_S.
SERIAL_SCHEDULE: Final = (
    f"{ONE_AT_A_TIME}: governance and memory backups fail while a content backup runs, and a "
    "long one puts them past their 1-hour recovery point. Turn allow_concurrent_backups on"
)
_NOT_IN_BACKUP = re.compile(r"Table (\S+) not found in backup")
_DIFFERENT_TABLE = re.compile(r"While checking table (\S+)\. ")
_NO_VOLUME = re.compile(r"No such volume `([^`]+)`")
# What the migrations shape a table's definition from. A restore's migrate reads it from
# its own environment and ClickHouse user, and `RESTORE` refuses a table whose definition
# differs.
DEFINITION_SETTINGS: Final = (
    "LOOM_EMBEDDING_DIM (the width of the vector tables), LOOM_KNOWLEDGE_TEXT_INDEX_MERGES "
    "(the merge settings of loom.chunks), LOOM_CH_REPLICATED_MERGETREE (the table engine) "
    "and whether the ClickHouse user may turn on enable_quantized_codec and "
    "allow_suspicious_codecs (the codec of the vector tables)"
)


def _add_backup_parser(sub: Any) -> None:
    p = sub.add_parser(
        "backup",
        help="Take native ClickHouse backups of Loom's table groups to backup_destination, "
        "record each one in loom.backup_points, and restore them into a fresh database.",
    )
    bsub = p.add_subparsers(dest="backup_cmd", required=True, metavar="COMMAND")
    prepare = bsub.add_parser(
        "prepare",
        help="Check backup_destination, fold the lightweight-update patch parts of each "
        "group's tables and probe that none is left unfolded, then print the backup "
        "schedule. Writes nothing but the folds.",
    )
    _add_groups(prepare)
    prepare.set_defaults(func=_cmd_prepare)
    run = bsub.add_parser(
        "run",
        help="Back up each named group, in the order given: fold and probe its patch parts, "
        "take a BACKUP incremental on its last full one (a full every 7 days, or with "
        "--full) and record its point. Prints the path loom backup restore takes.",
    )
    _add_groups(run)
    run.add_argument("--full", action="store_true", help="take a full backup, with no base")
    run.add_argument(
        "--json",
        action="store_true",
        help="print one JSON object per group: group, point, status, path, seconds",
    )
    run.set_defaults(func=_cmd_run)
    restore = bsub.add_parser(
        "restore",
        help="With every server and worker stopped, restore one path per group, all of one "
        "migration head, into a fresh database of the source's name: migrate it to that "
        "head, restore the groups' tables, print the next step, then apply this "
        "build's later migrations. Dry run by default.",
    )
    restore.add_argument(
        "--from",
        dest="sources",
        action="append",
        required=True,
        metavar="GROUP=PATH",
        help="a group and the path loom backup run printed for it; once per group",
    )
    add_apply_flags(
        restore,
        writes="migrate the fresh database, restore the groups' tables into it and migrate "
        "it to this build",
    )
    restore.set_defaults(func=_cmd_restore)


def _add_groups(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--group",
        dest="groups",
        action="append",
        required=True,
        choices=GROUPS,
        help="governance, memory or content; repeat it for more than one",
    )


# -- shared reads ---------------------------------------------------------------------------


class _Failed(Exception):
    """A step that ends the group's attempt, with the exit code the command answers."""

    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.code = code


def _digest(path: str) -> str:
    """What `destination_digest` holds: the destination and path without naming either."""
    m = DESTINATION_RE.fullmatch(settings.backup_destination)
    kind, name = m.groups() if m else ("", "")
    return hashlib.sha256(f"{kind}:{name}:{path}".encode()).hexdigest()


def operator_actor() -> str:
    """The operating-system user who ran the command, as a `loom.backup_points` row names it."""
    return f"cli:{getpass.getuser()}"


async def _server_now(ch: Any) -> datetime:
    row = await ch.query_one("SELECT now64(3) AS t")
    return read_time((row or {}).get("t"))


def _destination_check() -> tuple[str, dict[str, str], str]:
    """The read that counts `backup_destination` on the connected server, its parameters,
    and why the destination is missing when it counts 0; the caller names its command.
    system.named_collections lists a collection only to a user that holds SHOW NAMED
    COLLECTIONS on it."""
    m = DESTINATION_RE.fullmatch(settings.backup_destination)
    if m is None:
        raise ValueError(NO_DESTINATION)
    kind, name = m.groups()
    if kind == "s3":
        return (
            "SELECT count() AS n FROM system.named_collections WHERE name = {name:String}",
            {"name": name},
            f"named collection {name} is not defined on this server, or this user lacks "
            "SHOW NAMED COLLECTIONS on it",
        )
    return (
        "SELECT count() AS n FROM system.disks WHERE name = {name:String}",
        {"name": name},
        f"backup disk {name} is not configured",
    )


async def _destination_missing(ch: Any) -> str:
    """Why `backup_destination` names nothing on the server `ch` reaches, or ''."""
    sql, params, missing = _destination_check()
    row = await ch.query_one(sql, params)
    return "" if int((row or {}).get("n") or 0) else missing


async def _existing_tables(ch: Any) -> dict[str, str]:
    """`loom.<name>` -> engine of each MergeTree-family table of the schema."""
    rows = await ch.query_all(
        "SELECT name, engine FROM system.tables WHERE database = {db:String}"
        " AND engine LIKE '%MergeTree%' AND NOT startsWith(name, '.inner')",
        params={"db": database()},
    )
    return {f"loom.{r['name']}": str(r["engine"]) for r in rows}


async def _fold_and_probe(tables: Sequence[str], cluster: str, ch: Any) -> list[tuple[str, str]]:
    """Fold every partition of `tables` that holds an unfolded patch on a replica of
    `cluster`, then probe each table with patched partitions; again while a part differs,
    at most FOLD_ROUNDS times. The (table, partition) pairs folded."""
    wanted = set(tables)
    folded: list[tuple[str, str]] = []
    differing: dict[str, tuple[int, list[str]]] = {}
    for _ in range(FOLD_ROUNDS):
        unfolded = await patch_parts.unfolded(cluster=cluster, ch=ch)
        due = {(u.table, u.partition_id) for u in unfolded if u.table in wanted}
        # A part that still differs is folded whatever the mutation log says of it.
        due |= {(t, p) for t, (_, parts) in differing.items() for p in parts}
        if due:
            await _fold(sorted(due), tables, cluster, ch)
            folded += sorted(due)
        differing = {}
        for table, partitions in (await patch_parts.patched_partitions(tables, ch=ch)).items():
            if n := await patch_parts.probe(table, partitions, ch=ch):
                differing[table] = (n, partitions)
        if not differing:
            return folded
    table, (n, _) = next(iter(differing.items()))
    raise _Failed(f"{table}: {n} parts still differ after {FOLD_ROUNDS} folds")


async def _fold(due: list[tuple[str, str]], tables: Sequence[str], cluster: str, ch: Any) -> None:
    """Fold each (table, partition) of `due`, then wait up to WAIT_S until no fold of them
    is unfinished on a replica of `cluster`. A replicated table lists a new mutation up to
    FIRST_SEEN_S late, so a fold the mutation log lists neither unfinished nor done counts
    as done only once that long has passed since it was sent. The finished folds are read
    after the unfinished ones, so a fold listed between the two reads is waited for. A fold
    runs on a part only after every older mutation of it, so one that would wait behind
    another mutation, such as an erasure's, fails the attempt at once and names it, as does
    a fold ClickHouse reports failing."""
    _refuse_held_back(due, await patch_parts.pending_mutations(tables, cluster=cluster, ch=ch))
    since = await _server_now(ch) - timedelta(seconds=REPLICA_SKEW_S)
    for table, partition_id in due:
        await patch_parts.fold(table, partition_id, wait=False, ch=ch)
    wanted, unlisted = set(due), set(due)
    sent = time.monotonic()
    deadline = sent + WAIT_S
    while True:
        pending = await patch_parts.pending_mutations(tables, cluster=cluster, ch=ch)
        folds = [m for m in pending if m.fold is not None and (m.table, m.fold) in wanted]
        unlisted.difference_update((f.table, f.fold) for f in folds)
        if time.monotonic() - sent >= FIRST_SEEN_S:
            unlisted.clear()
        if unlisted:
            unlisted -= await patch_parts.folds_done(tables, since, cluster=cluster, ch=ch)
        if not folds and not unlisted:
            return
        for f in folds:
            if f.fail_reason:
                raise _Failed(
                    f"{f.table}: the fold of partition {f.fold} fails: {_first_line(f.fail_reason)}"
                )
            _refuse_held_back([(f.table, str(f.fold))], pending, created=f.created)
        if time.monotonic() >= deadline:
            table, partition_id = (folds[0].table, str(folds[0].fold)) if folds else min(unlisted)
            raise _Failed(
                f"{table}: the fold of partition {partition_id} is not done after {WAIT_S:.0f} s"
            )
        await asyncio.sleep(POLL_S)


def _refuse_held_back(
    due: Iterable[tuple[str, str]], pending: list[Mutation], *, created: datetime | None = None
) -> None:
    """Fail the attempt when a fold of a (table, partition) of `due`, created at `created`
    or now, would wait behind a mutation other than a fold with a part of that partition
    still to do."""
    for table, partition_id in due:
        for m in pending:
            if (
                m.fold is None
                and m.table == table
                and partition_id in m.partitions
                and (created is None or m.created <= created)
            ):
                raise _Failed(
                    f"{table}: the fold of partition {partition_id} waits behind mutation "
                    f"{m.mutation_id}, created {iso_utc_ms(m.created)}: run the backup again once "
                    "it ends"
                )


# -- prepare --------------------------------------------------------------------------------


def _cmd_prepare(args: argparse.Namespace) -> int:
    groups: list[Group] = list(dict.fromkeys(args.groups))
    if not settings.backup_destination:
        print(f"loom backup: {NO_DESTINATION}", file=sys.stderr)
        return 2

    async def _go(ch: Any) -> int:
        set_query_tag("backup.prepare")
        if missing := await _destination_missing(ch):
            print(f"loom backup: {missing}", file=sys.stderr)
            return 1
        existing = await _existing_tables(ch)
        cluster = await replicas.cluster(ch)
        for group in groups:
            tables = tables_of(group, existing)
            try:
                folded = await _fold_and_probe(tables, cluster, ch)
            except _Failed as e:
                print(f"loom backup: {e}", file=sys.stderr)
                return e.code
            print(f"{group}: {len(tables)} tables: {', '.join(tables)}")
            names = ", ".join(f"{t} {p}" for t, p in folded) or "none"
            print(f"  folded partitions: {names}; parts that differ: 0")
        print(SCHEDULE)
        if await _one_at_a_time(ch):
            print(f"loom backup: {SERIAL_SCHEDULE}", file=sys.stderr)
        return 0

    return run_connected(_go, org_free=writes("folds the patch parts of the deployment's tables"))


# -- run ------------------------------------------------------------------------------------


@dataclass
class Outcome:
    """One group's end, as `--json` prints it."""

    group: Group
    status: str  # completed, failed or refused
    code: int
    point: datetime | None = None
    path: str = ""
    seconds: float = 0.0

    def json(self) -> dict[str, Any]:
        return {
            "group": self.group,
            "point": iso_utc_ms(self.point) if self.point else None,
            "status": self.status,
            "path": self.path,
            "seconds": self.seconds,
        }


@dataclass
class _Run:
    """One attempt at a group's backup, from its `running` row to its end."""

    group: Group
    tables: list[str]
    engines: dict[str, str]
    cluster: str  # the replicas the run's reads ask (`replicas.cluster`)
    retake: bool
    # The patch parts the attempt before found in the part log: written before this one's
    # point, so its fold took them in and its own read leaves them out.
    covered: frozenset[tuple[str, str]] = frozenset()
    found: frozenset[tuple[str, str]] = frozenset()  # the other parts its own read found
    point: datetime = EPOCH
    started: float = 0.0  # time.monotonic() at the point
    detail: dict[str, Any] = field(default_factory=dict)

    def row(self, status: PointStatus, finished: datetime, **extra: Any) -> PointRow:
        return PointRow(
            table_group=self.group,
            point=self.point,
            started_at=self.point,
            finished_at=finished,
            status=status,
            actor=operator_actor(),
            detail=dict(self.detail),
            **extra,
        )


def _cmd_run(args: argparse.Namespace) -> int:
    groups: list[Group] = list(dict.fromkeys(args.groups))
    if not settings.backup_destination:
        print(f"loom backup: {NO_DESTINATION}", file=sys.stderr)
        return 2

    async def _go(ch: Any) -> int:
        set_query_tag("backup.run")
        if missing := await _destination_missing(ch):
            print(f"loom backup: {missing}", file=sys.stderr)
            return 1
        outcomes = []
        for group in groups:
            set_query_tag(f"backup.run.{group}")
            outcome = await run_group(group, full=args.full, quiet=args.json, ch=ch)
            outcomes.append(outcome)
            if args.json:
                print(json.dumps(outcome.json()), flush=True)
        set_query_tag("")
        if all(o.status == "completed" for o in outcomes):
            with query_tag("backup.run.retire_keys"):
                await _retire_keys(ch, quiet=args.json)
        return max(o.code for o in outcomes)

    return run_connected(_go, org_free=writes("records the deployment's native backups"))


async def run_group(group: Group, *, full: bool, quiet: bool, ch: Any) -> Outcome:
    """Back up `group` once, or twice when a patch part was written while it ran."""
    started = time.monotonic()
    now = await _server_now(ch)
    for running in await backup_points.open_running(ch=ch):
        if running.table_group != group:
            continue
        if running.point >= now - RUNNING_STALE:
            started_at = iso_utc_ms(running.point)
            print(
                f"loom backup: a backup of {group} started at {started_at} is running",
                file=sys.stderr,
            )
            return Outcome(group, "refused", 2, seconds=round(time.monotonic() - started, 3))
        await _record_end(running, "stale: no end recorded", now, ch)
    engines = await _existing_tables(ch)
    tables = tables_of(group, engines)
    cluster = await replicas.cluster(ch)
    covered: frozenset[tuple[str, str]] = frozenset()
    for retake in (False, True):
        run = _Run(group, tables, engines, cluster, retake, covered)
        outcome = await _attempt(run, full=full, quiet=quiet, ch=ch)
        if outcome is not None:
            outcome.seconds = round(time.monotonic() - started, 3)
            return outcome
        covered = run.found
    raise AssertionError("the retake ends with an outcome")  # pragma: no cover


async def _record_end(attempt: Attempt, error: str, finished: datetime, ch: Any) -> None:
    """A `failed` row for an attempt whose last row says `running`."""
    await backup_points.record(
        PointRow(
            table_group=attempt.table_group,
            point=attempt.point,
            started_at=attempt.point,
            finished_at=finished,
            status="failed",
            base_point=attempt.base_point,
            actor=operator_actor(),
            detail={**attempt.detail, "error": error},
        ),
        ch=ch,
    )


async def _attempt(run: _Run, *, full: bool, quiet: bool, ch: Any) -> Outcome | None:
    """One attempt at a group's backup, from its `running` row to its end; None when it is
    to be taken once more."""
    run.point, run.started = await _server_now(ch), time.monotonic()
    head = await backup_points.migration_head(ch)
    run.detail = {
        "schema_head": head,
        "tables": run.tables,
        "loom_version": __version__,
        "retaken": run.retake,
    }
    await backup_points.record(run.row("running", run.point), ch=ch)
    try:
        return await _take(run, head, full=full, quiet=quiet, ch=ch)
    except _Failed as e:
        await _fail(run, str(e), ch)
        return Outcome(run.group, "failed", e.code, point=run.point)
    except asyncio.CancelledError:
        await _fail(run, "interrupted", ch)
        raise
    except Exception as e:  # noqa: BLE001 — a failed backup records its end, so no running row outlives it
        await _fail(run, f"{type(e).__name__}: {_first_line(str(e))}", ch)
        return Outcome(run.group, "failed", 1, point=run.point)


async def _fail(run: _Run, reason: str, ch: Any) -> None:
    print(f"loom backup: {run.group}: {reason}", file=sys.stderr)
    run.detail["error"] = reason
    await backup_points.record(run.row("failed", await _server_now(ch)), ch=ch)


def _first_line(error: str) -> str:
    """A ClickHouse error without its stack trace."""
    return error.split(", Stack trace")[0].split("\n")[0].strip()


async def _take(run: _Run, head: int, *, full: bool, quiet: bool, ch: Any) -> Outcome | None:
    group, tables, cluster = run.group, run.tables, run.cluster
    step = time.monotonic()
    await _fold_and_probe(tables, cluster, ch)
    log.info("backup %s: folded and probed in %.1f s", group, time.monotonic() - step)
    if busy := await _wait(lambda: patch_parts.updates_running(tables, cluster=cluster, ch=ch)):
        raise _Failed(f"a lightweight update is running on {busy[0]}")
    # A fold changes no value a read returns, so it is no mutation in flight.
    pending = await patch_parts.pending_mutations(tables, cluster=cluster, ch=ch)
    in_flight = [m for m in pending if m.fold is None]
    since = min((m.created for m in in_flight), default=None)
    run.detail["mutations_in_flight"] = [
        {"table": m.table, "mutation_id": m.mutation_id, "create_time": iso_utc_ms(m.created)}
        for m in in_flight
    ]
    run.detail["in_flight_since"] = iso_utc_ms(since) if since else None
    if await _wait(lambda: _other_backups(cluster, ch)):
        raise _Failed(f"another backup or restore is running, and {ONE_AT_A_TIME}")
    # The sync waits only for the parts this replica has still to fetch, so a replica down
    # holds it back only when it alone has a part, which the backup would then lack: the
    # sync fails after `receive_timeout`, and the run with it.
    for table in tables:
        if "Replicated" in run.engines[table] or run.engines[table].startswith("Shared"):
            await ch.execute(f"SYSTEM SYNC REPLICA {table} LIGHTWEIGHT")
    base = None if full else await _base(group, run.point, ch)
    path = backup_path(group, run.point, head, since, retake=run.retake)
    run.detail["path"] = path
    dest = destination(settings.backup_destination, path)
    base_dest = destination(settings.backup_destination, base.detail["path"]) if base else None
    backup_id = "loom-" + path.replace("/", "-")
    step = time.monotonic()
    await ch.execute(backup_statement(tables, dest, backup_id=backup_id, base=base_dest))
    # A run ends within RUNNING_STALE of its point, so no later run reads its `running` row
    # as stale while it goes on; a BACKUP still in progress then goes on in the server.
    limit = RUNNING_STALE.total_seconds() - (time.monotonic() - run.started)
    status, error, size = await _poll(backup_id, BACKUP_ENDS, cluster, ch, limit_s=limit)
    if status != "BACKUP_CREATED":
        raise _Failed(error or status)
    # A patch part written once the backup ended is no part of it.
    ended = await _server_now(ch)
    log.info("backup %s: BACKUP took %.1f s", group, time.monotonic() - step)
    run.detail["bytes"] = size
    await patch_parts.flush_part_log(cluster=cluster, ch=ch)
    found = await patch_parts.patches_written_since(
        tables, run.point, until=ended, cluster=cluster, ch=ch
    )
    run.found = frozenset(found) - run.covered
    if run.found:
        table, part = min(run.found)
        reason = f"patch part {part} on {table} written during the backup"
        if run.retake:
            raise _Failed(reason)
        await _fail(run, f"{reason}; taking it again", ch)
        return None
    finished = await _server_now(ch)
    await backup_points.record(
        run.row(
            "completed",
            finished,
            base_point=base.point if base else EPOCH,
            destination_digest=_digest(path),
        ),
        ch=ch,
    )
    if not quiet:
        kind = f"incremental on {iso_utc_ms(base.point)}" if base else "full"
        print(f"{group}: point {iso_utc_ms(run.point)}, {size} bytes to {path} ({kind})")
        if since:
            print(f"  mutations in flight since {iso_utc_ms(since)}")
        print(f"  restore: loom backup restore --from {group}={path}")
    return Outcome(group, "completed", 0, point=run.point, path=path)


async def _wait[T](busy: Callable[[], Awaitable[T]]) -> T:
    """`busy()` once it reads empty, polling every POLL_S up to WAIT_S; its last reading."""
    deadline = time.monotonic() + WAIT_S
    while True:
        found = await busy()
        if not found or time.monotonic() >= deadline:
            return found
        await asyncio.sleep(POLL_S)


async def _one_at_a_time(ch: Any) -> bool:
    """Whether the server takes one backup or restore at a time (`allow_concurrent_backups`
    off; ClickHouse's default is on)."""
    row = await ch.query_one(
        "SELECT count() AS n, any(value) AS v FROM system.server_settings"
        " WHERE name = 'allow_concurrent_backups'"
    )
    return bool(int((row or {}).get("n") or 0)) and str(row["v"]).lower() in ("0", "false")


async def _other_backups(cluster: str, ch: Any) -> bool:
    """Whether a backup or restore runs on any replica of `cluster`, on a server that takes
    one at a time: each lists only its own, and the statement may reach any of them."""
    if not await _one_at_a_time(ch):
        return False
    row = await ch.query_one(
        *replicas.read(
            cluster,
            "SELECT count() AS n FROM {backups} WHERE status IN ('CREATING_BACKUP', 'RESTORING')",
            {},
            skip_unavailable=True,
        )
    )
    return bool(int((row or {}).get("n") or 0))


async def _base(group: Group, point: datetime, ch: Any) -> Attempt | None:
    """The group's newest full backup within FULL_EVERY on this destination, or None for a
    full one."""
    since = point - FULL_EVERY
    for attempt in await backup_points.attempts(group, "completed", since=since, ch=ch):
        path = str(attempt.detail.get("path") or "")
        if (
            attempt.base_point == EPOCH
            and PATH_RE.fullmatch(path)
            and attempt.destination_digest == _digest(path)
        ):
            return attempt
    return None


async def _poll(
    op_id: str, ends: frozenset[str], cluster: str, ch: Any, *, limit_s: float | None = None
) -> tuple[str, str, int]:
    """(status, error, bytes) of a BACKUP or RESTORE sent ASYNC, once it ended, or once
    `limit_s` seconds passed. A restore, which an operator runs and watches, has no limit.
    Read on every replica of `cluster`: only the one the statement reached lists it, and a
    poll may reach another."""
    deadline = None if limit_s is None else time.monotonic() + limit_s
    sql, params = replicas.read(
        cluster,
        "SELECT status, error, total_size FROM {backups} WHERE id = {{id:String}}",
        {"id": op_id},
        skip_unavailable=True,
    )
    while True:
        row = await ch.query_one(sql, params)
        if row is None:
            return "MISSING", f"{op_id} is not in system.backups of any replica", 0
        status = str(row["status"])
        if status in ends:
            return status, _first_line(str(row["error"] or "")), int(row["total_size"] or 0)
        if deadline is not None and time.monotonic() >= deadline:
            return status, f"{op_id} is still {status} in system.backups after {limit_s:.0f} s", 0
        await asyncio.sleep(POLL_S)


async def _retire_keys(ch: Any, *, quiet: bool) -> None:
    """Destroy the governance journal's month keys no restorable backup needs. The backups
    completed whatever happens here."""
    from server.core import governance_journal_keys, pg
    from server.core import governance_journal_store as journal_store

    try:
        store = journal_store.open_store()
        if store is None:
            return
        periods = await governance_journal_keys.retire_data_keys(
            store, ch=ch, now=datetime.now(UTC), margin=pg.write_margin()
        )
    except Exception as e:  # noqa: BLE001 — the backups completed; a key kept is retired by the next run
        log.warning("governance journal: data keys not retired: %s", e)
        return
    if periods and not quiet:
        print(f"governance journal: destroyed the data keys of {', '.join(periods)}")


# -- restore --------------------------------------------------------------------------------


def _cmd_restore(args: argparse.Namespace) -> int:
    pairs = []
    for source in args.sources:
        group, sep, path = source.partition("=")
        if not sep or group not in GROUPS:
            print(
                f"loom backup restore: --from {source}: name a group (governance, memory or "
                "content), then = and the path loom backup run printed",
                file=sys.stderr,
            )
            return 2
        pairs.append((group, path))
    return restore_groups(pairs, apply=not args.dry_run)


def restore_refusal(pairs: Sequence[tuple[str, str]]) -> tuple[dict[Group, BackupPath], str]:
    """The paths by group, or why they cannot be restored together, after `RESTORE_PREFIX`."""
    from server.core.paths import MIGRATIONS_DIR
    from server.core.schema.journal import migration_number

    if not pairs:
        return {}, "loom backup restore: name the path of each group (--from <group>=<path>)"
    parsed: dict[Group, BackupPath] = {}
    for group, path in pairs:
        try:
            found = parse_path(path)
        except ValueError as e:
            return {}, str(e)
        if found.group != group:
            return {}, (
                f"{RESTORE_PREFIX}--from {group}={path}: the path holds a {found.group} backup"
            )
        if found.layout > LAYOUT:
            return {}, (
                f"{RESTORE_PREFIX}--from {group}={path}: the path names backup layout "
                f"{found.layout}, newer than this build's {LAYOUT}: restore with a Loom build "
                "that writes it"
            )
        if found.group in parsed:
            return {}, f"{RESTORE_PREFIX}--from names {group} twice"
        parsed[found.group] = found
    heads: dict[int, list[str]] = {}
    for group, found in parsed.items():
        heads.setdefault(found.head, []).append(group)
    if len(heads) > 1:
        named = " and ".join(f"{h} ({', '.join(g)})" for h, g in sorted(heads.items()))
        return {}, (
            f"{RESTORE_PREFIX}the paths carry migration heads {named}: restore paths of "
            "one head. loom doctor names the newest head at which every group has a backup"
        )
    (head,) = heads
    numbers = {
        n for f in MIGRATIONS_DIR.glob("*.sql") if (n := migration_number(f.name)) is not None
    }
    newest = max(numbers)
    if head > newest:
        return {}, (
            f"{RESTORE_PREFIX}the backup was taken at migration head {head}, newer than "
            f"this build's {newest}: restore with a Loom build whose migrations reach {head}"
        )
    if head not in numbers:
        return {}, (
            f"{RESTORE_PREFIX}this build's migrations no longer hold {head}: restore "
            "with a Loom build that does"
        )
    return parsed, ""


def _migrate(target: int | None) -> int:
    from server.cli.serve import _cmd_migrate

    return _cmd_migrate(
        argparse.Namespace(
            target=target,
            status=False,
            dry_run=False,
            strict=False,
            migrations_dir=None,
            discard_failed_model_change=False,
        )
    )


def _next_steps(parsed: dict[Group, BackupPath]) -> list[str]:
    """What the operator runs next: the reconcile from each group's point (its backup
    point, or the earlier time mutations were in flight from) under the Postgres authority
    or with a governance journal store, else the removals to issue again from the earliest;
    and a line for each path taken while mutations were in flight."""
    from server.core import governance_journal_store as journal_store
    from server.core import pg

    start = iso_utc_ms(min(p.replay_from for p in parsed.values()))
    if pg.enabled() or journal_store.configured():
        points = " ".join(f"--point {g}={iso_utc_ms(p.replay_from)}" for g, p in parsed.items())
        lines = [f"next: loom reconcile --restored clickhouse {points}"]
    else:
        lines = [
            f"next: loom restore-cleanup, then issue again the deletes, refusals and "
            f"erasures made after {start}"
        ]
    for group, p in parsed.items():
        if p.in_flight_since is not None:
            lines.append(
                f"  {group}: mutations were in flight from {iso_utc_ms(p.in_flight_since)}; its "
                "point is that time"
            )
    return lines


def _restore_of(parsed: dict[Group, BackupPath]) -> Restore:
    """Where the restore of `parsed` takes each table from, by the layout each path names.
    Both paths hold a moved table when the path of the group it joined names that move's
    layout or a later one, as in every set this build writes, and the restore takes it
    from that path; otherwise only the path of the group it was in first holds it."""
    return Restore({g: p.layout for g, p in parsed.items()})


def _ledger_cuts(parsed: dict[Group, BackupPath]) -> dict[Group, datetime]:
    """Per group, the time after which an entry of the retention ledgers, backed up with
    the content group, may record a write that the restored rows of the group's tables
    lack: the group's point, less the margin between a Loom process's clock and the
    server's. A group not restored holds only what the migrate wrote, and takes the oldest
    point."""
    oldest = min(p.point for p in parsed.values())
    margin = timedelta(seconds=CLOCK_MARGIN_S)
    return {g: (parsed[g].point if g in parsed else oldest) - margin for g in GROUPS}


def restore_groups(
    pairs: Sequence[tuple[str, str]], *, apply: bool, timings: list[StepTime] | None = None
) -> int:
    """Restore one path per group into a fresh database; the exit code. Synchronous: each
    migrate and each ClickHouse step runs its own event loop and client."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise RuntimeError("restore_groups runs with no event loop running")
    steps = timings if timings is not None else []
    if not DESTINATION_RE.fullmatch(settings.backup_destination):
        print(f"loom backup restore: {NO_DESTINATION}", file=sys.stderr)
        return 2
    parsed, refused = restore_refusal(pairs)
    if refused:
        print(refused, file=sys.stderr)
        return 2
    head = next(iter(parsed.values())).head
    if not apply:
        _print_plan(parsed, head)
        return 0
    code = _target_refusal()
    if code:
        return code
    with timed(steps, "migrate"):
        code = _migrate(head)
    if code:
        print(f"loom migrate --target {head} failed: nothing was restored", file=sys.stderr)
        return 1
    with timed(steps, "restore"):
        code = run_restore_step(lambda ch: _restore_tables(ch, parsed))
    if code:
        return code
    for line in _next_steps(parsed):
        print(line)
    with timed(steps, "migrate"):
        code = _migrate(None)
    if code:
        print(
            f"loom migrate failed after the restore. The database is complete at migration "
            f"head {head}, with its views running. Run loom migrate again. If a migration's "
            f"precheck refused: with a Loom build whose newest migration is {head} and that "
            "reads every restored path, run the step above, then serve; upgrade once the "
            "precheck's condition holds",
            file=sys.stderr,
        )
        return 1
    print("restored; run the step above, then start the servers and workers")
    return 0


def _print_plan(parsed: dict[Group, BackupPath], head: int) -> None:
    """What `--apply` runs and sends after its checks of the target. The tables are the ones
    this build's migrations create through `head`, which the migrated target holds; the
    statement that stops a view depends on the database engine the migrate creates, so
    both forms are named."""
    from server.core.paths import MIGRATIONS_DIR
    from server.core.schema import view_cutover
    from server.core.schema.journal import live_tables, through_target
    from server.core.schema.vector_codec_ddl import CHAIN_SETTING, CODEC_SETTING

    existing = [
        f"loom.{t}" for t in live_tables(through_target(MIGRATIONS_DIR.glob("*.sql"), head))
    ]
    (stop, start), (coordinated_stop, coordinated_start) = (
        view_cutover.stop_start(engine) for engine in ("Atomic", "Replicated")
    )
    on_shared = "on a Replicated or Shared database"
    codecs = f"with {CODEC_SETTING} = 1 and {CHAIN_SETTING} = 1 where this user may turn them on"
    restore = _restore_of(parsed)
    print(f"would run: loom migrate --target {head}")
    print(
        f"would send, for each refreshable view: {stop} loom.<view> ({coordinated_stop} "
        f"{on_shared}), then wait until none refreshes"
    )
    for group, p in parsed.items():
        tables = restore.tables(group, existing)
        dest = destination(settings.backup_destination, p.path)
        for table in tables:
            print(f"would send: {truncate_statement(table)}")
        if copies := structure_copies(_reshaped(tables).tables, "<id>"):
            restore_id = f"loom-restore-{group}-<id>-structure"
            print(
                f"would send: {structure_statement(copies, dest, restore_id=restore_id)}, {codecs}"
            )
            print(
                "would exchange each table a migration sets the block-number columns on for "
                "its copy where the copy lacks them (EXCHANGE TABLES <table> AND <copy>), give "
                "each other table the TTL its copy carries (ALTER TABLE <table> MODIFY TTL "
                "<ttl>), then send DROP TABLE IF EXISTS <copy> SYNC for each copy"
            )
        restore_id = f"loom-restore-{group}-<id>"
        print(f"would send: {restore_statement(tables, dest, restore_id=restore_id)}, {codecs}")
        if group == "governance":
            print("would record each restored running row of loom.backup_points as failed")
    cuts = ", ".join(f"{g} {iso_utc_ms(t)}" for g, t in _ledger_cuts(parsed).items())
    print(
        f"would reset each retention ledger entry written after the cut of the group its "
        f"table was restored from ({cuts}), so the workers apply it again"
    )
    print(
        f"would send, for each refreshable view: {start} loom.<view> ({coordinated_start} "
        f"{on_shared})"
    )
    for line in _next_steps(parsed):
        print(line)
    print("would run: loom migrate")


def _target_refusal() -> int:
    """What `--apply` checks before its first migrate: the server holds the destination
    the backups were written to, and the database is fresh. Read, as the migrate's
    preflight reads, on a client with no database selected: a session whose database does
    not exist fails every statement, and an absent database is a fresh target, which the
    migrate creates. A refusal leaves the server as it was."""
    from server.core.schema import preflight

    db = database()
    sql, params, missing = _destination_check()
    tag = {"log_comment": "backup.restore"}
    try:
        ch = preflight.connect()
    except preflight.PreflightError as e:
        print(f"loom backup restore: {e}", file=sys.stderr)
        return 1
    try:
        found = int(ch.query(sql, parameters=params, settings=tag).result_rows[0][0])
        tables = int(
            ch.query(
                "SELECT count() FROM system.tables WHERE database = {db:String}",
                parameters={"db": db},
                settings=tag,
            ).result_rows[0][0]
        )
    finally:
        ch.close()
    if not found:
        print(
            f"loom backup restore: {missing}: define it here as on the server the backups "
            "were taken on, then run the restore again",
            file=sys.stderr,
        )
        return 2
    if tables:
        print(
            f"loom backup restore: {db} already holds {tables} tables: a restore goes into a "
            f"fresh database. Restore on another ClickHouse, or RENAME DATABASE {db} TO "
            f"{db}_damaged, drop its KeeperMap tables, and keep it until the reconcile and "
            f"the census pass. Only a database that a restore cut short wrote is dropped: "
            f"DROP DATABASE {db} SYNC, then run it again",
            file=sys.stderr,
        )
        return 2
    return 0


async def _restore_tables(ch: Any, parsed: dict[Group, BackupPath]) -> int:
    from server.core import governance_journal, instances, pg_mirrors
    from server.core.schema import view_cutover
    from server.core.schema.vector_codec_ddl import (
        CHAIN_SETTING,
        CODEC_SETTING,
        CODEC_SETTINGS_SQL,
        CodecSettings,
    )
    from server.knowledge.app.connected_restore import offline_refusal
    from server.storage import retention_state

    if refused := await offline_refusal(ch):
        print(f"loom backup restore: {refused}", file=sys.stderr)
        return 2
    if await instances.read_live(ch, all_deployments=True):
        print(
            "loom backup restore: loom.instances holds a live heartbeat: this ClickHouse's "
            "KeeperMap paths reach a running deployment. Give it a Keeper or a "
            "keeper_map_path_prefix of its own, or stop that deployment",
            file=sys.stderr,
        )
        return 2
    db = database()
    row = await ch.query_one(
        "SELECT engine FROM system.databases WHERE name = {db:String}", {"db": db}
    )
    stop, start = view_cutover.stop_start(str((row or {}).get("engine") or ""))
    views = [
        str(r["view"])
        for r in await ch.query_all(
            "SELECT DISTINCT view FROM system.view_refreshes WHERE database = {db:String}"
            " ORDER BY view",
            params={"db": db},
        )
    ]
    for view in views:
        await ch.execute(f"{stop} loom.{view}")
    running_sql = view_cutover.running_sql(str((row or {}).get("engine") or ""))
    timeout = float(settings.migrate_view_drain_timeout_s)

    async def refreshing() -> bool:
        found = await ch.query_one(running_sql, {"db": db, "view": ""})
        return bool(int((found or {}).get("n") or 0))

    deadline = time.monotonic() + timeout
    while await refreshing():
        if time.monotonic() >= deadline:
            print(
                f"loom backup restore: a refreshable view still refreshes after {timeout:.0f} s "
                "(migrate_view_drain_timeout_s): nothing was restored",
                file=sys.stderr,
            )
            return 1
        await asyncio.sleep(POLL_S)
    existing = await _existing_tables(ch)
    cluster = await replicas.cluster(ch)
    # A coded vector table restores only with the codec settings the migrate created it
    # under (`vector_codec_ddl`): each one this user may turn on.
    codec = CodecSettings.from_rows(await ch.query_all(CODEC_SETTINGS_SQL))
    coded = {name: 1 for name in (CODEC_SETTING, CHAIN_SETTING) if codec.settable(name)}
    restore = _restore_of(parsed)
    with (
        pg_mirrors.publishing(),
        governance_journal.ungoverned("a restore writes back the rows a backup held"),
        governance_journal.not_journalled("backup.restore"),
    ):
        for group, p in parsed.items():
            tables = restore.tables(group, existing)
            for table in tables:
                await _truncate(ch, table)
            code = await _restore_group(ch, cluster, group, p, tables, coded)
            if code:
                return code
            if group == "governance":
                now = await _server_now(ch)
                for running in await backup_points.open_running(ch=ch):
                    await _record_end(running, "restored copy", now, ch)
        await retention_state.reset_after_restore(ch, _ledger_cuts(parsed), restore)
    for view in views:
        await ch.execute(f"{start} loom.{view}")
    return 0


async def _truncate(ch: Any, table: str) -> None:
    await ch.execute(truncate_statement(table), settings={"alter_sync": 2})


async def _restore_group(
    ch: Any, cluster: str, group: Group, p: BackupPath, tables: list[str], coded: dict[str, int]
) -> int:
    """`RESTORE` one group's tables and wait for it on the replicas of `cluster`, once each
    table a running deployment reshapes took its definition in the backup
    (`_take_backup_definitions`). A coded vector table restores only with the codec
    settings the target allows, `coded`, which go with both `RESTORE` statements."""
    dest = destination(settings.backup_destination, p.path)
    run = uuid.uuid4().hex[:12]
    step = time.monotonic()
    error = await _take_backup_definitions(ch, cluster, group, run, tables, dest, coded)
    if not error:
        restore_id = f"loom-restore-{group}-{run}"
        statement = restore_statement(tables, dest, restore_id=restore_id)
        error = await _restore_error(ch, cluster, statement, restore_id, coded)
    if not error:
        log.info("restore %s: RESTORE took %.1f s", group, time.monotonic() - step)
        return 0
    print(f"loom backup restore: {group}: {_restore_failure(error, p.head)}", file=sys.stderr)
    return 1


def _restore_failure(error: str, head: int) -> str:
    """What a group's failed `RESTORE` prints: ClickHouse's `error` and, where it names
    something the target can change, what lets the next run restore."""
    again = f"DROP DATABASE {database()} SYNC, and run the restore again"
    if (m := _NOT_IN_BACKUP.search(error)) is not None:
        return (
            f"the backup holds no table {m[1]}: set LOOM_CH_DATABASE to the database the "
            f"backup was taken from, {again}"
        )
    if (m := _NO_VOLUME.search(error)) is not None:
        return (
            f"{error}: a table's TTL in the backup moves rows to volume {m[1]}, which the "
            f"storage policy of this server's tables lacks: give the policy that volume, as "
            f"on the source, {again}"
        )
    if "different definition" in error:
        m = _DIFFERENT_TABLE.search(error)
        return (
            f"{error}: the definition of {m[1] if m else 'a table'} in the backup differs "
            f"from the one this build's migrations create at head {head}. They shape it from "
            f"{DEFINITION_SETTINGS}: set each as the source had it, {again}. Otherwise restore "
            "with the Loom build that took the backup"
        )
    return error


async def _take_backup_definitions(
    ch: Any,
    cluster: str,
    group: Group,
    run: str,
    tables: list[str],
    dest: str,
    coded: dict[str, int],
) -> str:
    """Give each of `tables` that a running deployment reshapes apart from the migrations
    (`_reshaped`) what it carried in the backup, since `RESTORE` refuses a table whose
    definition differs from the backup's in anything: the error that stopped it, '' when
    none did. Their definitions alone are restored into copies. A table the source kept
    without the block-number columns, which the restore's migrate created with them, is
    exchanged for its copy, and the restored deployment rewrites its parts on a restamp as
    the source did (`retention_state.restamp_patches`). Every other table takes its
    copy's TTL. The copies are dropped."""
    from server.core.schema.block_columns import LACKING_SQL
    from server.storage import retention_overrides

    reshaped = _reshaped(tables)
    copies = structure_copies(reshaped.tables, run)
    if not copies:
        return ""
    restore_id = f"loom-restore-{group}-{run}-structure"
    try:
        statement = structure_statement(copies, dest, restore_id=restore_id)
        if error := await _restore_error(ch, cluster, statement, restore_id, coded):
            return error
        lacking: set[str] = set()
        if names := [copies[t].removeprefix("loom.") for t in reshaped.layouts]:
            params = {"db": database(), "tables": names}
            lacking = {f"loom.{r['name']}" for r in await ch.query_all(LACKING_SQL, params=params)}
        for table, copy in copies.items():
            if copy in lacking:
                await ch.execute(f"EXCHANGE TABLES {table} AND {copy}")
            elif ttl := await retention_overrides.current_ttl(ch, copy):
                alter = f"ALTER TABLE {table} MODIFY TTL {ttl}"
                await ch.execute(
                    retention_overrides.alter_statement(alter), settings={"alter_sync": 2}
                )
        return ""
    finally:
        for copy in copies.values():
            await ch.execute(f"DROP TABLE IF EXISTS {copy} SYNC")


class _Reshaped(NamedTuple):
    """The tables of a group whose definition a running deployment may change apart from
    the migrations (`tables`): those a migration sets the block-number columns on
    (`layouts`), which a table that held rows keeps its layout without
    (`server/core/schema/block_columns.py`), and those whose TTL the retention settings
    set."""

    tables: list[str]
    layouts: list[str]


@functools.cache
def _layout_tables() -> frozenset[str]:
    """The tables a migration sets the block-number columns on, read from the migration
    files once a process."""
    from server.core.schema.block_columns import declared_tables

    return frozenset(f"loom.{t}" for t in declared_tables())


def _reshaped(tables: list[str]) -> _Reshaped:
    from server.storage.retention_overrides import TARGETS

    layouts = _layout_tables()
    ttls = {t.table for t in TARGETS}
    return _Reshaped(
        tables=[t for t in tables if t in layouts or t in ttls],
        layouts=[t for t in tables if t in layouts],
    )


async def _restore_error(
    ch: Any, cluster: str, statement: str, restore_id: str, coded: dict[str, int]
) -> str:
    """Send a `RESTORE … ASYNC` and wait for it: the error it ended with, '' when it
    restored."""
    await ch.execute(statement, settings=coded)
    status, error, _ = await _poll(restore_id, RESTORE_ENDS, cluster, ch)
    return "" if status == "RESTORED" else error or status
