"""`loom backup run` and `loom backup restore` (`server/cli/backup.py`) over a fake client,
and the governance journal's key retirement after a run
(`server/core/governance_journal_keys.py`): which base a backup takes, when a run refuses,
waits, takes a backup once more or fails, what its completed row holds, and what a restore
refuses and runs in which order. The `backups` gauges' probe and the doctor line read the
same rows."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import hashlib
import json
import logging
import re
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from server.cli import backup, doctor
from server.core import backup_groups as bg
from server.core import (
    backup_points,
    governance_journal_keys,
    instances,
    patch_parts,
    pg,
    replicas,
)
from server.core import governance_journal_store as journal_store
from server.core.backup_groups import backup_path, parse_path
from server.core.backup_points import Attempt, PointRow
from server.core.ch import current_query_tag
from server.core.ch_names import database
from server.core.datetimes import iso_utc_ms
from server.core.governance_journal_keys import retirable, retire_data_keys
from server.core.governance_journal_store import DataKeyDestroyed, Pending
from server.core.past_time import CLOCK_MARGIN_S
from server.core.patch_parts import Mutation, Unfolded
from server.core.paths import MIGRATIONS_DIR
from server.core.retention_stamps import EPOCH
from server.core.schema import block_columns, preflight
from server.core.schema.journal import live_tables, migration_number, through_target
from server.knowledge.app import connected_restore
from server.observability import otel_probes
from server.settings import settings
from server.storage import retention_overrides, retention_state
from tests.fixtures.governance import (
    Clock,
    MemoryJournalStore,
    genesis_pending,
    journal_env,
    outbox_row,
)

NOW = datetime(2026, 6, 1, 12, 0)
NUMBERS = {n for f in MIGRATIONS_DIR.glob("*.sql") if (n := migration_number(f.name)) is not None}
HEAD = max(NUMBERS)
GONE = max(set(range(HEAD)) - NUMBERS)  # a head no migration file of this build holds
ENGINES = {
    "loom.backup_points": "MergeTree",
    "loom.memory": "ReplicatedMergeTree",
    "loom.memory_versions": "MergeTree",
    "loom.documents": "MergeTree",
}
PATCH = ("loom.memory", "patch-1f2e-202606_1_1_0")
_REAL_FLUSH = patch_parts.flush_part_log


class _CH:
    """Answers the system tables a run and a restore read, by a marker in the SQL, and
    records each statement sent. A BACKUP or RESTORE ends at its first poll with
    `ends[kind]`, a RESTORE of definitions alone with `ends["STRUCTURE"]`. As ClickHouse
    answers a client whose session database does not exist, every statement fails while
    `tables` is None."""

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.reads: list[str] = []
        self.concurrent: str | None = None  # allow_concurrent_backups; None: no such setting
        self.busy = 0  # backups and restores system.backups shows running
        self.ends = {
            "BACKUP": ("BACKUP_CREATED", ""),
            "RESTORE": ("RESTORED", ""),
            "STRUCTURE": ("RESTORED", ""),
        }
        self.ttls: dict[str, str] = {}  # the TTL of each table in the backup, by name
        self.lacking: set[str] = set()  # tables the backup holds without block-number columns
        self.layout_reads: list[list[str]] = []  # the copies each read of their layout names
        self.ops: dict[str, tuple[str, str]] = {}
        self.tables: int | None = 0  # tables of the target database; None: no database
        self.views: list[str] = []
        self.codec: list[dict[str, Any]] = []  # the codec settings system.settings lists
        self.settings: dict[str, Any] = {}  # statement -> the settings it went with
        self.params: dict[str, Any] = {}  # statement -> the parameters it went with
        self.replicated = False  # a Replicated database, whose cluster the reads ask
        self.destination = True  # the server defines backup_destination's disk
        self.replica_down = False  # a replica of the cluster does not answer

    def _in_session(self) -> None:
        if self.tables is None:
            raise RuntimeError(
                "Code: 81. DB::Exception: Database loom does not exist. (UNKNOWN_DATABASE)"
            )

    async def execute(self, sql: str, params: Any = None, settings: Any = None) -> None:
        self._in_session()
        self.sent.append(sql)
        self.settings[sql] = settings
        self.params[sql] = params
        if sql.startswith("SYSTEM FLUSH LOGS ON CLUSTER") and self.replica_down:
            # As ClickHouse answers: a replica that is down is not waited for in an
            # `_only_active` mode, and fails the statement after the timeout in `throw`.
            mode = (settings or {}).get("distributed_ddl_output_mode", "throw")
            if not mode.endswith("_only_active") and mode not in (
                "null_status_on_timeout",
                "never_throw",
            ):
                raise RuntimeError(
                    "Code: 159. DB::Exception: Distributed DDL task is not finished on 1 of 2 "
                    "hosts. (TIMEOUT_EXCEEDED)"
                )
        if m := re.search(r"SETTINGS id = '([^']+)'", sql):
            self.ops[m[1]] = self.ends["STRUCTURE" if "structure_only" in sql else sql.split()[0]]

    async def query_all(self, sql: str, params: Any = None, settings: Any = None) -> list[Any]:
        self._in_session()
        self.reads.append(sql)
        if sql == block_columns.LACKING_SQL:
            # A copy of a table's definition in the backup has the backup's layout.
            self.layout_reads.append(list(params["tables"]))
            return [
                {"name": name}
                for name in params["tables"]
                if re.sub(r"^_restore_[0-9a-f]{12}_", "", name) in self.lacking
            ]
        if "FROM system.view_refreshes" in sql:
            return [{"view": v} for v in self.views]
        if "FROM system.settings" in sql:
            return list(self.codec)
        return []

    async def query_one(self, sql: str, params: Any = None, settings: Any = None) -> Any:
        self._in_session()
        self.reads.append(sql)
        if "allow_concurrent_backups" in sql:
            return {"n": int(self.concurrent is not None), "v": self.concurrent or ""}
        if "'CREATING_BACKUP', 'RESTORING'" in sql:
            return {"n": self.busy}
        if re.search(r"system\.backups\)? WHERE id", sql):
            status, error = self.ops[params["id"]]
            return {"status": status, "error": error, "total_size": 4096}
        if "FROM system.named_collections" in sql or "FROM system.disks" in sql:
            return {"n": int(self.destination)}
        if sql.startswith("SELECT engine_full FROM system.tables"):
            # A copy of a table's definition in the backup carries the table's TTL there.
            copy = re.fullmatch(r"_restore_[0-9a-f]{12}_(\w+)", params["name"])
            ttl = f" TTL {self.ttls[copy[1]]}" if copy and copy[1] in self.ttls else ""
            return {"engine_full": f"MergeTree ORDER BY id{ttl} SETTINGS index_granularity = 8192"}
        if "FROM system.databases" in sql:
            engine = "Replicated" if self.replicated else "Atomic"
            return {"engine": engine, "replicated": int(self.replicated), "n": 1}
        if "status = 'Running'" in sql:
            return {"n": 0}
        return None


class _NoDatabase:
    """The client `preflight.connect` opens on `_CH`'s server, with no database selected:
    its reads of the system tables answer whether or not the database exists, each tagged
    as the restore's other statements are."""

    def __init__(self, ch: _CH) -> None:
        self.ch = ch
        self.closed = False

    def query(self, sql: str, parameters: Any = None, settings: Any = None) -> SimpleNamespace:
        assert settings == {"log_comment": "backup.restore"}, sql
        self.ch.reads.append(sql)
        if "FROM system.named_collections" in sql or "FROM system.disks" in sql:
            return SimpleNamespace(result_rows=[[int(self.ch.destination)]])
        assert "FROM system.tables" in sql, sql
        return SimpleNamespace(result_rows=[[self.ch.tables or 0]])

    def close(self) -> None:
        self.closed = True


class _World:
    """The backup record, the patch parts and the server clock a run reads."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.ch = _CH()
        self.rows: list[PointRow] = []
        self.running: list[Attempt] = []
        self.completed: list[Attempt] = []
        self.unfolded: list[list[Unfolded]] = []  # one list per read, then none
        self.patched: dict[str, list[str]] = {}
        self.probes: dict[str, list[int]] = {}  # differing parts per probe, then 0
        self.folds: list[tuple[str, str]] = []
        self.pending: list[Mutation] = []  # the unfinished mutations every read lists
        self.folding: list[list[Mutation]] = []  # and per read once a fold was sent, then none
        self.unlisted = 0  # reads of the finished folds that find none yet; then each sent one
        self.updating: list[list[str]] = []  # tables updating per read, then none
        self.written: list[list[tuple[str, str]]] = []  # patch parts per read, then none
        self.part_log_reads: list[tuple[datetime, datetime]] = []  # (since, until) per read
        self.clusters: list[str] = []  # the cluster each replica read asked
        self.clock = NOW
        self.no_database = _NoDatabase(self.ch)
        monkeypatch.setattr(settings, "backup_destination", "disk:backups")
        monkeypatch.setattr(backup, "POLL_S", 0.0)
        monkeypatch.setattr(backup, "WAIT_S", 0.0)
        monkeypatch.setattr(backup, "_server_now", self.server_now)
        monkeypatch.setattr(backup, "_existing_tables", self.existing_tables)
        monkeypatch.setattr(backup_points, "record", self.record)
        monkeypatch.setattr(backup_points, "open_running", self.open_running)
        monkeypatch.setattr(backup_points, "attempts", self.attempts)
        monkeypatch.setattr(backup_points, "migration_head", self.migration_head)
        monkeypatch.setattr(patch_parts, "unfolded", self.read_unfolded)
        monkeypatch.setattr(patch_parts, "patched_partitions", self.patched_partitions)
        monkeypatch.setattr(patch_parts, "probe", self.probe)
        monkeypatch.setattr(patch_parts, "fold", self.fold)
        monkeypatch.setattr(patch_parts, "pending_mutations", self.pending_mutations)
        monkeypatch.setattr(patch_parts, "folds_done", self.folds_done)
        monkeypatch.setattr(patch_parts, "updates_running", self.updates_running)
        monkeypatch.setattr(patch_parts, "flush_part_log", self.flush_part_log)
        monkeypatch.setattr(patch_parts, "patches_written_since", self.patches_written_since)

    async def server_now(self, ch: Any) -> datetime:
        now, self.clock = self.clock, self.clock + timedelta(seconds=1)
        return now

    async def existing_tables(self, ch: Any) -> dict[str, str]:
        return dict(ENGINES)

    async def record(self, row: PointRow, *, ch: Any = None) -> None:
        self.rows.append(row)
        self.ch.sent.append(f"record {row.status} {row.table_group}")

    async def open_running(self, *, ch: Any = None) -> list[Attempt]:
        return list(self.running)

    async def attempts(
        self, group: str, status: str, *, since: datetime = EPOCH, ch: Any = None
    ) -> list[Attempt]:
        return [
            a
            for a in self.completed
            if a.table_group == group and a.status == status and a.point >= since
        ]

    async def migration_head(self, ch: Any = None) -> int:
        return HEAD

    async def read_unfolded(self, *, cluster: str, ch: Any = None) -> list[Unfolded]:
        self.clusters.append(cluster)
        return self.unfolded.pop(0) if self.unfolded else []

    async def patched_partitions(self, tables: Any, *, ch: Any = None) -> dict[str, list[str]]:
        return {t: list(p) for t, p in self.patched.items() if t in tables}

    async def probe(self, table: str, partition_ids: list[str], *, ch: Any = None) -> int:
        left = self.probes.get(table, [])
        return left.pop(0) if left else 0

    async def fold(self, table: str, partition_id: str, *, wait: bool, ch: Any = None) -> None:
        assert not wait
        self.folds.append((table, partition_id))

    async def pending_mutations(
        self, tables: Any, *, cluster: str, ch: Any = None
    ) -> list[Mutation]:
        self.clusters.append(cluster)
        listed = self.pending + (self.folding.pop(0) if self.folds and self.folding else [])
        return [m for m in listed if m.table in tables]

    async def folds_done(
        self, tables: Any, since: datetime, *, cluster: str, ch: Any = None
    ) -> set[tuple[str, str]]:
        self.clusters.append(cluster)
        if self.unlisted:
            self.unlisted -= 1
            return set()
        return {(t, p) for t, p in self.folds if t in tables}

    async def updates_running(self, tables: Any, *, cluster: str, ch: Any = None) -> list[str]:
        self.clusters.append(cluster)
        return self.updating.pop(0) if self.updating else []

    async def flush_part_log(self, *, cluster: str, ch: Any = None) -> None:
        self.clusters.append(cluster)
        self.ch.sent.append("flush part_log")

    async def patches_written_since(
        self, tables: Any, since: datetime, *, until: datetime, cluster: str, ch: Any = None
    ) -> list[tuple[str, str]]:
        self.clusters.append(cluster)
        self.part_log_reads.append((since, until))
        return self.written.pop(0) if self.written else []

    def run(self, group: str = "memory", *, full: bool = False) -> backup.Outcome:
        return asyncio.run(backup.run_group(group, full=full, quiet=False, ch=self.ch))

    def backups(self) -> list[str]:
        return [s for s in self.ch.sent if s.startswith("BACKUP ")]


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    return _World(monkeypatch)


def _digest(path: str) -> str:
    return hashlib.sha256(f"disk:backups:{path}".encode()).hexdigest()


def _full(point: datetime, group: str = "memory") -> Attempt:
    path = backup_path(group, point, HEAD, None, retake=False)  # type: ignore[arg-type]
    return Attempt(group, point, "completed", EPOCH, _digest(path), {"path": path})  # type: ignore[arg-type]


def _errors(world: _World) -> list[str]:
    return [r.detail.get("error", "") for r in world.rows if r.status == "failed"]


# -- run --------------------------------------------------------------------------------------


def test_a_completed_backup_records_its_point_base_digest_and_detail(
    world: _World, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _full(NOW - timedelta(days=2))
    world.completed = [base]
    out = world.run()
    assert (out.status, out.code) == ("completed", 0)
    running, done = world.rows
    assert (running.status, done.status) == ("running", "completed")
    assert running.point == done.point == done.started_at == out.point
    assert done.finished_at > done.point
    assert out.path == backup_path("memory", out.point, HEAD, None, retake=False)
    assert done.base_point == base.point
    assert done.destination_digest == _digest(out.path)
    assert done.actor == f"cli:{getpass.getuser()}"
    assert done.detail["schema_head"] == HEAD
    assert done.detail["tables"] == ["loom.memory", "loom.memory_versions"]
    assert done.detail["path"] == out.path and done.detail["bytes"] == 4096
    assert done.detail["retaken"] is False and done.detail["in_flight_since"] is None
    (statement,) = world.backups()
    assert statement.startswith(
        f"BACKUP TABLE loom.memory, TABLE loom.memory_versions TO Disk('backups', '{out.path}/')"
    )
    assert f"base_backup = Disk('backups', '{base.detail['path']}/')" in statement
    # Only the replicated table is synced from its replicas, before the backup.
    syncs = [s for s in world.ch.sent if s.startswith("SYSTEM SYNC REPLICA")]
    assert syncs == ["SYSTEM SYNC REPLICA loom.memory LIGHTWEIGHT"]
    assert world.ch.sent.index(syncs[0]) < world.ch.sent.index(statement)
    printed = capsys.readouterr().out
    assert f"incremental on {iso_utc_ms(base.point)}" in printed
    assert f"restore: loom backup restore --from memory={out.path}" in printed


def test_the_base_is_the_newest_full_backup_within_seven_days_at_this_destination(
    world: _World,
) -> None:
    full = _full(NOW - timedelta(days=1))
    later = replace(_full(NOW - timedelta(hours=1)), base_point=full.point)

    def base() -> Attempt | None:
        return asyncio.run(backup._base("memory", NOW, world.ch))

    world.completed = [later, full]
    assert base() == full
    # A full backup taken to another destination is no base.
    world.completed = [later, replace(full, destination_digest="0" * 64)]
    assert base() is None
    # Nor is one older than seven days, which the read leaves out: the run takes a full one.
    world.completed = [_full(NOW - timedelta(days=8))]
    assert base() is None
    world.completed = [_full(NOW - timedelta(days=7))]
    assert base() == world.completed[0]


@pytest.mark.parametrize("group", ["governance", "content"])
def test_a_backup_names_this_builds_layout_and_takes_the_label_settings_with_both_groups(
    world: _World, monkeypatch: pytest.MonkeyPatch, group: str
) -> None:
    async def existing(ch: Any) -> dict[str, str]:
        return {**ENGINES, "loom.namespace_label_settings": "MergeTree"}

    monkeypatch.setattr(backup, "_existing_tables", existing)
    out = world.run(group)
    assert out.status == "completed" and parse_path(out.path).layout == bg.LAYOUT
    assert f"Z-m{HEAD}-g{bg.LAYOUT}" in out.path
    (statement,) = world.backups()
    assert "TABLE loom.namespace_label_settings" in statement
    assert "loom.namespace_label_settings" in world.rows[-1].detail["tables"]


def test_full_takes_a_backup_with_no_base(world: _World) -> None:
    world.completed = [_full(NOW - timedelta(days=1))]
    out = world.run(full=True)
    (statement,) = world.backups()
    assert "base_backup" not in statement
    assert out.status == "completed" and world.rows[-1].base_point == EPOCH


def test_a_running_backup_of_the_group_refuses_and_a_stale_one_is_recorded_failed(
    world: _World, capsys: pytest.CaptureFixture[str]
) -> None:
    world.running = [Attempt("memory", NOW - timedelta(hours=1), "running", EPOCH, "", {})]
    out = world.run()
    assert (out.status, out.code) == ("refused", 2)
    assert world.rows == [] and world.backups() == []
    assert "a backup of memory started at 2026-06-01T11:00:00.000Z is running" in (
        capsys.readouterr().err
    )

    stale = Attempt("memory", NOW - timedelta(hours=13), "running", EPOCH, "", {"tables": []})
    other = Attempt("governance", NOW - timedelta(hours=1), "running", EPOCH, "", {})
    world.running = [stale, other]
    out = world.run()
    assert out.status == "completed"
    first = world.rows[0]
    assert (first.status, first.table_group, first.point) == ("failed", "memory", stale.point)
    assert first.detail == {"tables": [], "error": "stale: no end recorded"}
    assert all(r.table_group == "memory" for r in world.rows)


def test_a_part_that_still_differs_after_three_folds_fails_the_run(
    world: _World, capsys: pytest.CaptureFixture[str]
) -> None:
    # The mutation log shows the fold done after the first round; the part is folded again
    # while it still differs.
    world.unfolded = [[Unfolded("loom.memory", "202606", 10, NOW), Unfolded("loom.x", "1", 1, NOW)]]
    world.patched = {"loom.memory": ["202606"]}
    world.probes = {"loom.memory": [2, 2, 2]}
    out = world.run()
    assert (out.status, out.code) == ("failed", 1)
    assert world.folds == [("loom.memory", "202606")] * 3
    running, failed = world.rows
    assert (running.status, failed.status, failed.point) == ("running", "failed", running.point)
    assert _errors(world) == ["loom.memory: 2 parts still differ after 3 folds"]
    assert world.backups() == []
    assert "memory: loom.memory: 2 parts still differ" in capsys.readouterr().err


def test_a_part_that_reads_the_same_after_a_second_fold_is_backed_up(world: _World) -> None:
    world.unfolded = [[Unfolded("loom.memory", "202606", 10, NOW)]]
    world.patched = {"loom.memory": ["202606"]}
    world.probes = {"loom.memory": [1]}
    assert world.run().status == "completed"
    assert world.folds == [("loom.memory", "202606")] * 2


def _mutation(
    mutation_id: str, created: datetime, *partitions: str, fold: str | None = None, fail: str = ""
) -> Mutation:
    return Mutation("loom.memory", mutation_id, created, fold, frozenset(partitions), fail)


def test_a_mutation_in_flight_names_its_start_in_the_path_and_does_not_block(
    world: _World, capsys: pytest.CaptureFixture[str]
) -> None:
    since = NOW - timedelta(minutes=5)
    # The patch is in a partition the mutation has done, so its fold runs at once. The
    # fold worker's fold of another partition is unfinished too.
    world.unfolded = [[Unfolded("loom.memory", "202606", 10, NOW)]]
    world.pending = [
        _mutation("0000000007", since, "202605"),
        _mutation("0000000008", NOW, "202604", fold="202604"),
    ]
    out = world.run()
    assert out.status == "completed"
    assert world.folds == [("loom.memory", "202606")]
    assert out.path.endswith("-i20260601T115500000Z")
    assert parse_path(out.path).replay_from == since
    detail = world.rows[-1].detail
    assert detail["in_flight_since"] == "2026-06-01T11:55:00.000Z"
    # A fold changes no value a read returns: it is no mutation in flight.
    assert detail["mutations_in_flight"] == [
        {
            "table": "loom.memory",
            "mutation_id": "0000000007",
            "create_time": detail["in_flight_since"],
        }
    ]
    assert "mutations in flight since 2026-06-01T11:55:00.000Z" in capsys.readouterr().out


def test_a_fold_that_would_wait_behind_a_mutation_fails_the_run_at_once_and_names_it(
    world: _World, capsys: pytest.CaptureFixture[str]
) -> None:
    world.unfolded = [[Unfolded("loom.memory", "202606", 10, NOW)]]
    world.pending = [_mutation("0000000007", NOW - timedelta(minutes=5), "202605", "202606")]
    out = world.run()
    assert (out.status, out.code) == ("failed", 1)
    assert world.folds == [] and world.backups() == []
    reason = (
        "loom.memory: the fold of partition 202606 waits behind mutation 0000000007, created "
        "2026-06-01T11:55:00.000Z: run the backup again once it ends"
    )
    assert _errors(world) == [reason]
    assert reason in capsys.readouterr().err


@pytest.mark.parametrize(
    ("listed", "reason"),
    [
        # A mutation created before the fold, after the run read the mutations.
        (
            [_mutation("0000000007", NOW, "202606"), _mutation("0000000009", NOW, fold="202606")],
            "loom.memory: the fold of partition 202606 waits behind mutation 0000000007",
        ),
        (
            [_mutation("0000000009", NOW, fold="202606", fail="Code: 241. MEMORY_LIMIT_EXCEEDED")],
            "loom.memory: the fold of partition 202606 fails: Code: 241. MEMORY_LIMIT_EXCEEDED",
        ),
        (
            [_mutation("0000000009", NOW, fold="202606")],
            "loom.memory: the fold of partition 202606 is not done after 0 s",
        ),
    ],
)
def test_a_fold_held_back_failing_or_not_done_in_time_fails_the_run(
    world: _World, monkeypatch: pytest.MonkeyPatch, listed: list[Mutation], reason: str
) -> None:
    world.unfolded = [[Unfolded("loom.memory", "202606", 10, NOW)]]
    world.folding = [listed]
    out = world.run()
    assert (out.status, out.code) == ("failed", 1)
    assert world.folds == [("loom.memory", "202606")] and world.backups() == []
    (error,) = _errors(world)
    assert error.startswith(reason)

    # A mutation created after the fold holds it back from nothing: the run waits for it.
    monkeypatch.setattr(backup, "WAIT_S", 60.0)
    world.rows.clear()
    world.folds.clear()
    world.unfolded = [[Unfolded("loom.memory", "202606", 10, NOW)]]
    later = _mutation("0000000010", NOW + timedelta(seconds=1), "202606")
    world.folding = [[_mutation("0000000009", NOW, fold="202606"), later], [later]]
    assert world.run().status == "completed"
    assert world.folding == []


def test_a_fold_the_mutation_log_lists_late_is_waited_for_and_sent_once(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A replicated table lists a new mutation late: the first polls after the fold find it
    # neither unfinished nor finished, as does a poll where it is listed unfinished after
    # the read of the unfinished folds. The run waits for it instead of reading it as done.
    monkeypatch.setattr(backup, "WAIT_S", 60.0)
    world.unfolded = [[Unfolded("loom.memory", "202606", 10, NOW)]]
    world.unlisted = 2
    world.folding = [[], [], [_mutation("0000000009", NOW, "202606", fold="202606")]]
    assert world.run().status == "completed"
    assert world.folding == []
    assert world.folds == [("loom.memory", "202606")]


def test_a_fold_never_listed_reads_as_done_once_the_listing_bound_passed(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(backup, "WAIT_S", 60.0)
    monkeypatch.setattr(backup, "FIRST_SEEN_S", 0)
    world.unfolded = [[Unfolded("loom.memory", "202606", 10, NOW)]]
    world.unlisted = 100
    assert world.run().status == "completed"
    assert world.unlisted == 100
    assert world.folds == [("loom.memory", "202606")]


def test_a_lightweight_update_running_past_the_wait_fails_the_run(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.updating = [["loom.memory"]]
    out = world.run()
    assert out.status == "failed" and world.backups() == []
    assert _errors(world) == ["a lightweight update is running on loom.memory"]

    # One that ends within the wait lets the backup go on.
    monkeypatch.setattr(backup, "WAIT_S", 60.0)
    world.rows.clear()
    world.updating = [["loom.memory"], ["loom.memory"]]
    assert world.run().status == "completed"
    assert world.updating == []


@pytest.mark.parametrize(
    ("concurrent", "status"), [("0", "failed"), ("1", "completed"), (None, "completed")]
)
def test_a_server_that_takes_one_backup_at_a_time_waits_for_the_other(
    world: _World, concurrent: str | None, status: str
) -> None:
    world.ch.concurrent = concurrent
    world.ch.busy = 1
    out = world.run()
    assert out.status == status
    if status == "failed":
        assert _errors(world) == [
            "another backup or restore is running, and this server takes one backup or "
            "restore at a time (allow_concurrent_backups off)"
        ]
        assert world.backups() == []


@pytest.mark.parametrize(("concurrent", "warned"), [("0", True), ("1", False), (None, False)])
def test_prepare_warns_where_the_server_takes_one_backup_at_a_time(
    world: _World,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    concurrent: str | None,
    warned: bool,
) -> None:
    async def present(ch: Any) -> str:
        return ""

    monkeypatch.setattr(backup, "_destination_missing", present)
    monkeypatch.setattr(backup, "run_connected", lambda go, **_: asyncio.run(go(world.ch)))
    world.ch.concurrent = concurrent
    assert backup._cmd_prepare(argparse.Namespace(groups=["memory"])) == 0
    out, err = capsys.readouterr()
    assert backup.SCHEDULE in out
    assert (backup.SERIAL_SCHEDULE in err) is warned
    assert ("governance and memory backups fail while a content backup runs" in err) is warned


def test_a_patch_part_written_during_the_backup_takes_it_once_more(world: _World) -> None:
    world.written = [[PATCH], []]
    out = world.run()
    assert (out.status, out.code) == ("completed", 0)
    assert out.path.endswith("-r1") and parse_path(out.path).retake
    seen = [(r.status, r.detail["retaken"]) for r in world.rows]
    assert seen == [("running", False), ("failed", False), ("running", True), ("completed", True)]
    assert world.rows[0].point < world.rows[2].point == out.point
    reason = f"patch part {PATCH[1]} on loom.memory written during the backup"
    assert _errors(world) == [f"{reason}; taking it again"]
    # The part log is read only after each backup ended, from each attempt's point to the
    # server time once its BACKUP ended.
    first, second = world.backups()
    sent = world.ch.sent
    assert sent.index(first) < sent.index("flush part_log") < sent.index(second)
    assert [since for since, _ in world.part_log_reads] == [world.rows[0].point, out.point]
    assert all(since < until for since, until in world.part_log_reads)

    # Another part fails the run.
    world.rows.clear()
    other = ("loom.memory", "patch-1f2e-202606_2_2_0")
    world.written = [[PATCH], [PATCH, other]]
    out = world.run()
    assert (out.status, out.code) == ("failed", 1)
    assert _errors(world)[-1] == f"patch part {other[1]} on loom.memory written during the backup"


def test_the_retake_leaves_out_the_part_that_sent_it_back(world: _World) -> None:
    """The part was written just before the retake's point, inside the clock margin its
    read of the part log starts at, so that read finds it again; the retake's fold took it
    in."""
    world.written = [[PATCH], [PATCH]]
    out = world.run()
    assert (out.status, out.code) == ("completed", 0)
    assert parse_path(out.path).retake
    assert [r.status for r in world.rows] == ["running", "failed", "running", "completed"]


def test_a_run_resolves_the_replicas_once_and_every_read_asks_them(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cluster cannot change within a run: it is read once per group, not at each poll,
    and every read of the run, the retake's included, asks every replica of it."""
    monkeypatch.setattr(settings, "storage", "clickhouse")
    world.ch.replicated = True
    world.ch.concurrent = "0"  # each poll for another backup reads every replica
    world.unfolded = [[Unfolded("loom.memory", "202606", 10, NOW)]]
    world.written = [[PATCH], []]
    assert world.run().status == "completed"
    resolved = [sql for sql in world.ch.reads if "engine = 'Replicated' AS replicated" in sql]
    assert len(resolved) == 1
    assert world.clusters and set(world.clusters) == {database()}
    backups = [sql for sql in world.ch.reads if "system.backups" in sql]
    assert backups and all("clusterAllReplicas({c:String}, system.backups)" in s for s in backups)


def test_a_replica_that_does_not_answer_the_flush_leaves_the_run_completed(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A replica down holds up neither the part log's flush nor its read: the flush waits
    for no replica that is down, and at most FLUSH_TIMEOUT_S for one that does not answer,
    so the backup taken from the connected replica is recorded completed."""
    monkeypatch.setattr(settings, "storage", "clickhouse")
    monkeypatch.setattr(patch_parts, "flush_part_log", _REAL_FLUSH)
    world.ch.replicated = True
    world.ch.replica_down = True
    out = world.run()
    assert (out.status, out.code) == ("completed", 0)
    assert [r.status for r in world.rows] == ["running", "completed"]
    flush = f"SYSTEM FLUSH LOGS ON CLUSTER '{database()}' part_log"
    assert flush in world.ch.sent
    assert world.ch.settings[flush] == {
        "distributed_ddl_output_mode": "null_status_on_timeout_only_active",
        "distributed_ddl_task_timeout": patch_parts.FLUSH_TIMEOUT_S,
    }


def test_a_failed_backup_and_an_unexpected_error_each_record_the_end(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.ch.ends["BACKUP"] = (
        "BACKUP_FAILED",
        "Code: 243. DB::Exception: Cannot reserve 1.00 MiB, not enough space. "
        "(NOT_ENOUGH_SPACE), Stack trace (when copying this message, always include it):",
    )
    out = world.run()
    assert (out.status, out.code) == ("failed", 1)
    assert _errors(world) == [
        "Code: 243. DB::Exception: Cannot reserve 1.00 MiB, not enough space. (NOT_ENOUGH_SPACE)"
    ]

    async def down(**_: Any) -> list[Unfolded]:
        raise ConnectionError("Code: 210. Connection refused")

    world.rows.clear()
    monkeypatch.setattr(patch_parts, "unfolded", down)
    out = world.run()
    assert (out.status, out.code) == ("failed", 1)
    assert [r.status for r in world.rows] == ["running", "failed"]
    assert _errors(world) == ["ConnectionError: Code: 210. Connection refused"]


def test_the_run_exits_nonzero_and_keeps_the_keys_unless_every_group_completed(
    world: _World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    retired: list[bool] = []

    async def retire(ch: Any, *, quiet: bool) -> None:
        assert current_query_tag() == "backup.run.retire_keys"
        retired.append(quiet)

    async def present(ch: Any) -> str:
        return ""

    monkeypatch.setattr(backup, "_retire_keys", retire)
    monkeypatch.setattr(backup, "_destination_missing", present)
    monkeypatch.setattr(backup, "run_connected", lambda go, **_: asyncio.run(go(world.ch)))
    args = argparse.Namespace(groups=["governance", "memory", "governance"], full=False, json=True)
    # The governance run reads no update; the memory run reads one past the wait.
    world.updating = [[], ["loom.memory"]]
    assert backup._cmd_run(args) == 1
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(o["group"], o["status"]) for o in lines] == [
        ("governance", "completed"),
        ("memory", "failed"),
    ]
    assert lines[0]["path"].startswith("governance/") and lines[1]["path"] == ""
    assert retired == []

    assert backup._cmd_run(args) == 0
    assert retired == [True]


def test_no_destination_refuses_before_connecting(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(settings, "backup_destination", "")
    monkeypatch.setattr(backup, "run_connected", _never)
    args = argparse.Namespace(groups=["memory"], full=False, json=False)
    assert backup._cmd_run(args) == 2
    assert "LOOM_BACKUP_DESTINATION is not set" in capsys.readouterr().err


# -- journal keys ---------------------------------------------------------------------------


def test_a_month_is_retired_once_it_ended_before_the_replay_start_less_the_margins() -> None:
    margin = timedelta(minutes=10)
    periods = ["2026-04", "2026-05", "2026-06"]
    # May ended at 2026-06-01 00:00: the start less the margin and the hour of slack.
    assert retirable(periods, datetime(2026, 6, 1, 1, 10), margin) == ["2026-04", "2026-05"]
    assert retirable(periods, datetime(2026, 6, 1, 1, 9, 59), margin) == ["2026-04"]
    assert retirable(["2025-12"], datetime(2026, 1, 1, 1, 10), margin) == ["2025-12"]


def test_the_keys_no_restorable_backup_needs_are_destroyed_and_none_without_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ring = journal_env(monkeypatch)
    clock = Clock(datetime(2026, 3, 5, tzinfo=UTC)).install(monkeypatch)
    store = MemoryJournalStore()
    asyncio.run(store.append([genesis_pending(ring)]))
    asyncio.run(store.append([Pending.from_row(outbox_row(datetime(2026, 3, 5, tzinfo=UTC)))]))
    clock.at = datetime(2026, 4, 2, tzinfo=UTC)
    asyncio.run(store.append([Pending.from_row(outbox_row(datetime(2026, 4, 2, tzinfo=UTC)))]))
    _, march, april = _stored(store)
    starts: list[datetime | None] = [None]
    asked: list[int] = []

    async def oldest(lock_days: int, *, ch: Any = None) -> datetime | None:
        asked.append(lock_days)
        return starts[0]

    monkeypatch.setattr(backup_points, "oldest_replay_start", oldest)

    def retire() -> list[str]:
        return asyncio.run(
            retire_data_keys(
                store,
                ch=None,  # type: ignore[arg-type]
                now=datetime(2026, 6, 10, tzinfo=UTC),
                margin=timedelta(minutes=10),
            )
        )

    # No completed backup younger than the lock: nothing is destroyed.
    assert retire() == []
    assert asyncio.run(store.data_key_periods()) == ["2026-03", "2026-04"]
    # A replay from mid-April opens no record appended in March.
    starts[0] = datetime(2026, 4, 15, 12)
    assert retire() == ["2026-03"]
    with pytest.raises(DataKeyDestroyed) as raised:
        asyncio.run(journal_store.open_body(store, march))
    assert raised.value.period == "2026-03"
    # The chain, signed over the sealed text, still verifies from its genesis, and the
    # month after still opens.
    assert asyncio.run(journal_store.verify_range(store)).ok
    assert asyncio.run(journal_store.open_body(store, april))["actor"] == "alice@example.com"
    assert retire() == []
    assert asked == [settings.governance_journal_object_lock_days] * 3


def _stored(store: MemoryJournalStore) -> list[journal_store.StoredRecord]:
    async def read() -> list[journal_store.StoredRecord]:
        return [r async for r in store.read()]

    return asyncio.run(read())


def test_a_failed_key_retirement_keeps_the_exit_code_and_logs_one_warning(
    world: _World, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def present(ch: Any) -> str:
        return ""

    async def unreachable(*args: Any, **kwargs: Any) -> list[str]:
        raise journal_store.JournalUnavailable("bucket unreachable (EndpointConnectionError)")

    monkeypatch.setattr(backup, "_destination_missing", present)
    monkeypatch.setattr(backup, "run_connected", lambda go, **_: asyncio.run(go(world.ch)))
    monkeypatch.setattr(journal_store, "open_store", lambda: MemoryJournalStore())
    monkeypatch.setattr(governance_journal_keys, "retire_data_keys", unreachable)
    args = argparse.Namespace(groups=["memory"], full=False, json=False)
    with caplog.at_level(logging.WARNING, logger=backup.__name__):
        assert backup._cmd_run(args) == 0
    (warning,) = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert warning.getMessage() == (
        "governance journal: data keys not retired: bucket unreachable (EndpointConnectionError)"
    )
    assert world.rows[-1].status == "completed"


# -- restore --------------------------------------------------------------------------------


def _path(
    group: str,
    minutes: int,
    *,
    since: int | None = None,
    head: int = HEAD,
    layout: int = bg.LAYOUT,
) -> str:
    point = NOW - timedelta(minutes=minutes)
    in_flight = NOW - timedelta(minutes=since) if since is not None else None
    return backup_path(group, point, head, in_flight, retake=False, layout=layout)  # type: ignore[arg-type]


def _never(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("not reached")


def _shown(sent: list[str]) -> list[str]:
    """Each statement up to its SETTINGS, with the run id of a restore's copies as `<id>`."""
    return [
        re.sub(r"_restore_[0-9a-f]{12}_", "_restore_<id>_", s.split(" SETTINGS")[0]) for s in sent
    ]


@pytest.fixture
def offline(world: _World, monkeypatch: pytest.MonkeyPatch) -> _World:
    """A restore whose ClickHouse steps run on the fake client; each migrate is recorded
    among the statements."""

    async def no_refusal(ch: Any) -> str:
        return ""

    async def no_beat(ch: Any, *, all_deployments: bool = False) -> list[Any]:
        return []

    def migrate(target: int | None) -> int:
        world.ch.sent.append(f"migrate {target}")
        if world.ch.tables is None:  # the migrate creates the database
            world.ch.tables = 0
        return 0

    monkeypatch.setattr(connected_restore, "offline_refusal", no_refusal)
    monkeypatch.setattr(instances, "read_live", no_beat)
    monkeypatch.setattr(backup, "_migrate", migrate)
    monkeypatch.setattr(backup, "run_restore_step", lambda step: asyncio.run(step(world.ch)))
    monkeypatch.setattr(preflight, "connect", lambda: world.no_database)
    return world


@pytest.mark.parametrize(
    ("pairs", "says"),
    [
        (
            [("memory", _path("memory", 5)), ("content", _path("content", 600, head=HEAD - 1))],
            f"carry migration heads {HEAD - 1} (content) and {HEAD} (memory)",
        ),
        ([("memory", _path("content", 5))], "the path holds a content backup"),
        ([("memory", _path("memory", 5)), ("memory", _path("memory", 35))], "names memory twice"),
        ([("memory", "memory/latest")], "memory/latest is not a path loom backup run wrote"),
        (
            [("memory", _path("memory", 5, head=HEAD + 1))],
            f"newer than this build's {HEAD}: restore with a Loom build",
        ),
        (
            [("memory", _path("memory", 5, head=GONE))],
            f"this build's migrations no longer hold {GONE}: restore with a Loom build that does",
        ),
        (
            [("memory", _path("memory", 5, layout=bg.LAYOUT + 1))],
            f"names backup layout {bg.LAYOUT + 1}, newer than this build's {bg.LAYOUT}: restore "
            "with a Loom build that writes it",
        ),
        ([], "loom backup restore: name the path of each group (--from <group>=<path>)"),
    ],
)
def test_a_restore_refuses_paths_it_cannot_restore_together(
    offline: _World, capsys: pytest.CaptureFixture[str], pairs: list[Any], says: str
) -> None:
    assert backup.restore_groups(pairs, apply=True) == 2
    assert says in capsys.readouterr().err
    assert offline.ch.sent == []


def test_a_restore_migrates_to_the_head_restores_each_group_then_migrates_on(
    offline: _World, capsys: pytest.CaptureFixture[str]
) -> None:
    ch = offline.ch
    ch.views = ["usage_rollup"]
    # The database does not exist yet: the checks before the migrate read with no database
    # selected, since every statement of a session on it fails.
    ch.tables = None
    # The codec settings this user may turn on go with each RESTORE; one held is not sent.
    ch.codec = [
        _codec_setting("enable_quantized_codec", value=0, readonly=0),
        _codec_setting("allow_suspicious_codecs", value=0, readonly=0),
    ]
    # The governance group brings back the row of the backup that was running.
    offline.running = [Attempt("memory", NOW - timedelta(minutes=5), "running", EPOCH, "", {})]
    # The retention settings had put a TTL on loom.memory, which no migration gives it.
    ch.ttls = {"memory": "coalesce(expires_at, created_at) + toIntervalDay(30)"}
    governance, memory = _path("governance", 10), _path("memory", 5, since=20)
    code = backup.restore_groups([("governance", governance), ("memory", memory)], apply=True)
    assert code == 0
    copies = {t: f"loom._restore_<id>_{t}" for t in ("memory", "memory_versions")}
    assert _shown(ch.sent) == [
        f"migrate {HEAD}",
        "SYSTEM PAUSE VIEW loom.usage_rollup",
        "TRUNCATE TABLE loom.backup_points",
        f"RESTORE TABLE loom.backup_points FROM Disk('backups', '{governance}/')",
        "record failed memory",
        "TRUNCATE TABLE loom.memory",
        "TRUNCATE TABLE loom.memory_versions",
        # The tables the retention settings manage take the TTL they carried in the backup,
        # read from a copy of their definition there, before ClickHouse compares the rest.
        f"RESTORE TABLE loom.memory AS {copies['memory']}, TABLE loom.memory_versions AS "
        f"{copies['memory_versions']} FROM Disk('backups', '{memory}/')",
        f"ALTER TABLE loom.memory MODIFY TTL {ch.ttls['memory']}",
        *(f"DROP TABLE IF EXISTS {copy} SYNC" for copy in copies.values()),
        f"RESTORE TABLE loom.memory, TABLE loom.memory_versions FROM Disk('backups', '{memory}/')",
        *(sql.split(" SETTINGS")[0] for sql in retention_state.RESTORE_RESETS),
        "SYSTEM START VIEW loom.usage_rollup",
        "migrate None",
    ]
    (alter,) = [s for s in ch.sent if " MODIFY TTL " in s]
    assert alter.endswith(" SETTINGS materialize_ttl_after_modify = 0")
    assert ch.settings[alter] == {"alter_sync": 2}
    restores = [s for s in ch.sent if s.startswith("RESTORE")]
    # No RESTORE takes a definition that differs from the backup's.
    assert not any("allow_different_table_def" in s for s in restores)
    assert [s.endswith(", structure_only = 1 ASYNC") for s in restores] == [False, True, False]
    coded = {"enable_quantized_codec": 1, "allow_suspicious_codecs": 1}
    assert [ch.settings[s] for s in restores] == [coded] * 3
    assert ch.reads[:2] == [
        "SELECT count() AS n FROM system.disks WHERE name = {name:String}",
        "SELECT count() FROM system.tables WHERE database = {db:String}",
    ]
    assert offline.no_database.closed
    (restored,) = offline.rows
    assert restored.point == NOW - timedelta(minutes=5)
    assert restored.detail == {"error": "restored copy"}
    out = capsys.readouterr().out
    # The replay starts at the oldest of the points and the mutations in flight.
    assert (
        "next: loom restore-cleanup, then issue again the deletes, refusals and erasures made "
        "after 2026-06-01T11:40:00.000Z"
    ) in out
    assert "memory: mutations were in flight from 2026-06-01T11:40:00.000Z" in out


LABELS = "loom.namespace_label_settings"


@pytest.mark.parametrize(
    ("governance_layout", "content_layout", "source"),
    [
        (0, 0, "content"),
        (bg.LAYOUT, bg.LAYOUT, "governance"),
        # Paths of one head written by builds on either side of the move.
        (bg.LAYOUT, 0, "governance"),
        (0, bg.LAYOUT, "content"),
    ],
)
def test_a_restore_takes_the_label_settings_from_the_path_whose_layout_holds_them(
    offline: _World,
    monkeypatch: pytest.MonkeyPatch,
    governance_layout: int,
    content_layout: int,
    source: str,
) -> None:
    """They joined the governance group at layout 1 and stayed in the content group: a
    governance path with no layout lacks them, and every content path holds them. Each set
    of one head restores them once, from the governance path where it holds them, and their
    retention ledger entries are cut at the point of that path's group."""

    async def existing(ch: Any) -> dict[str, str]:
        return {**ENGINES, LABELS: "ReplacingMergeTree"}

    monkeypatch.setattr(backup, "_existing_tables", existing)
    paths = {
        "governance": _path("governance", 10, layout=governance_layout),
        "content": _path("content", 5, layout=content_layout),
    }
    assert backup.restore_groups(list(paths.items()), apply=True) == 0
    sent = _shown(offline.ch.sent)
    restored = [
        group
        for s in sent
        if s.startswith("RESTORE ") and " AS " not in s
        for group, path in paths.items()
        if s.endswith(f"'{path}/')") and f"TABLE {LABELS}" in s
    ]
    assert restored == [source]
    assert sent.count(f"TRUNCATE TABLE {LABELS}") == 1
    (reset, *_) = [sql for sql in offline.ch.sent if sql in retention_state.RESTORE_RESETS]
    assert (LABELS in offline.ch.params[reset]["governance_tables"]) == (source == "governance")


def test_the_dry_run_names_the_label_settings_under_the_path_that_holds_them(
    world: _World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The dry run reads the tables of the backup's head from this build's migrations: a
    governance path with no layout restores the label settings from the content path."""
    monkeypatch.setattr(backup, "run_restore_step", _never)
    monkeypatch.setattr(backup, "_migrate", _never)
    governance, content = _path("governance", 10, layout=0), _path("content", 5, layout=0)
    pairs = [("governance", governance), ("content", content)]
    assert backup.restore_groups(pairs, apply=False) == 0
    restores = [
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("would send: RESTORE ") and "structure_only" not in line
    ]
    assert [(f"TABLE {LABELS}," in line, f"'{governance}/'" in line) for line in restores] == [
        (False, True),
        (True, False),
    ]


def _cut(minutes: int) -> datetime:
    return NOW - timedelta(minutes=minutes, seconds=CLOCK_MARGIN_S)


def test_a_restore_resets_the_retention_ledger_entries_after_their_group_point(
    offline: _World,
) -> None:
    """The ledgers come back with the content group. A content point newer than the memory
    one brings back entries that record restamps the restored memory rows lack: each entry
    of a table is reset when written after the point of the table's group, less the clock
    margin, before a worker runs."""
    paths = [
        ("governance", _path("governance", 10)),
        ("memory", _path("memory", 35)),
        ("content", _path("content", 5)),
    ]
    assert backup.restore_groups(paths, apply=True) == 0
    sent = offline.ch.sent
    resets = [sql for sql in sent if sql in retention_state.RESTORE_RESETS]
    assert resets == list(retention_state.RESTORE_RESETS)
    params = {
        "governance_tables": sorted(bg.GOVERNANCE_TABLES),
        "memory_tables": sorted(bg.MEMORY_TABLES),
        "cut_governance": _cut(10),
        "cut_memory": _cut(35),
        "cut_content": _cut(5),
    }
    assert [offline.ch.params[sql] for sql in resets] == [params] * 3
    last_restore = max(i for i, sql in enumerate(sent) if sql.startswith("RESTORE"))
    assert last_restore < sent.index(resets[0]) < sent.index("migrate None")


def test_a_group_the_restore_does_not_take_cuts_its_ledger_entries_at_the_oldest_point(
    offline: _World,
) -> None:
    """A group with no path keeps what the migrate wrote: its tables' entries are reset
    after the oldest point taken."""
    paths = [("governance", _path("governance", 10)), ("memory", _path("memory", 35))]
    assert backup.restore_groups(paths, apply=True) == 0
    (sql, *_) = [s for s in offline.ch.sent if s in retention_state.RESTORE_RESETS]
    cuts = {k: v for k, v in offline.ch.params[sql].items() if k.startswith("cut_")}
    assert cuts == {"cut_governance": _cut(10), "cut_memory": _cut(35), "cut_content": _cut(35)}


@pytest.mark.parametrize(
    ("refusal", "beat", "says"),
    [
        (
            "a worker reported a recent pass: stop every server and worker before "
            "connected-account restore cleanup",
            [],
            "loom backup restore: a worker reported a recent pass",
        ),
        ("", [{"instance_id": "i-1"}], "loom.instances holds a live heartbeat"),
    ],
)
def test_a_restore_refuses_a_live_process_after_the_first_migrate(
    offline: _World,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    refusal: str,
    beat: list[Any],
    says: str,
) -> None:
    async def refuse(ch: Any) -> str:
        return refusal

    async def live(ch: Any, *, all_deployments: bool = False) -> list[Any]:
        assert all_deployments
        return beat

    monkeypatch.setattr(connected_restore, "offline_refusal", refuse)
    monkeypatch.setattr(instances, "read_live", live)
    assert backup.restore_groups([("memory", _path("memory", 5))], apply=True) == 2
    assert says in capsys.readouterr().err
    assert offline.ch.sent == [f"migrate {HEAD}"]


def test_a_failed_first_migrate_restores_nothing(
    offline: _World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def migrate(target: int | None) -> int:
        offline.ch.sent.append(f"migrate {target}")
        return 1

    monkeypatch.setattr(backup, "_migrate", migrate)
    assert backup.restore_groups([("memory", _path("memory", 5))], apply=True) == 1
    assert f"loom migrate --target {HEAD} failed: nothing was restored" in capsys.readouterr().err
    assert offline.ch.sent == [f"migrate {HEAD}"]


def test_a_failed_final_migrate_names_the_head_and_both_ways_on(
    offline: _World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def migrate(target: int | None) -> int:
        offline.ch.sent.append(f"migrate {target}")
        return 0 if target is not None else 1

    monkeypatch.setattr(backup, "_migrate", migrate)
    assert backup.restore_groups([("memory", _path("memory", 5))], apply=True) == 1
    out, err = capsys.readouterr()
    # The next step is printed before the migrate that failed.
    assert out.startswith("next: loom restore-cleanup")
    assert (
        f"loom migrate failed after the restore. The database is complete at migration head "
        f"{HEAD}, with its views running. Run loom migrate again. If a migration's precheck "
        f"refused: with a Loom build whose newest migration is {HEAD} and that reads every "
        "restored path, run the step above, then serve"
    ) in err
    assert offline.ch.sent[-1] == "migrate None"


def _codec_setting(name: str, *, value: int, readonly: int) -> dict[str, Any]:
    return {
        "name": name,
        "value": str(value),
        "readonly": readonly,
        "min": None,
        "max": None,
        "disallowed_values": [],
    }


def test_a_restore_sends_no_codec_setting_the_server_holds_or_lacks(offline: _World) -> None:
    # A server before the codec lists neither; one that holds it on needs none sent.
    offline.ch.codec = [_codec_setting("enable_quantized_codec", value=1, readonly=1)]
    assert backup.restore_groups([("memory", _path("memory", 5))], apply=True) == 0
    restores = [s for s in offline.ch.sent if s.startswith("RESTORE")]
    assert [offline.ch.settings[s] for s in restores] == [{}, {}]


def test_a_restore_refuses_a_database_that_holds_a_table(
    offline: _World, capsys: pytest.CaptureFixture[str]
) -> None:
    offline.ch.tables = 3
    assert backup.restore_groups([("memory", _path("memory", 5))], apply=True) == 2
    assert f"{database()} already holds 3 tables: a restore goes into a fresh database" in (
        capsys.readouterr().err
    )
    assert offline.ch.sent == []


@pytest.mark.parametrize("tables", [0, None])
def test_a_restore_refuses_a_server_without_the_destination_before_migrating(
    offline: _World, capsys: pytest.CaptureFixture[str], tables: int | None
) -> None:
    offline.ch.destination = False
    offline.ch.tables = tables  # None: the database does not exist either
    assert backup.restore_groups([("memory", _path("memory", 5))], apply=True) == 2
    assert (
        "loom backup restore: backup disk backups is not configured: define it here as on the "
        "server the backups were taken on, then run the restore again"
    ) in capsys.readouterr().err
    assert offline.ch.sent == []
    assert offline.no_database.closed


def test_a_restore_reports_a_server_it_cannot_reach_and_sends_nothing(
    offline: _World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unreachable() -> Any:
        raise preflight.PreflightError("cannot reach ClickHouse at db.example.com:8443")

    monkeypatch.setattr(preflight, "connect", unreachable)
    assert backup.restore_groups([("memory", _path("memory", 5))], apply=True) == 1
    assert "loom backup restore: cannot reach ClickHouse at db.example.com:8443" in (
        capsys.readouterr().err
    )
    assert offline.ch.sent == []


def test_a_named_collection_the_user_may_not_show_names_the_grant(
    offline: _World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # system.named_collections lists a collection only to a user that may show it.
    monkeypatch.setattr(settings, "backup_destination", "s3:backups")
    offline.ch.destination = False
    assert backup.restore_groups([("memory", _path("memory", 5))], apply=True) == 2
    assert (
        "loom backup restore: named collection backups is not defined on this server, or this "
        "user lacks SHOW NAMED COLLECTIONS on it"
    ) in capsys.readouterr().err
    assert offline.ch.sent == []


@pytest.mark.parametrize("failing", ["STRUCTURE", "RESTORE"])
def test_a_backup_from_another_database_names_the_setting_to_change(
    offline: _World, capsys: pytest.CaptureFixture[str], failing: str
) -> None:
    """The RESTORE of the definitions alone meets the missing table first; a group with no
    table a running deployment reshapes meets it at the RESTORE of its rows."""
    offline.ch.ends[failing] = (
        "RESTORE_FAILED",
        "Code: 605. DB::Exception: Table acme.memory not found in backup. "
        "(BACKUP_ENTRY_NOT_FOUND), Stack trace (when copying this message, always include it):",
    )
    assert backup.restore_groups([("memory", _path("memory", 5))], apply=True) == 1
    err = capsys.readouterr().err
    assert "memory: the backup holds no table acme.memory: set LOOM_CH_DATABASE" in err
    sent = _shown(offline.ch.sent)
    assert "migrate None" not in sent
    # The copies are dropped whichever RESTORE failed, and a failed copy sends no other.
    assert sum(s.startswith("RESTORE") for s in sent) == (1 if failing == "STRUCTURE" else 2)
    assert [s for s in sent if s.startswith("DROP TABLE")] == [
        f"DROP TABLE IF EXISTS loom._restore_<id>_{t} SYNC" for t in ("memory", "memory_versions")
    ]


def test_a_table_that_differs_from_its_definition_in_the_backup_names_it_and_the_settings(
    offline: _World, capsys: pytest.CaptureFixture[str]
) -> None:
    """A model chosen in the dashboard re-declares the vector index at its own width, while
    the restore's migrate sizes it from LOOM_EMBEDDING_DIM; other settings shape other
    definitions. ClickHouse refuses the table, and the message names it and those
    settings."""
    offline.ch.ends["RESTORE"] = (
        "RESTORE_FAILED",
        "Code: 608. DB::Exception: The table has a different definition: CREATE TABLE "
        "loom.memory_vectors (...) comparing to its definition in the backup: CREATE TABLE "
        "loom.memory_vectors (...): While checking table loom.memory_vectors. "
        "(CANNOT_RESTORE_TABLE)",
    )
    assert backup.restore_groups([("memory", _path("memory", 5))], apply=True) == 1
    err = capsys.readouterr().err
    assert (
        f"(CANNOT_RESTORE_TABLE): the definition of loom.memory_vectors in the backup differs "
        f"from the one this build's migrations create at head {HEAD}. They shape it from "
        "LOOM_EMBEDDING_DIM (the width of the vector tables), LOOM_KNOWLEDGE_TEXT_INDEX_MERGES "
        "(the merge settings of loom.chunks), LOOM_CH_REPLICATED_MERGETREE (the table "
        "engine) and whether the ClickHouse user may turn on enable_quantized_codec and "
        "allow_suspicious_codecs (the codec of the vector tables): set each as the source "
        f"had it, DROP DATABASE {database()} SYNC, and run the restore again. Otherwise "
        "restore with the Loom build that took the backup"
    ) in err
    assert "migrate None" not in offline.ch.sent


def test_a_ttl_that_moves_rows_to_a_volume_the_server_lacks_names_the_volume(
    offline: _World, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tiered source's TTL moves rows to its warm volume, and ClickHouse refuses to create
    the copy of that definition where the storage policy lacks the volume."""
    offline.ch.ends["STRUCTURE"] = (
        "RESTORE_FAILED",
        "Code: 450. DB::Exception: No such volume `cold_s3` for given storage policy. "
        "(BAD_TTL_EXPRESSION)",
    )
    assert backup.restore_groups([("memory", _path("memory", 5))], apply=True) == 1
    assert (
        "(BAD_TTL_EXPRESSION): a table's TTL in the backup moves rows to volume cold_s3, which "
        "the storage policy of this server's tables lacks: give the policy that volume, as on "
        f"the source, DROP DATABASE {database()} SYNC, and run the restore again"
    ) in capsys.readouterr().err
    assert not [s for s in offline.ch.sent if s.startswith("RESTORE TABLE loom.memory,")]


def test_a_table_kept_without_the_block_number_columns_restores_under_its_backup_definition(
    offline: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A table that held rows when a ClickHouse that sets the block-number columns only at
    creation refused its migration kept its layout without them, while the restore's
    migrate created it empty with them. It is exchanged for the copy of its definition in
    the backup, which brings its TTL too, so the RESTORE finds no difference. A copy is
    read for its layout only where a migration sets the columns: loom.read_receipts takes
    its TTL however its copy reads."""
    ch = offline.ch

    async def existing(ch: Any) -> dict[str, str]:
        return {**ENGINES, "loom.read_receipts": "MergeTree"}

    monkeypatch.setattr(backup, "_existing_tables", existing)
    ch.lacking = {"memory", "read_receipts"}
    ch.ttls = {"memory": "created_at + toIntervalDay(30)", "read_receipts": "ts + toIntervalDay(7)"}
    memory = _path("memory", 5)
    assert backup.restore_groups([("memory", memory)], apply=True) == 0
    tables = ("memory", "memory_versions", "read_receipts")
    copies = {t: f"loom._restore_<id>_{t}" for t in tables}
    dest = f"Disk('backups', '{memory}/')"
    assert _shown(ch.sent) == [
        f"migrate {HEAD}",
        *(f"TRUNCATE TABLE loom.{t}" for t in tables),
        "RESTORE " + ", ".join(f"TABLE loom.{t} AS {copies[t]}" for t in tables) + f" FROM {dest}",
        f"EXCHANGE TABLES loom.memory AND {copies['memory']}",
        f"ALTER TABLE loom.read_receipts MODIFY TTL {ch.ttls['read_receipts']}",
        *(f"DROP TABLE IF EXISTS {copy} SYNC" for copy in copies.values()),
        "RESTORE " + ", ".join(f"TABLE loom.{t}" for t in tables) + f" FROM {dest}",
        *(sql.split(" SETTINGS")[0] for sql in retention_state.RESTORE_RESETS),
        "migrate None",
    ]
    (names,) = ch.layout_reads
    assert _shown(names) == ["_restore_<id>_memory", "_restore_<id>_memory_versions"]


def test_copies_of_tables_no_migration_sets_the_block_number_columns_on_are_not_read(
    offline: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a group whose copies are all of tables the retention settings give a
    TTL reads their layout: a statement over no table, which answers nothing."""
    ch = offline.ch

    async def existing(ch: Any) -> dict[str, str]:
        return {**ENGINES, "loom.audit_log": "MergeTree"}

    monkeypatch.setattr(backup, "_existing_tables", existing)
    ch.ttls = {"audit_log": "ts + toIntervalDay(7)"}
    assert backup.restore_groups([("governance", _path("governance", 10))], apply=True) == 0
    assert f"ALTER TABLE loom.audit_log MODIFY TTL {ch.ttls['audit_log']}" in _shown(ch.sent)
    assert ch.layout_reads == []


def test_the_dry_run_prints_the_statements_and_connects_to_nothing(
    world: _World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(backup, "run_restore_step", _never)
    monkeypatch.setattr(backup, "_migrate", _never)
    monkeypatch.setattr(pg, "enabled", lambda: True)
    governance, memory = _path("governance", 5, since=10), _path("memory", 5)
    assert backup.restore_groups([("governance", governance), ("memory", memory)], apply=False) == 0
    lines = capsys.readouterr().out.splitlines()
    # The tables are those this build's migrations create through the backup's head.
    at_head = {f"loom.{t}" for t in live_tables(through_target(MIGRATIONS_DIR.glob("*.sql"), HEAD))}
    governance_tables = sorted(at_head & bg.GOVERNANCE_TABLES)
    memory_tables = sorted(at_head & bg.MEMORY_TABLES)
    assert "loom.backup_points" in governance_tables and "loom.memory" in memory_tables
    coded = (
        "with enable_quantized_codec = 1 and allow_suspicious_codecs = 1 where this user may "
        "turn them on"
    )
    # The tables a running deployment reshapes: those the retention settings give a TTL,
    # and those a migration sets the block-number columns on.
    reshaped = {t.table for t in retention_overrides.TARGETS} | {
        f"loom.{t}" for t in block_columns.declared_tables()
    }
    restores = [
        [
            "would send: RESTORE "
            + ", ".join(f"TABLE {t} AS loom._restore_<id>_{t[5:]}" for t in tables if t in reshaped)
            + f" FROM Disk('backups', '{path}/') SETTINGS id = "
            f"'loom-restore-{group}-<id>-structure', structure_only = 1 ASYNC, {coded}",
            "would exchange each table a migration sets the block-number columns on for its "
            "copy where the copy lacks them (EXCHANGE TABLES <table> AND <copy>), give each "
            "other table the TTL its copy carries (ALTER TABLE <table> MODIFY TTL <ttl>), then "
            "send DROP TABLE IF EXISTS <copy> SYNC for each copy",
            f"would send: RESTORE {', '.join(f'TABLE {t}' for t in tables)} FROM "
            f"Disk('backups', '{path}/') SETTINGS id = 'loom-restore-{group}-<id>' ASYNC, {coded}",
        ]
        for group, path, tables in (
            ("governance", governance, governance_tables),
            ("memory", memory, memory_tables),
        )
    ]
    assert lines == [
        f"would run: loom migrate --target {HEAD}",
        "would send, for each refreshable view: SYSTEM PAUSE VIEW loom.<view> (SYSTEM STOP "
        "REPLICATED VIEW on a Replicated or Shared database), then wait until none refreshes",
        *(f"would send: TRUNCATE TABLE {t}" for t in governance_tables),
        *restores[0],
        "would record each restored running row of loom.backup_points as failed",
        *(f"would send: TRUNCATE TABLE {t}" for t in memory_tables),
        *restores[1],
        "would reset each retention ledger entry written after the cut of the group its "
        "table was restored from (governance 2026-06-01T11:54:00.000Z, memory "
        "2026-06-01T11:54:00.000Z, content 2026-06-01T11:54:00.000Z), so the workers apply "
        "it again",
        "would send, for each refreshable view: SYSTEM START VIEW loom.<view> (SYSTEM START "
        "REPLICATED VIEW on a Replicated or Shared database)",
        "next: loom reconcile --restored clickhouse --point governance=2026-06-01T11:50:00.000Z "
        "--point memory=2026-06-01T11:55:00.000Z",
        "  governance: mutations were in flight from 2026-06-01T11:50:00.000Z; its point is "
        "that time",
        "would run: loom migrate",
    ]


@pytest.mark.parametrize(
    ("authority", "store", "first"),
    [
        (True, "", "next: loom reconcile --restored clickhouse --point memory="),
        # The reconcile runs `loom restore-cleanup`'s cleanup on a ClickHouse-only server too.
        (False, "bucket", "next: loom reconcile --restored clickhouse --point memory="),
        (False, "", "next: loom restore-cleanup, then issue again"),
    ],
)
def test_the_next_step_is_the_reconcile_wherever_something_records_the_changes(
    monkeypatch: pytest.MonkeyPatch, authority: bool, store: str, first: str
) -> None:
    from server.core import governance_journal_store

    monkeypatch.setattr(pg, "enabled", lambda: authority)
    monkeypatch.setattr(governance_journal_store, "configured", lambda: store)
    (line, *_) = backup._next_steps({"memory": parse_path(_path("memory", 5))})
    assert line.startswith(first)


def test_a_restore_refuses_to_run_inside_an_event_loop(world: _World) -> None:
    async def inside() -> int:
        return backup.restore_groups([("memory", _path("memory", 5))], apply=False)

    with pytest.raises(RuntimeError, match="no event loop running"):
        asyncio.run(inside())


class _Replicated:
    """A Replicated database whose replicas list no backup by the id asked, and one
    running backup between them."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, dict[str, Any]]] = []

    async def query_one(self, sql: str, params: Any = None) -> Any:
        self.sent.append((" ".join(sql.split()), params or {}))
        if "FROM system.databases" in sql:
            return {"replicated": 1, "n": 1}
        if "allow_concurrent_backups" in sql:
            return {"n": 1, "v": "0"}
        if "'CREATING_BACKUP', 'RESTORING'" in sql:
            return {"n": 1}
        return None


def test_the_backup_reads_ask_every_replica_of_a_replicated_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each replica lists only the backups it runs, and a poll may reach another replica
    than the BACKUP did: a backup is missing only once no replica lists it."""
    monkeypatch.setattr(settings, "storage", "clickhouse")
    ch = _Replicated()
    cluster = asyncio.run(replicas.cluster(ch))
    status, error, _ = asyncio.run(backup._poll("loom-memory-x", backup.BACKUP_ENDS, cluster, ch))
    assert (status, error) == ("MISSING", "loom-memory-x is not in system.backups of any replica")
    assert asyncio.run(backup._other_backups(cluster, ch))
    reads = [(sql, params) for sql, params in ch.sent if "system.backups" in sql]
    assert [params for _, params in reads] == [{"id": "loom-memory-x", "c": "loom"}, {"c": "loom"}]
    for sql, _ in reads:
        assert "FROM clusterAllReplicas({c:String}, system.backups) WHERE " in sql
        assert sql.endswith("SETTINGS skip_unavailable_shards = 1")


# -- readers of the record ------------------------------------------------------------------


def _restorable_rows(now: datetime, content_age: timedelta) -> list[dict[str, Any]]:
    ages = {"governance": timedelta(minutes=10), "memory": timedelta(minutes=10)}
    ages["content"] = content_age
    return [
        {"table_group": g, "head": HEAD, "completed": 1, "newest": now - a, "oldest": now - a}
        for g, a in ages.items()
    ]


def _probe(monkeypatch: pytest.MonkeyPatch, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """`_probe_backups` over `rows` as the probe client answers `RESTORABLE_SQL`: the series
    by name, each as {table_group: value}."""
    columns = ["table_group", "head", "newest", "completed", "oldest"]
    result = SimpleNamespace(
        column_names=columns, result_rows=[[r[c] for c in columns] for r in rows]
    )
    sql: list[str] = []
    client = SimpleNamespace(query=lambda q: sql.append(q) or result)
    monkeypatch.setattr(otel_probes, "_probe_client", lambda: client)
    series = otel_probes._probe_backups()
    assert sql == [backup_points.RESTORABLE_SQL]
    return {name: {labels["table_group"]: v for v, labels in s} for name, s in series.items()}


def _head(group: str, head: int, oldest: datetime, newest: datetime | None) -> dict[str, Any]:
    """One row of `RESTORABLE_SQL`: a group with no completed point at the head reads the
    epoch as its newest."""
    return {
        "table_group": group,
        "head": head,
        "newest": newest or datetime(1970, 1, 1),
        "completed": int(newest is not None),
        "oldest": oldest,
    }


def test_the_gauges_probe_reads_each_groups_age_and_recovery_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC).replace(tzinfo=None)
    series = _probe(monkeypatch, _restorable_rows(now, timedelta(hours=3)))
    ages = series["backup_point_age_seconds"]
    assert set(ages) == {"governance", "memory", "content"}
    assert 600 <= ages["memory"] < 660 and 10_800 <= ages["content"] < 10_860
    points = series["backup_recovery_point_seconds"]
    assert points == {"governance": 3600, "memory": 3600, "content": 86_400}


def test_after_a_migration_every_age_runs_from_the_head_content_has_a_backup_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC).replace(tzinfo=None)
    before = now - timedelta(hours=2)  # every group's last backup before the migration
    h1, h2 = HEAD - 1, HEAD
    # Governance and memory are backed up every 30 minutes at the new head; the content
    # backup at it has been running for 90 minutes.
    rows = [
        *(_head(g, h1, before - timedelta(days=1), before) for g in ("governance", "memory")),
        _head("content", h1, before - timedelta(days=1), before),
        *(
            _head(g, h2, now - timedelta(minutes=100), now - timedelta(minutes=10))
            for g in ("governance", "memory")
        ),
        _head("content", h2, now - timedelta(minutes=90), None),
    ]
    ages = _probe(monkeypatch, rows)["backup_point_age_seconds"]
    assert all(7200 <= ages[g] < 7260 for g in ("governance", "memory", "content"))
    # Content completes at the new head: every group ages from its point there.
    rows[-1] = _head("content", h2, now - timedelta(minutes=90), now - timedelta(minutes=5))
    ages = _probe(monkeypatch, rows)["backup_point_age_seconds"]
    assert 600 <= ages["governance"] < 660 and 300 <= ages["content"] < 360


def test_a_group_with_only_failed_backups_ages_from_its_oldest_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC).replace(tzinfo=None)
    rows = _restorable_rows(now, timedelta(hours=3))
    rows[1] = _head("memory", HEAD, now - timedelta(hours=5), None)
    ages = _probe(monkeypatch, rows)["backup_point_age_seconds"]
    assert 18_000 <= ages["memory"] < 18_060 and 600 <= ages["governance"] < 660


def test_the_backup_ages_hold_whatever_time_zone_the_server_renders_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The read renders its times in UTC for clients without a UTC session, and a time a
    # client answers in the server's zone is converted, not stripped of it.
    assert "toTimeZone(maxIf(point, s = 'completed'), 'UTC') AS newest" in (
        backup_points.RESTORABLE_SQL
    )
    assert "toTimeZone(min(point), 'UTC') AS oldest" in backup_points.RESTORABLE_SQL
    tokyo = ZoneInfo("Asia/Tokyo")
    now = datetime.now(UTC)
    rows = [
        {**r, "newest": r["newest"].astimezone(tokyo), "oldest": r["oldest"].astimezone(tokyo)}
        for r in _restorable_rows(now, timedelta(hours=3))
    ]
    ages = _probe(monkeypatch, rows)["backup_point_age_seconds"]
    assert 600 <= ages["memory"] < 660 and 10_800 <= ages["content"] < 10_860
    assert backup_points._time("2026-06-01 12:00:00.000+09:00") == datetime(2026, 6, 1, 3)


def test_the_doctor_line_grades_the_restorable_set(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime.now(UTC).replace(tzinfo=None)
    answers: list[Any] = []

    def query(settings: Any, sql: str, params: Any) -> list[dict[str, Any]]:
        assert sql.endswith(" FORMAT JSONEachRow")
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def as_json(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # JSONEachRow quotes 64-bit integers and writes times as text.
        return [
            {
                **r,
                "head": str(r["head"]),
                "completed": str(r["completed"]),
                "newest": f"{r['newest']:%Y-%m-%d %H:%M:%S.%f}"[:-3],
                "oldest": f"{r['oldest']:%Y-%m-%d %H:%M:%S.%f}"[:-3],
            }
            for r in rows
        ]

    monkeypatch.setattr(doctor, "_doctor_ch_query", query)
    answers[:] = [
        as_json(_restorable_rows(now, timedelta(hours=3))),
        as_json(_restorable_rows(now, timedelta(hours=30))),
        [],
        RuntimeError("HTTP 404: Table loom.backup_points does not exist"),
    ]
    name, grade, text = doctor._doctor_backups_check(settings)
    assert (name, grade) == ("backups", doctor.PASS)
    assert text.startswith(f"restorable at migration head {HEAD}: governance 10m ago")
    _, grade, text = doctor._doctor_backups_check(settings)
    assert grade == doctor.FAIL and "past the recovery point: content" in text
    assert "loom backup run --group <group>" in text
    _, grade, text = doctor._doctor_backups_check(settings)
    assert grade == doctor.WARN and text.startswith("none recorded (recovery target not met)")
    _, grade, text = doctor._doctor_backups_check(settings)
    assert grade == doctor.WARN and text.startswith("could not read loom.backup_points")


def test_loom_lite_reads_its_data_directory_as_its_backup(monkeypatch: pytest.MonkeyPatch) -> None:
    from server.insights.app import ops

    monkeypatch.setattr(settings, "storage", "chdb")
    monkeypatch.setattr(doctor, "_doctor_ch_query", _never)
    monkeypatch.setattr(backup_points, "restorable", _never)
    assert doctor._doctor_backups_check(settings) == ("backups", doctor.PASS, bg.LITE)
    check = asyncio.run(ops._backups_check(None))
    assert (check.name, check.status, check.detail) == ("backups", "ok", bg.LITE)
    assert "#loom-lite" in bg.LITE
