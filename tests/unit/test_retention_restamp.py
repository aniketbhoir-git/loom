"""The retention restamp and backfill (`server/erasure/workers/retention_restamp.py`,
`server/erasure/workers/retention_backfill.py`): which changes a run takes and in what
order, the statements it sends and their size, when a daily or a hold run starts, which
path a pass takes and what its gauges report, and the backfill's statement on a real
table."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from clickhouse_connect.driver.binding import format_bind_value

from server.core import backup_groups, backup_points, datetimes, patch_parts, replicas
from server.core.errors import BackendTimeoutError
from server.core.patch_parts import Mutation
from server.core.retention_stamps import EPOCH, STATEMENT_BYTES
from server.core.schema import block_columns
from server.erasure.domain import retention_restamp as plan
from server.erasure.domain.retention_restamp import Entry
from server.erasure.store import retention_backfill as backfill_store
from server.erasure.store import retention_recalc as ledger
from server.erasure.store import retention_restamp as store
from server.erasure.workers import retention_restamp as worker
from server.settings import settings
from server.storage import retention_overrides, retention_state
from server.storage.retention_state import RETENTION, TableState
from tests.unit.ch_fake import RecordingCH
from tests.unit.clickhouse_local import CLICKHOUSE, KeptCH, ddl

NOW = datetime(2026, 6, 1, 12, 0, 0)


def _entry(org: str, namespace: str, minutes_ago: int, days: int = 30, **kw: Any) -> Entry:
    return Entry(org, namespace, NOW - timedelta(minutes=minutes_ago), days, **kw)


def test_a_change_waits_out_the_eligibility_delay() -> None:
    delay = retention_state.eligibility_delay_s()
    assert delay == 300 + int(settings.ch_timeout_write_s) + 5
    young = _entry("o", "a", 0)
    old = _entry("o", "b", delay // 60 + 1)
    assert plan.eligible([young, old], NOW, delay) == [old]


def test_a_run_takes_orgs_in_turn_and_one_orgs_changes_in_order() -> None:
    big = [_entry("x", f"n{i:05d}", 1_000 - i) for i in range(500)]
    y = _entry("y", "a", 10)
    z = _entry("z", "", 5)  # an org default counts as one entry
    taken = plan.take([*big, y, z], per_org=100)
    # The first round holds one of each org, oldest org first.
    assert [(e.org, e.namespace) for e in taken[:3]] == [("x", "n00000"), ("y", "a"), ("z", "")]
    assert sum(e.org == "x" for e in taken) == 100
    xs = [e for e in taken if e.org == "x"]
    assert xs == sorted(xs, key=lambda e: e.changed_at)


def test_an_org_default_never_goes_before_an_earlier_change_in_its_org() -> None:
    own = _entry("o", "p", 20)
    default = _entry("o", "", 10, days=1)
    assert [e.namespace for e in plan.take([default, own], per_org=1)] == ["p"]


def _rendered(statement: plan.Statement, *, warm: bool) -> int:
    set_clause, where, params = store.restamp_sql(statement, retention=True, warm=warm)
    sql = f"UPDATE loom.conversations SET {set_clause} WHERE {where}"
    return len(sql.encode()) + sum(len(format_bind_value(v).encode()) for v in params.values())


@pytest.mark.parametrize("warm", [False, True])
def test_every_restamp_statement_renders_under_the_bound(warm: bool) -> None:
    widest = [_entry("o" * 2048, f"{i:0128d}", 1, days=36_500, warm=36_500) for i in range(1_000)]
    statements = store.statements(widest, warm=warm)
    assert sum(len(s.entries) for s in statements) == 1_000
    assert len(statements) > 1
    assert all(_rendered(s, warm=warm) < STATEMENT_BYTES for s in statements)
    typical = [_entry(f"org-{i % 50}", f"ns-{i}", 1) for i in range(50_000)]
    assert (
        len(store.statements(typical, warm=False)) <= settings.retention_restamp_statements_per_run
    )


def test_a_restamp_sets_only_the_stamps_the_clause_reads() -> None:
    pairs = plan.Statement((_entry("o", "a", 1, days=7, warm=3),))
    set_clause, where, params = store.restamp_sql(pairs, retention=True, warm=False)
    assert "warm_days" not in set_clause and "org_retention_days" not in set_clause
    assert params["keys"] == ["o\0a"] and params["days"] == [7]
    new = set_clause.removeprefix("retention_days = ")
    # Only a row whose stamp differs matches: a part with none is not touched.
    assert where == (
        f"(org, namespace) IN {{pairs:Array(Tuple(String, String))}} AND (retention_days != {new})"
    )
    set_clause, where, _ = store.restamp_sql(pairs, retention=True, warm=True)
    assert where.endswith(
        "AND (retention_days != transform(concat(org, '\\0', namespace),"
        " {keys:Array(String)}, {days:Array(UInt16)}, retention_days) OR warm_days !="
        " transform(concat(org, '\\0', namespace), {keys:Array(String)},"
        " {warm:Array(UInt16)}, warm_days))"
    )
    orgs = plan.Statement((_entry("o", "", 1, days=1),))
    set_clause, where, params = store.restamp_sql(orgs, retention=True, warm=True)
    new = set_clause.removeprefix("org_retention_days = ")
    assert new.startswith("transform(org,")
    assert where == f"org IN {{orgs:Array(String)}} AND org_retention_days != {new}"
    assert params == {"orgs": ["o"], "days": [1]}
    assert store.restamp_sql(orgs, retention=False, warm=True) == ("", "", {})


def _state(**kw: Any) -> TableState:
    return TableState("loom.conversations", **kw)


def test_a_daily_run_starts_once_per_interval_and_takes_an_orgs_share(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "retention_restamp_interval_s", 7_200)
    monkeypatch.setattr(settings, "retention_restamp_pairs_per_org", 2)
    ready = [_entry("o", f"n{i}", 60 - i) for i in range(3)] + [_entry("p", "a", 30)]
    chosen, state = worker._choose(ready, _state(), NOW, rewrite=False)
    assert [(e.org, e.namespace) for e in chosen] == [("o", "n0"), ("p", "a"), ("o", "n1")]
    assert state.daily_at == NOW
    later = NOW + timedelta(hours=1)
    assert worker._choose([_entry("o", "b", 60)], state, later, rewrite=False)[0] == []
    later = NOW + timedelta(hours=2)
    assert worker._choose([_entry("o", "b", 60)], state, later, rewrite=False)[0]


def test_the_org_retention_ops_are_org_admin_ops() -> None:
    from server.operations.base import Role
    from server.operations.registry import OPERATIONS_BY_NAME

    for name in ("org.retention", "org.set_retention"):
        op = OPERATIONS_BY_NAME[name]
        assert op.required_role == Role.ORG_ADMIN and op.skip_namespace_authz, name
    assert OPERATIONS_BY_NAME["org.set_retention"].audit


def test_an_issued_entry_goes_on_inside_the_interval() -> None:
    issued = _entry("o", "a", 60, issued_changed_at=NOW - timedelta(hours=1))
    chosen, _ = worker._choose([issued], _state(daily_at=NOW), NOW, rewrite=False)
    assert chosen == [issued]


def test_a_hold_run_starts_at_its_interval_or_early_when_the_list_fills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lengthened = NOW - timedelta(hours=1)
    held = [_entry("o", f"n{i}", 60, lengthened_at=lengthened) for i in range(3)]
    state = _state(daily_at=NOW, hold_at=NOW - timedelta(minutes=30))
    assert worker._choose(held, state, NOW, rewrite=False)[0] == []
    monkeypatch.setattr(settings, "retention_hold_pairs_per_org", 3)
    # An org at its share starts one early, but never within an hour of the last.
    assert worker._choose(held, state, NOW, rewrite=False)[0] == []
    state = replace(state, hold_at=NOW - timedelta(hours=2))
    chosen, after = worker._choose(held, state, NOW, rewrite=False)
    assert chosen == held and after.hold_at == NOW


def test_a_rewrite_path_table_does_its_hold_work_in_its_one_run() -> None:
    held = [_entry("o", "a", 60, lengthened_at=NOW - timedelta(hours=1))]
    state = _state(daily_at=NOW - timedelta(days=1), hold_at=NOW - timedelta(days=1))
    assert worker._choose(held, state, NOW, rewrite=True)[0] == []
    state = replace(state, daily_at=NOW - timedelta(days=8))
    chosen, after = worker._choose(held, state, NOW, rewrite=True)
    assert chosen == held and after.daily_at == after.hold_at == NOW


def test_a_finished_mutation_restamp_also_covers_the_lowering_it_applied() -> None:
    lowered = NOW - timedelta(hours=2)
    e = _entry("o", "a", 120, lowered_at=lowered, issued_changed_at=NOW - timedelta(hours=2))
    (done,) = worker._done([e], rewrote=True)
    assert done.done_changed_at == e.issued_changed_at and done.recalc_lowered_at == lowered
    assert worker._done([e])[0].recalc_lowered_at == EPOCH
    assert not done.issued and done.issued_tag == ""


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("retention_hold_restamp_interval_s", 3_599),
        ("retention_restamp_rewrite_interval_s", 86_399),
        ("retention_hold_pairs_per_org", 2_001),
        ("namespace_retention_cache_ttl_s", 301),
        ("retention_restamp_statements_per_run", 501),
    ],
)
def test_a_restamp_setting_out_of_its_bounds_is_refused(name: str, value: int) -> None:
    from pydantic import ValidationError

    from server.settings.catalog import StorageSettings

    with pytest.raises(ValidationError):
        StorageSettings(**{name: value})


def test_the_eligibility_delay_counts_the_catalog_cap_not_the_current_ttl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from server.settings.catalog import retention_cache_cap_s

    monkeypatch.setattr(settings, "namespace_retention_cache_ttl_s", 10)
    assert retention_cache_cap_s() == 300
    assert retention_state.eligibility_delay_s() == 300 + int(settings.ch_timeout_write_s) + 5


def _turn(org: str, namespace: str, days: int, org_days: int) -> dict[str, Any]:
    return {
        "org": org,
        "namespace": namespace,
        "agent": "a",
        "thread_id": "t",
        "msg_id": f"{org}/{namespace}",
        "role": "user",
        "content": "turn",
        "retention_days": days,
        "org_retention_days": org_days,
    }


@pytest.mark.skipif(CLICKHOUSE is None, reason="needs the clickhouse binary")
@pytest.mark.asyncio
async def test_a_backfill_range_sets_every_rows_stamps_to_the_directorys(tmp_path: Path) -> None:
    ch = KeptCH(tmp_path, ddl("conversations"))
    await ch.insert(
        "loom.conversations",
        [
            _turn("o", "a", 0, 0),  # written before stamping: its own 7 is missing
            _turn("o", "b", 30, 0),  # copied with another namespace's stamp
            _turn("o", "c", 0, 0),  # nothing to set
            _turn("p", "d", 0, 9),  # its org's default was cleared
            _turn("q", "e", 0, 0),  # past the range
        ],
    )
    item = backfill_store.Item
    r = backfill_store.Range(
        lo=("", ""),
        hi=("q", ""),
        pairs=(item("o", "a", 7, EPOCH),),
        orgs=(item("o", "", 3, EPOCH),),
    )
    set_clause, where, params = backfill_store.range_sql(RETENTION, r)
    sql = f"ALTER TABLE loom.conversations UPDATE {set_clause} WHERE {where}"
    # The keys hold a NUL byte, which no command-line parameter carries: inline them.
    sql = re.sub(
        r"\{(\w+):[^}]+\}",
        lambda m: format_bind_value(params[m[1]], top_level=False).replace("\x00", "\\0"),
        sql,
    )
    await ch.execute(sql + " SETTINGS mutations_sync = 2")
    rows = await ch.query_all(
        "SELECT namespace, retention_days AS d, org_retention_days AS od"
        " FROM loom.conversations ORDER BY namespace"
    )
    assert [(r["namespace"], r["d"], r["od"]) for r in rows] == [
        ("a", 7, 3),
        ("b", 0, 3),
        ("c", 0, 3),
        ("d", 0, 0),
        ("e", 0, 0),
    ]


def _written_at(monkeypatch: pytest.MonkeyPatch, when: datetime) -> None:
    """The time each ledger writer stamps as the row's version."""
    for module in (ledger, backfill_store, datetimes):
        monkeypatch.setattr(module, "naive_utc_now", lambda: when)


def _ledger_state(table: str, done: datetime) -> TableState:
    """A table whose default was lowered and recalculated, and whose runs started."""
    return TableState(
        table, 30, default_lowered_at=done, recalc_lowered_at=done, daily_at=done, hold_at=done
    )


@pytest.mark.skipif(CLICKHOUSE is None, reason="needs the clickhouse binary")
@pytest.mark.asyncio
async def test_a_restore_resets_each_ledger_entry_written_after_its_group_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An entry written after the point of its table's group may record a write that the
    restored rows lack: it reads as never run, and its table keeps the default its TTL
    carries, so a lowered one is due again. An entry written before stays. The governance
    point here is half an hour older than the memory one, so of two entries written between
    them the audit log's is reset and the memory one's stays. The content point is an hour
    newer than the memory one, so a content table's entry written between them is no newer
    than its rows: its table, recalculated a day before, whose run times moved after the
    memory point, is not due again."""
    ledgers = ("retention_restamps", "retention_backfills", "retention_tables")
    ch = KeptCH(tmp_path, *(ddl(t) for t in ledgers))
    done = NOW - timedelta(days=1)
    written = {
        "loom.audit_log": -1,
        "loom.memory": -1,
        "loom.read_receipts": 1,
        "loom.chunks": 1,
        "loom.documents": 61,
    }
    for table, minutes in written.items():
        _written_at(monkeypatch, NOW + timedelta(minutes=minutes))
        entry = _entry("o", "a", 1_440, done_changed_at=done, recalc_lowered_at=done)
        await ledger.record(table, [entry], ch=ch)
        marker = backfill_store.Marker(table, RETENTION, done, done, next_org="o")
        await backfill_store.write_marker(marker, ch=ch)
        await retention_state.write_table_state(ch, _ledger_state(table, done))
    cuts = {
        "governance": NOW - timedelta(minutes=30),
        "memory": NOW,
        "content": NOW + timedelta(hours=1),
    }
    restore = backup_groups.Restore(dict.fromkeys(backup_groups.GROUPS, backup_groups.LAYOUT))
    await retention_state.reset_after_restore(ch, cuts, restore)
    reset = {"loom.audit_log", "loom.read_receipts", "loom.documents"}

    rows = await ch.query_all(
        "SELECT table_name, done_changed_at, recalc_lowered_at FROM loom.retention_restamps FINAL"
    )
    assert {r["table_name"]: (r["done_changed_at"], r["recalc_lowered_at"]) for r in rows} == {
        t: (EPOCH, EPOCH) if t in reset else (done, done) for t in written
    }
    markers = await backfill_store.markers(ch=ch)
    assert {t for t in written if not markers[(t, RETENTION)].finished} == reset
    assert all(markers[(t, RETENTION)] == backfill_store.Marker(t, RETENTION) for t in reset)
    states = await retention_state.table_states(ch)
    assert states == {
        t: TableState(t, 30, default_lowered_at=done) if t in reset else _ledger_state(t, done)
        for t in written
    }
    assert {t for t, state in states.items() if state.default_due} == reset


class _Inserts:
    def __init__(self) -> None:
        self.rows: dict[str, list[dict[str, Any]]] = {}

    async def insert(self, table: str, rows: list[dict[str, Any]], **_: Any) -> None:
        self.rows.setdefault(table, []).extend(rows)

    async def query_all(self, *_: Any, **__: Any) -> list[Any]:
        return []


@pytest.mark.asyncio
async def test_the_marker_and_table_state_writes_carry_every_column() -> None:
    from tests.unit.schema_ddl import columns

    ch = _Inserts()
    await backfill_store.write_marker(backfill_store.Marker("loom.conversations", RETENTION), ch=ch)
    await retention_state.write_table_state(ch, _state())
    await ledger.record("loom.conversations", [_entry("o", "a", 1)], ch=ch)
    # `fold_at` stays in the schema for the builds that still write it; nothing reads it.
    unwritten = {"loom.retention_tables": {"fold_at"}}
    for table, (row,) in ch.rows.items():
        expected = set(columns(table.removeprefix("loom."))) - unwritten.get(table, set())
        assert set(row) == expected, table
    assert set(ch.rows) == {
        "loom.retention_backfills",
        "loom.retention_tables",
        "loom.retention_restamps",
    }


@pytest.mark.asyncio
async def test_an_org_default_row_carries_every_column(monkeypatch: pytest.MonkeyPatch) -> None:
    from server.identity.api.models_org_retention import OrgSetRetentionInput
    from server.identity.app import org_retention
    from tests.unit.schema_ddl import columns

    written: list[dict[str, Any]] = []

    async def no_refusal(ch: Any) -> None:
        return None

    async def org_row(org: str, *, ch: Any = None) -> None:
        return None

    async def insert_org_row(row: dict[str, Any], *, ch: Any = None) -> None:
        written.append(row)

    async def admit(ch: Any, org: str, namespace: Any) -> None:
        return None

    async def applies_by(ch: Any, org: str, **_: Any) -> None:
        return None

    from server.storage import retention_admission

    monkeypatch.setattr(org_retention, "_refuse_unsupported", no_refusal)
    monkeypatch.setattr(org_retention, "one_org", lambda org: None)
    monkeypatch.setattr(org_retention, "caller", lambda: ("admin", None))
    monkeypatch.setattr(org_retention, "get_client", lambda: None)
    monkeypatch.setattr(org_retention.repo, "org_row", org_row)
    monkeypatch.setattr(org_retention.repo, "insert_org_row", insert_org_row)
    monkeypatch.setattr(retention_admission, "admit", admit)
    monkeypatch.setattr(retention_admission, "applies_by", applies_by)
    out = await org_retention.handle_org_set_retention(
        OrgSetRetentionInput(org="o", retention_days=30)
    )
    (row,) = written
    assert set(row) == set(columns("org_retention"))
    assert out.retention_days == 30 and row["retention_changed_at"] == row["updated_at"]
    assert out.changed is True
    # 0 -> 30 days keeps rows for less than forever: a lowering, not a lengthening.
    assert row["retention_lowered_at"] == row["updated_at"]
    assert row["retention_lengthened_at"] == EPOCH


TABLE = "loom.conversations"
COLUMNS = frozenset({RETENTION})


class _World:
    """A table's rows per partition and its patch parts, the ledger, the table state and
    the mutations ClickHouse holds, as the restamp and backfill workers see them."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, **counts: int) -> None:
        self.counts = counts or {"p1": 10}
        self.counts_of: dict[str, dict[str, int]] = {}  # a namespace's rows, if not `counts`
        self.patch = (0, 0)
        self.limit = 1_000_000
        self.updates: list[str | None] = []
        self.timeout_above = 0  # a lightweight UPDATE of more entries than this times out
        self.refuse = False
        self.ledger: dict[tuple[str, str], Entry] = {}
        self.states: list[TableState] = []
        self.submitted: list[dict[str, Any]] = []
        self.mutations: dict[str, dict[str, Any]] = {}
        self.killed: list[str] = []
        self.backups: set[str] = set()  # the table groups a backup runs of
        self.holding: tuple[str, ...] = ("content",)  # the groups whose backups hold the table
        self.pending: list[Mutation] = []  # the table's unfinished mutations
        self.pending_reads = 0
        self.recalculated: set[str] = set()
        for module, name in (
            (store, "matched_rows"),
            (store, "lightweight_update"),
            (store, "patch_bytes"),
            (store, "patch_limit"),
            (backup_points, "backup_running"),
            (replicas, "cluster"),
            (patch_parts, "pending_mutations"),
            (ledger, "record"),
            (ledger, "check_or_submit_recalculation"),
            (retention_state, "write_table_state"),
        ):
            monkeypatch.setattr(module, name, getattr(self, name))
        for name in ("submit_mutation", "latest_mutation", "kill_mutation"):
            monkeypatch.setattr(worker, name, getattr(self, name))

    async def matched_rows(self, table: str, where: str, params: Any, **_: Any) -> dict[str, int]:
        # The namespace of the statement's first (org, namespace) pair; '' for an org default.
        namespace = params["pairs"][0][1] if params.get("pairs") else ""
        return dict(self.counts_of.get(namespace, self.counts))

    async def lightweight_update(
        self, table: str, set_clause: str, where: str, params: Any, **kw: Any
    ) -> None:
        if self.refuse:
            raise RuntimeError("Code: 755. DB::Exception: TOO_LARGE_LIGHTWEIGHT_UPDATES")
        if self.timeout_above and len(params["keys"]) > self.timeout_above:
            raise BackendTimeoutError("the statement ran past its deadline")
        partition = kw.get("partition")
        self.updates.append(partition)
        counts = await self.matched_rows(table, where, params)
        rows = counts[partition] if partition else sum(counts.values())
        self.patch = (self.patch[0] + rows * 32, self.patch[1] + rows)

    async def patch_bytes(self, table: str, **_: Any) -> tuple[int, int]:
        return self.patch

    async def patch_limit(self, table: str, **_: Any) -> int:
        return self.limit

    async def backup_running(self, group: str, *, ch: Any = None) -> bool:
        assert group in self.holding
        return group in self.backups

    async def cluster(self, ch: Any) -> str:
        return "loom"

    async def pending_mutations(self, tables: Any, *, cluster: str, **_: Any) -> list[Mutation]:
        assert cluster == "loom"
        self.pending_reads += 1
        return list(self.pending)

    async def record(self, table: str, rows: list[Entry], **_: Any) -> None:
        self.ledger.update({(e.org, e.namespace): e for e in rows})

    async def check_or_submit_recalculation(self, table: str, partition: str, **_: Any) -> bool:
        if partition in self.recalculated:
            return True
        self.recalculated.add(partition)
        return False

    async def write_table_state(self, ch: Any, state: TableState) -> None:
        self.states.append(state)

    async def submit_mutation(self, table: str, **kw: Any) -> None:
        self.submitted.append(kw)

    async def latest_mutation(self, table: str, tag: str, **_: Any) -> dict[str, Any] | None:
        return self.mutations.get(tag)

    async def kill_mutation(self, table: str, mutation_id: str, **_: Any) -> None:
        self.killed.append(mutation_id)


def _statement(*namespaces: str) -> plan.Statement:
    return plan.Statement(tuple(_entry("o", n, 60, days=7) for n in namespaces))


def _patches(world: _World) -> Any:
    return worker._Patches(used=world.patch[0], per_row=32, guard=world.limit // 2)


@pytest.mark.asyncio
async def test_a_restamp_within_the_guard_is_one_update_and_is_recorded_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch, p1=10, p2=5)
    outcome = await worker._send(None, TABLE, _statement("a"), COLUMNS, _patches(world), NOW)
    assert outcome == "sent" and world.updates == [None]
    done = world.ledger[("o", "a")]
    assert done.done_changed_at == done.changed_at and not done.issued


@pytest.mark.asyncio
async def test_a_restamp_past_the_split_goes_one_partition_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch, p1=worker._SPLIT_ROWS, p2=1)
    world.limit = 10**12
    outcome = await worker._send(None, TABLE, _statement("a"), COLUMNS, _patches(world), NOW)
    assert outcome == "sent" and world.updates == ["p1", "p2"]
    assert world.ledger[("o", "a")].done_changed_at > EPOCH


@pytest.mark.asyncio
async def test_a_partition_the_guard_cannot_take_folds_or_takes_the_mutation_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch, p1=10, p2=1_000)
    world.limit = 2 * 32 * 500  # the guard takes 500 rows
    # With patches already there, the run folds them and goes on after the fold.
    world.patch = (32 * 20, 20)
    patches = _patches(world)
    assert await worker._send(None, TABLE, _statement("a"), COLUMNS, patches, NOW) == "fold"
    assert world.updates == ["p1"] and ("o", "a") not in world.ledger
    # With none, the partition never fits: the restamp goes out as a tagged mutation.
    world.patch, world.updates = (0, 0), []
    world.counts = {"p2": 1_000}
    patches = _patches(world)
    assert await worker._send(None, TABLE, _statement("a"), COLUMNS, patches, NOW) == "submitted"
    (sent,) = world.submitted
    assert world.updates == [] and sent["mutation"].startswith("UPDATE retention_days")
    issued = world.ledger[("o", "a")]
    assert issued.issued_tag == sent["tag"] and issued.issued_at == NOW


@pytest.mark.asyncio
async def test_a_timed_out_restamp_is_halved_and_one_entry_takes_the_mutation_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch)
    world.timeout_above = 1
    statement = _statement("a", "b")
    assert await worker._send(None, TABLE, statement, COLUMNS, _patches(world), NOW) == "sent"
    assert world.updates == [None, None]
    assert all(world.ledger[("o", n)].done_changed_at > EPOCH for n in "ab")
    world.timeout_above, world.ledger = 0, {}

    async def always_late(*_: Any, **__: Any) -> None:
        raise BackendTimeoutError("the statement ran past its deadline")

    monkeypatch.setattr(store, "lightweight_update", always_late)
    assert await worker._send(None, TABLE, statement, COLUMNS, _patches(world), NOW) == "submitted"
    # The first half went out alone as a mutation; the second waits for the next run.
    assert [e.namespace for e in world.ledger.values() if e.issued_tag] == ["a"]
    assert ("o", "b") not in world.ledger


@pytest.mark.asyncio
async def test_a_restamp_refused_for_patch_size_folds_and_is_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch)
    world.refuse = True
    before = worker._refusals[TABLE]
    statement = _statement("a")
    assert await worker._send(None, TABLE, statement, COLUMNS, _patches(world), NOW) == "fold"
    assert worker._refusals[TABLE] == before + 1 and world.ledger == {}


@pytest.mark.asyncio
async def test_a_run_sends_no_lightweight_update_while_a_backup_of_its_group_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch)
    world.backups = {"content"}
    run = worker._run_lightweight
    assert await run(None, TABLE, [_statement("a")], COLUMNS, NOW) == {
        "restamped": 0,
        "paused_for_backup": 1,
    }
    assert world.updates == [] and world.ledger == {}
    # A backup of another group copies none of this table's parts.
    world.backups = {"governance", "memory"}
    assert await run(None, TABLE, [_statement("a")], COLUMNS, NOW) == {"restamped": 1}
    assert world.updates == [None]


LABELS = "loom.namespace_label_settings"  # a declared move (`backup_groups.MOVES`)


@pytest.mark.asyncio
@pytest.mark.parametrize("running", backup_groups.groups_holding(LABELS))
async def test_a_run_on_a_moved_table_pauses_while_a_backup_of_any_group_holding_it_runs(
    monkeypatch: pytest.MonkeyPatch, running: str
) -> None:
    """A moved table is in the backups of each group holding it: a patch written while any
    of them runs makes that backup take the table again."""
    holding = backup_groups.groups_holding(LABELS)
    assert len(holding) == 2
    world = _World(monkeypatch)
    world.holding = holding
    world.backups = {running}
    run = worker._run_lightweight
    assert await run(None, LABELS, [_statement("a")], COLUMNS, NOW) == {
        "restamped": 0,
        "paused_for_backup": 1,
    }
    assert world.updates == [] and world.ledger == {}
    # A backup of a group that does not hold it copies none of its parts.
    world.backups = set(backup_groups.GROUPS) - set(holding)
    assert await run(None, LABELS, [_statement("a")], COLUMNS, NOW) == {"restamped": 1}
    assert world.updates == [None]


@pytest.mark.asyncio
async def test_a_backup_that_starts_mid_run_stops_it_before_the_next_statement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch)
    update = world.lightweight_update

    async def then_a_backup_starts(*args: Any, **kwargs: Any) -> None:
        await update(*args, **kwargs)
        world.backups = {"content"}

    monkeypatch.setattr(store, "lightweight_update", then_a_backup_starts)
    statements = [_statement("a"), _statement("b"), _statement("c")]
    assert await worker._run_lightweight(None, TABLE, statements, COLUMNS, NOW) == {
        "restamped": 1,
        "paused_for_backup": 1,
    }
    assert world.updates == [None] and set(world.ledger) == {("o", "a")}


@pytest.mark.asyncio
async def test_a_run_writes_no_patch_into_a_partition_an_unfinished_mutation_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A fold of a patch in p1 would run only after the erasure's mutation: none is written
    # there, and the statement whose rows are all in p2 goes out.
    world = _World(monkeypatch, p1=10)
    world.counts_of = {"b": {"p2": 5}}
    created = NOW - timedelta(minutes=1)
    world.pending = [Mutation(TABLE, "0000000007", created, None, frozenset({"p1"}))]
    run = worker._run_lightweight
    statements = [_statement("a"), _statement("b")]
    assert await run(None, TABLE, statements, COLUMNS, NOW) == {
        "restamped": 1,
        "waiting_for_mutation": 1,
    }
    assert world.updates == [None] and set(world.ledger) == {("o", "b")}
    # A fold unfinished holds back no patch: the next fold runs after it.
    world.pending = [Mutation(TABLE, "0000000008", created, "p1", frozenset({"p1"}))]
    assert await run(None, TABLE, [_statement("a")], COLUMNS, NOW) == {"restamped": 1}


@pytest.mark.asyncio
async def test_a_run_reads_the_held_partitions_again_only_after_a_while(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch)
    update = world.lightweight_update
    created = NOW - timedelta(minutes=1)

    async def then_an_erasure_starts(*args: Any, **kwargs: Any) -> None:
        await update(*args, **kwargs)
        world.pending = [Mutation(TABLE, "0000000009", created, None, frozenset({"p1"}))]

    monkeypatch.setattr(store, "lightweight_update", then_an_erasure_starts)
    statements = [_statement("a"), _statement("b"), _statement("c")]
    assert await worker._run_lightweight(None, TABLE, statements, COLUMNS, NOW) == {"restamped": 3}
    assert world.pending_reads == 1
    # Read before each statement, the mutation holds back the ones after it.
    world.pending, world.pending_reads, world.ledger = [], 0, {}
    monkeypatch.setattr(worker, "_HELD_READ_S", 0)
    assert await worker._run_lightweight(None, TABLE, statements, COLUMNS, NOW) == {
        "restamped": 1,
        "waiting_for_mutation": 2,
    }
    assert world.pending_reads == 3 and set(world.ledger) == {("o", "a")}


@pytest.mark.asyncio
async def test_a_table_past_the_guard_waits_for_the_fold_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch)
    world.limit = 2 * 32 * 10
    world.patch = (32 * 11, 11)  # past half the limit: nothing goes out
    run = worker._run_lightweight
    assert await run(None, TABLE, [_statement("a")], COLUMNS, NOW) == {"waiting_for_fold": 1}
    assert world.updates == [] and world.recalculated == set() and world.states == []
    # A statement ClickHouse refuses for patch size stops the run until the fold.
    world.patch, world.refuse = (0, 0), True
    assert await run(None, TABLE, [_statement("a"), _statement("b")], COLUMNS, NOW) == {
        "restamped": 0,
        "waiting_for_fold": 1,
    }
    assert world.recalculated == set() and world.states == []


@pytest.mark.asyncio
async def test_a_submitted_restamp_is_checked_by_its_tag_at_the_next_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch)
    sent = NOW - timedelta(minutes=5)

    def issued(namespace: str, tag: str, at: datetime = sent) -> Entry:
        return _entry("o", namespace, 60, issued_changed_at=sent, issued_tag=tag, issued_at=at)

    world.mutations = {
        "done": {"is_done": 1},
        "failing": {"is_done": 0, "latest_fail_reason": "bad", "mutation_id": "m1"},
        "running": {"is_done": 0},
    }
    entries = [
        issued("a", "done"),
        issued("b", "failing"),
        issued("c", "lost"),
        issued("d", "young", at=NOW),
        issued("e", "running"),
    ]
    assert await worker._check_mutations(None, TABLE, entries, NOW)  # two still run
    done = world.ledger[("o", "a")]
    assert done.done_changed_at == sent and done.issued_tag == ""
    assert world.killed == ["m1"]
    # A failed or lost restamp is sent again by the next run, with the current values.
    for namespace in "bc":
        again = world.ledger[("o", namespace)]
        assert again.issued_tag == "" and again.done_changed_at == EPOCH
    assert ("o", "d") not in world.ledger and ("o", "e") not in world.ledger


KEY = (("table", TABLE),)
OLDEST = "restamp_oldest_change_time_seconds"
DAY = 24 * 60  # in the minutes `_entry` counts
Gauges = dict[str, dict[tuple[tuple[str, str], ...], float]]


def _gauges(entries: list[Entry], *, rewrite: bool) -> dict[str, float]:
    gauges: Gauges = defaultdict(dict)
    worker._measure(TABLE, entries, gauges, NOW, rewrite=rewrite)
    return {name: values[KEY] for name, values in gauges.items()}


def test_the_oldest_change_is_reported_once_it_is_older_than_two_of_its_tables_intervals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when a change that waits for its table's next run reads as behind: on a table
    whose restamp rewrites its parts, one run a week, `LoomRetentionRestampBehind` would
    fire while the worker runs on time."""
    monkeypatch.setattr(settings, "retention_restamp_interval_s", 86_400)
    monkeypatch.setattr(settings, "retention_restamp_rewrite_interval_s", 604_800)
    young, old = _entry("o", "a", 2 * DAY - 1), _entry("p", "b", 2 * DAY + 1)
    assert _gauges([young], rewrite=False)[OLDEST] == 0.0
    assert _gauges([young, old], rewrite=False)[OLDEST] == (old.changed_at - EPOCH).total_seconds()
    # The same change waits for the week's run of a rewritten table, and is still counted.
    waiting = _gauges([young, old], rewrite=True)
    assert waiting[OLDEST] == 0.0
    assert (waiting["restamp_pending_pairs"], waiting["restamp_orgs_waiting"]) == (2, 2)
    late = _entry("o", "c", 14 * DAY + 1)
    assert _gauges([old, late], rewrite=True)[OLDEST] == (late.changed_at - EPOCH).total_seconds()
    assert _gauges([], rewrite=False)[OLDEST] == 0.0


def _server(
    monkeypatch: pytest.MonkeyPatch, entries: list[Entry], versions: tuple[str, ...]
) -> Gauges:
    """A deployment under the Postgres authority, at NOW, whose one backfilled table is
    TABLE with `entries` pending on it, on a ClickHouse whose replicas run `versions` with
    lightweight updates on and the block-number columns on TABLE. Returns the gauges a
    pass publishes."""
    ch = (
        RecordingCH()
        .on("SELECT version()", [{"version()": version} for version in versions])
        .on("name = 'enable_lightweight_update'", [{"value": "1"}])
        .on(block_columns.CARRIERS_SQL, [{"name": TABLE.removeprefix("loom.")}])
        .on("FROM loom.retention_tables", [])
    )
    published: Gauges = {}

    async def backfilled(ch: Any, *, fresh: bool = False) -> frozenset[tuple[str, str]]:
        return frozenset({(TABLE, RETENTION)})

    async def no_warm_volume(ch: Any, settings_obj: Any) -> frozenset[str]:
        return frozenset()

    async def pending(table: str, **_: Any) -> list[Entry]:
        return entries

    async def no(*_: Any, **__: Any) -> bool:
        return False

    def publish(name: str, gauge: str, values: dict[tuple[tuple[str, str], ...], float]) -> None:
        published[gauge] = values

    monkeypatch.setattr(worker, "get_client", lambda: ch)
    monkeypatch.setattr(worker, "naive_utc_now", lambda: NOW)
    monkeypatch.setattr(retention_state, "stamped_clauses", lambda: True)
    monkeypatch.setattr(retention_state, "older_build_live", no)
    monkeypatch.setattr(retention_state, "backfilled", backfilled)
    monkeypatch.setattr(retention_overrides, "warm_volume_tables", no_warm_volume)
    monkeypatch.setattr(retention_state, "publish", publish)
    monkeypatch.setattr(store, "pending", pending)
    monkeypatch.setattr(store, "recalc_in_flight", no)
    return published


@pytest.mark.stamp_clauses
@pytest.mark.asyncio
async def test_a_pass_patches_a_table_whose_replicas_all_take_a_patch_of_a_stamp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch)
    change = _entry("o", "a", 3 * DAY, days=7)
    published = _server(monkeypatch, [change], ("26.11.18.10", "26.11.18.10"))
    assert await worker.run_pass() == {TABLE: {"restamped": 1}}
    assert world.updates == [None] and world.submitted == []
    assert world.ledger[("o", "a")].done_changed_at == change.changed_at
    # Three days is past two daily runs.
    assert published[OLDEST] == {KEY: (change.changed_at - EPOCH).total_seconds()}
    assert published["patch_bytes"] == {KEY: 0}


@pytest.mark.stamp_clauses
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "versions",
    [("26.12.2.9",), ("26.11.18.10", "26.12.7.8")],
    ids=["refusing", "one-replica-upgraded"],
)
async def test_a_pass_rewrites_every_table_once_a_replica_refuses_a_patch_of_a_stamp(
    monkeypatch: pytest.MonkeyPatch, versions: tuple[str, ...]
) -> None:
    """Fails when the pass asks which tables take a lightweight UPDATE at all
    (`lightweight_tables`) instead of which a restamp may patch (`restamp_patches`):
    every pass of the table would then end on the replica's refusal."""
    world = _World(monkeypatch)
    change = _entry("o", "a", 3 * DAY, days=7)
    published = _server(monkeypatch, [change], versions)
    assert await worker.run_pass() == {TABLE: {"restamp_submitted": 1}}
    (sent,) = world.submitted
    assert world.updates == [] and sent["mutation"].startswith("UPDATE retention_days")
    assert world.ledger[("o", "a")].issued_tag == sent["tag"]
    # The one run of a rewritten table does the daily and the hold work.
    (state,) = world.states
    assert state.daily_at == state.hold_at == NOW
    # Three days is inside the week between two runs, and no patch part is measured.
    assert published[OLDEST] == {KEY: 0.0} and "patch_bytes" not in published


def _marker(**kw: Any) -> backfill_store.Marker:
    return backfill_store.Marker(TABLE, RETENTION, started_at=NOW - timedelta(hours=1), **kw)


class _Directory:
    """The directory ranges the backfill walks, and the markers it writes."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *ranges: backfill_store.Range) -> None:
        from server.erasure.workers import retention_backfill

        self.ranges = {r.lo: r for r in ranges}
        self.markers: list[backfill_store.Marker] = []
        self.order: list[str] = []
        monkeypatch.setattr(backfill_store, "next_range", self.next_range)
        monkeypatch.setattr(backfill_store, "range_at", self.range_at)
        monkeypatch.setattr(backfill_store, "write_marker", self.write_marker)
        monkeypatch.setattr(backfill_store, "ledger_rows", self.ledger_rows)
        monkeypatch.setattr(retention_backfill, "naive_utc_now", lambda: NOW)

    async def next_range(self, stamp: str, lo: tuple[str, str], **_: Any) -> backfill_store.Range:
        return self.ranges[lo]

    async def range_at(self, stamp: str, lo: Any, hi: Any, **_: Any) -> backfill_store.Range:
        r = self.ranges[lo]
        assert r.hi == hi
        return r

    async def write_marker(self, marker: backfill_store.Marker, **_: Any) -> None:
        self.markers.append(marker)
        self.order.append("marker")

    async def ledger_rows(self, table: str, keys: Any, **_: Any) -> dict[Any, Entry]:
        return {}


@pytest.mark.asyncio
async def test_the_backfill_records_its_range_and_resumes_at_its_stored_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from server.erasure.workers import retention_backfill

    world = _World(monkeypatch)
    for name in ("submit_mutation", "latest_mutation", "kill_mutation"):
        monkeypatch.setattr(retention_backfill, name, getattr(world, name))
    item = backfill_store.Item
    old = NOW - timedelta(days=1)
    first = backfill_store.Range(("", ""), ("o", "m"), (item("o", "a", 7, old),), ())
    last = backfill_store.Range(("o", "m"), None, (item("o", "z", 9, NOW),), ())
    directory = _Directory(monkeypatch, first, last)

    assert await retention_backfill.backfill_step(None, _marker()) == "submitted"
    sent = directory.markers[-1]
    assert sent.issued_hi == ("o", "m") and sent.issued_at == NOW
    assert world.submitted[-1]["tag"] == sent.issued_tag
    assert await retention_backfill.backfill_step(None, sent) == "running"  # not listed yet

    # Finished: its range is read back at the stored end, whatever the directory's ranges
    # now are, its old change is covered, and the walk moves on from that end.
    world.mutations[sent.issued_tag] = {"is_done": 1, "create_time": NOW}
    assert await retention_backfill.backfill_step(None, sent) == "submitted"
    assert world.ledger[("o", "a")].done_changed_at == old
    moved, issued = directory.markers[-2:]
    assert moved.lo == ("o", "m") and moved.issued_tag == ""
    assert issued.issued_hi is None and issued.issued_tag != sent.issued_tag

    # The last range: its change came after the statement, so it stays pending.
    world.mutations[issued.issued_tag] = {"is_done": 1, "create_time": NOW}
    assert await retention_backfill.backfill_step(None, issued) == "finished"
    assert ("o", "z") not in world.ledger
    assert directory.markers[-1].finished and directory.markers[-1].issued_tag == ""


@pytest.mark.asyncio
async def test_an_org_default_counts_only_in_the_range_that_starts_the_org(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The org's earlier range may carry its older default, so a range that starts
    inside the org leaves the change pending for the org-wide restamp."""
    from server.erasure.workers import retention_backfill

    world = _World(monkeypatch)
    for name in ("submit_mutation", "latest_mutation", "kill_mutation"):
        monkeypatch.setattr(retention_backfill, name, getattr(world, name))
    item = backfill_store.Item
    set_at = NOW - timedelta(days=1)
    raised_at = NOW - timedelta(minutes=20)
    # `first` wrote 30; the org moved to 400 after its statement, so `inside` must not count it.
    first = backfill_store.Range(("", ""), ("o", "m"), (), (item("o", "", 30, set_at),))
    inside = backfill_store.Range(
        ("o", "m"), None, (item("o", "p", 7, raised_at),), (item("o", "", 400, raised_at),)
    )
    directory = _Directory(monkeypatch, first, inside)

    starts_at = NOW - timedelta(minutes=30)
    starts = _marker(
        issued_tag="s", issued_at=starts_at, issued_hi_org="o", issued_hi_namespace="m"
    )
    world.mutations["s"] = {"is_done": 1, "create_time": starts_at}
    assert await retention_backfill.backfill_step(None, starts) == "submitted"
    assert world.ledger[("o", "")].done_changed_at == set_at

    inside_sent = directory.markers[-1]
    world.mutations[inside_sent.issued_tag] = {"is_done": 1, "create_time": NOW}
    assert await retention_backfill.backfill_step(None, inside_sent) == "finished"
    assert world.ledger[("o", "p")].done_changed_at == raised_at
    assert world.ledger[("o", "")].done_changed_at == set_at


@pytest.mark.asyncio
async def test_a_lost_or_failed_backfill_range_is_sent_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from server.erasure.store.mutations import MutationFailed
    from server.erasure.workers import retention_backfill

    world = _World(monkeypatch)
    for name in ("submit_mutation", "latest_mutation", "kill_mutation"):
        monkeypatch.setattr(retention_backfill, name, getattr(world, name))
    whole = backfill_store.Range(("", ""), None, (), ())
    directory = _Directory(monkeypatch, whole)
    sent = world.submit_mutation

    async def submit(table: str, **kw: Any) -> None:
        directory.order.append("submit")
        await sent(table, **kw)

    monkeypatch.setattr(retention_backfill, "submit_mutation", submit)
    lost = _marker(issued_tag="gone", issued_at=NOW - timedelta(minutes=5))
    assert await retention_backfill.backfill_step(None, lost) == "submitted"
    assert directory.markers[-1].issued_tag not in ("", "gone")
    # Recorded before it is sent: a pass that dies in between sends it again.
    assert directory.order[-2:] == ["marker", "submit"] and len(world.submitted) == 1

    world.mutations["bad"] = {"is_done": 0, "latest_fail_reason": "x", "mutation_id": "m9"}
    with pytest.raises(MutationFailed):
        await retention_backfill.backfill_step(None, _marker(issued_tag="bad", issued_at=NOW))
    assert world.killed == ["m9"] and directory.markers[-1].issued_tag == ""


@pytest.mark.asyncio
async def test_an_older_build_sends_every_backfill_back_to_the_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from server.core import pg
    from server.erasure.workers import retention_backfill

    finished = _marker(finished_at=NOW)
    written: list[backfill_store.Marker] = []

    async def markers(**_: Any) -> dict[tuple[str, str], backfill_store.Marker]:
        return {(TABLE, RETENTION): finished}

    async def write_marker(marker: backfill_store.Marker, **_: Any) -> None:
        written.append(marker)

    async def live(ch: Any) -> None:
        return None

    monkeypatch.setattr(pg, "enabled", lambda: True)
    monkeypatch.setattr(retention_backfill, "get_client", lambda: None)
    monkeypatch.setattr(backfill_store, "markers", markers)
    monkeypatch.setattr(backfill_store, "write_marker", write_marker)
    monkeypatch.setattr(retention_state, "walks_trusted_after", live)
    assert "waiting" in await retention_backfill.run_pass()
    assert written == [backfill_store.Marker(TABLE, RETENTION)]


@pytest.mark.asyncio
async def test_an_older_build_that_left_unseen_still_sends_its_walks_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An older process that held the lease all along and stopped: the walk that
    started before its last beat starts again, one that started after it stays done."""
    from server.core import pg
    from server.erasure.workers import retention_backfill

    before = backfill_store.Marker(
        "loom.agent_events", RETENTION, started_at=NOW - timedelta(hours=2), finished_at=NOW
    )
    after = _marker(finished_at=NOW)  # started an hour ago
    written: list[backfill_store.Marker] = []

    async def markers(**_: Any) -> dict[tuple[str, str], backfill_store.Marker]:
        return {(m.table, m.stamp): m for m in (before, after)}

    async def write_marker(marker: backfill_store.Marker, **_: Any) -> None:
        written.append(marker)

    async def last_beat(ch: Any) -> Any:
        return NOW - timedelta(minutes=90)

    async def step(ch: Any, marker: backfill_store.Marker) -> str:
        return "submitted"

    async def warm(ch: Any, settings_obj: Any) -> frozenset[str]:
        return frozenset()

    monkeypatch.setattr(pg, "enabled", lambda: True)
    monkeypatch.setattr(retention_backfill, "get_client", lambda: None)
    monkeypatch.setattr(retention_backfill, "backfill_step", step)
    monkeypatch.setattr(retention_overrides, "warm_volume_tables", warm)
    monkeypatch.setattr(backfill_store, "markers", markers)
    monkeypatch.setattr(backfill_store, "write_marker", write_marker)
    monkeypatch.setattr(retention_state, "walks_trusted_after", last_beat)
    outcome = await retention_backfill.run_pass()
    assert written == [backfill_store.Marker("loom.agent_events", RETENTION)]
    assert outcome[f"loom.agent_events:{RETENTION}"] == "submitted"
    assert f"{TABLE}:{RETENTION}" not in outcome
