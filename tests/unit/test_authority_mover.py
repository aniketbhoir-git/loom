"""`loom authority migrate`'s pre-copy (docs/architecture/authority-migration.md): every
Postgres table has a class, a ClickHouse row converts to the row a commit stores, the
copy and its read-back hash alike, a fingerprint pass reads again exactly the
partitions it must, a scope cut short or failing verification is copied again, and the
preconditions refuse what they name. The copy's Postgres statements run against real
stores in `tests/integration/test_authority_migrate.py`."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import pytest

from server.cli import authority_migrate
from server.cli import authority_mover as mover
from server.core import authority_copy, pg
from server.core.errors import ValidationError
from server.core.paths import PG_MIGRATIONS_DIR
from server.memory.store import pg_memory
from server.memory.store.rows import MEMORY_PERSISTED_COLS, build_first_version_row
from server.settings import settings
from tests.unit.clickhouse_local import CLICKHOUSE, LocalCH, ddl

NOW = datetime(2030, 1, 2, 3, 4, 5)


def test_every_postgres_table_has_a_class() -> None:
    created = {
        m.group(1)
        for path in sorted(PG_MIGRATIONS_DIR.glob("*.sql"))
        for m in re.finditer(r"CREATE TABLE IF NOT EXISTS loom\.(\w+)", path.read_text())
    }
    assert created == set(authority_copy.TABLE_CLASSES)


def test_an_erasure_reaches_every_table_the_pre_copy_fills() -> None:
    assert set(authority_copy.FORGOTTEN_TABLES) == {
        t
        for t, c in authority_copy.TABLE_CLASSES.items()
        if c.startswith("copied") and "window" not in c
    }
    # Each is removed by namespace and found by user.
    for table in authority_copy.FORGOTTEN_TABLES:
        sql = "\n".join(p.read_text() for p in sorted(PG_MIGRATIONS_DIR.glob("*.sql")))
        body = sql.split(f"CREATE TABLE IF NOT EXISTS loom.{table} (", 1)[1].split(");", 1)[0]
        assert "namespace text" in body and "user_id text" in body, table


def _writer_row(**over: Any) -> dict[str, Any]:
    """A `loom.memory` row as a writer builds it."""
    row = build_first_version_row(
        {
            "org": "o",
            "namespace": "n",
            "agent": "a",
            "user_id": "u",
            "session_id": "-",
            "memory_key": "k",
            "memory_type": "fact",
            "value": '{"x": 1}',
            "confidence": 0.9,
            "version": 1_900_000_000_123_456_789,
            "content_sha256": "ab" * 32,
            "status": "active",
            "actor": "sa:w",
            "source_class": "direct",
            "memory_id": str(UUID(int=1)),
        },
        now=NOW,
    )
    row.update(over)
    return {c: row.get(c) for c in MEMORY_PERSISTED_COLS}


def _ch_row(**over: Any) -> dict[str, Any]:
    """The same row as a raw ClickHouse read returns it: the hash as padded bytes, ids as
    UUIDs and `value_json` as a parsed object."""
    row = _writer_row(**over)
    row["memory_id"] = UUID(str(row["memory_id"]))
    row["conflict_with"] = [UUID(str(i)) for i in row["conflict_with"] or []]
    row["content_sha256"] = str(row["content_sha256"]).encode().ljust(64, b"\x00")
    row["value_json"] = json.loads(row["value"]) if row["value"].startswith("{") else {}
    return row


def test_a_clickhouse_row_converts_to_the_row_a_commit_stores() -> None:
    """The mover stores what a commit of the writer's row stores."""
    for over in ({}, {"conflict_with": [str(UUID(int=7))]}, {"value": "plain text"}):
        writer = _writer_row(**over)
        writer["value_json"] = writer["value"] if writer["value"].startswith("{") else "{}"
        assert mover.stored_row(_ch_row(**over)) == pg_memory.sparse_row(
            pg_memory.encode_row(writer)
        )


def test_a_row_lacking_a_column_is_refused() -> None:
    row = _ch_row()
    del row["actor"]
    with pytest.raises(RuntimeError, match="actor"):
        mover.stored_row(row)


def test_a_value_postgres_cannot_store_is_refused_naming_its_scope_and_key() -> None:
    with pytest.raises(mover.Refused, match=r"scope o/n, key 'k'"):
        mover._convert(("o", "n"), _ch_row(value="a\x00b"))
    with pytest.raises(ValidationError):
        mover.stored_row(_ch_row(value="a\x00b"))


def test_a_revision_keeps_only_a_profile_payload_and_always_its_metadata() -> None:
    fact = mover.revision(mover.stored_row(_ch_row()))
    assert fact["row"] is None
    assert (fact["agent"], fact["memory_key"], fact["status"]) == ("a", "k", "active")
    assert fact["committed_at"] == datetime(2030, 3, 17, 17, 46, 40, 123456, tzinfo=UTC)
    assert fact["audit"] == {"migrated": True}
    assert set(fact) == set(mover.REVISION_COLUMNS)
    profile = mover.revision(mover.stored_row(_ch_row(agent="-", memory_type="profile")))
    assert profile["row"] is not None and profile["row"]["memory_type"] == "profile"


def test_the_copy_and_its_read_back_hash_alike() -> None:
    """Postgres reads a timestamptz back aware in its session's zone, a uuid as a UUID,
    and jsonb through JSON; the copy built them naive or aware, as text, and as dicts."""
    stored = mover.stored_row(_ch_row(agent="-", memory_type="profile"))
    built = mover.revision(stored)
    naive = dict(built) | {"committed_at": built["committed_at"].replace(tzinfo=None)}
    read_back = dict(built) | {
        "memory_id": UUID(built["memory_id"]),
        "committed_at": built["committed_at"].astimezone(datetime.now().astimezone().tzinfo),
        "row": json.loads(json.dumps(built["row"])),
        "audit": json.loads(json.dumps(built["audit"])),
    }
    assert mover.digest(built) == mover.digest(read_back) == mover.digest(naive)
    assert mover.digest(built) != mover.digest(built | {"status": "deleted"})
    assert mover.digest(mover.head(stored)) != mover.digest(
        mover.head(mover.stored_row(_ch_row(redacted_at=NOW)))
    )


# ---- real SQL on clickhouse-local -------------------------------------------------------

needs_clickhouse = pytest.mark.skipif(CLICKHOUSE is None, reason="no clickhouse binary")


def _insert(*rows: dict[str, Any]) -> str:
    cols = sorted({c for r in rows for c in r})
    values = ", ".join(
        "(" + ", ".join("NULL" if r.get(c) is None else repr(r[c]) for c in cols) + ")"
        for r in rows
    )
    return f"INSERT INTO loom.memory ({', '.join(cols)}) VALUES {values}"


def _row(key: str, version: int, **over: Any) -> dict[str, Any]:
    return {
        "org": "o",
        "namespace": "n",
        "agent": "a",
        "user_id": "u",
        "session_id": "-",
        "memory_key": key,
        "version": version,
        "content_sha256": "x",
        "created_at": "2026-01-05 00:00:00",
        **over,
    }


async def _fingerprint(*rows: dict[str, Any]) -> str:
    ch = LocalCH("USE loom", ddl("memory"), _insert(*rows))
    out = await mover._partition_fingerprints(ch, "memory", "202601", 1, mover.ServerPin())
    return out[("o", "n")]


@needs_clickhouse
@pytest.mark.asyncio
async def test_the_fingerprint_counts_a_row_holding_a_null() -> None:
    """cityHash64 of a NULL argument is NULL, which `sum` skips: the row with no
    `redacted_at` still changes the hash when its hash column does."""
    one = await _fingerprint(_row("k", 1), _row("j", 1))
    assert one.startswith(f"{mover.FORM}:2:2:")
    assert await _fingerprint(_row("k", 1), _row("j", 1, content_sha256="y")) != one
    assert await _fingerprint(_row("k", 1), _row("j", 1, redacted_at=str(NOW))) != one


@needs_clickhouse
@pytest.mark.asyncio
async def test_a_lightweight_update_changes_its_partition_part_set() -> None:
    """A lightweight update writes a patch part under `patch-<hash>-<partition>`: it
    counts in the data partition's set."""
    setup = ["USE loom", "SET enable_lightweight_update = 1", ddl("memory"), _insert(_row("k", 1))]
    before = await mover._part_sets(LocalCH(*setup), "memory", mover.ServerPin())
    after = await mover._part_sets(
        LocalCH(*setup, "UPDATE loom.memory SET recall_count = 3 WHERE memory_key = 'k'"),
        "memory",
        mover.ServerPin(),
    )
    assert set(before) == set(after) == {"202601"}
    assert before["202601"] != after["202601"]


@needs_clickhouse
@pytest.mark.asyncio
async def test_pages_read_every_row_once_across_tied_leading_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mover, "PAGE_ROWS", 2)
    rows = [
        _row(key, v, agent=agent)
        for agent in ("a", "b")
        for key, v in (("k", 1), ("k", 2), ("j", 1))
    ]
    ch = LocalCH(
        "USE loom",
        ddl("memory_versions"),
        _insert(*rows).replace("loom.memory ", "loom.memory_versions "),
    )
    for size in (2, 3, 6, 7):
        monkeypatch.setattr(mover, "PAGE_ROWS", size)
        seen = [
            (r["agent"], r["memory_key"], int(r["version"]))
            async for page in mover._pages(
                ch, "memory_versions", ("o", "n"), mover.REVISION_ORDER, 1, mover.ServerPin()
            )
            for r in page
        ]
        assert sorted(seen) == sorted((r["agent"], r["memory_key"], r["version"]) for r in rows)
        assert len(seen) == len(set(seen)) == 6, size


def test_reads_from_two_servers_refuse() -> None:
    pin = mover.ServerPin()
    pin.check("h1")
    pin.check("h1")
    with pytest.raises(mover.Refused, match="two ClickHouse servers"):
        pin.check("h2")


# ---- the fingerprint pass ---------------------------------------------------------------


class _CH:
    def __init__(self, parts: dict[str, str], scopes: dict[str, dict[tuple[str, str], int]]):
        self.parts, self.scopes = parts, scopes
        self.read: list[str] = []

    async def query_all(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "system.parts" in sql:
            return [{"partition": p, "parts": s, "mover_host": "h"} for p, s in self.parts.items()]
        self.read.append(params["p"])
        return [
            {"org": o, "namespace": n, "n": f, "u": 1, "h": 2, "mover_host": "h"}
            for (o, n), f in self.scopes.get(params["p"], {}).items()
        ]


def _recording(monkeypatch: pytest.MonkeyPatch, rows: list[tuple[str, str, str, str, str]]) -> None:
    async def fetch(sql: str, *args: Any) -> list[dict[str, Any]]:
        return [
            {"org": o, "namespace": n, "partition_id": p, "fingerprint": f, "parts": s}
            for o, n, p, f, s in rows
        ]

    monkeypatch.setattr(pg, "fetch", fetch)


def _fp(n: int) -> str:
    return f"{mover.FORM}:{n}:1:2"


async def _pass(ch: _CH) -> mover.Pass:
    return await mover.fingerprint_pass(ch, "memory", threads=1, pin=mover.ServerPin())


@pytest.mark.asyncio
async def test_a_pass_reads_only_partitions_whose_parts_or_form_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _recording(
        monkeypatch,
        [
            ("o", "same", "p1", _fp(3), "s1"),
            ("o", "merged", "p2", _fp(3), "old"),
            ("o", "written", "p3", _fp(3), "old"),
            ("o", "gone", "p4", _fp(3), "s4"),
            ("o", "old-form", "p5", "3:1:2", "s5"),
        ],
    )
    ch = _CH(
        {"p1": "s1", "p2": "new", "p3": "new", "p5": "s5", "p6": "s6"},
        {
            "p2": {("o", "merged"): 3},
            "p3": {("o", "written"): 4},
            "p5": {("o", "old-form"): 3},
            "p6": {("o", "fresh"): 1},
        },
    )
    out = await _pass(ch)
    assert sorted(ch.read) == ["p2", "p3", "p5", "p6"]
    assert out.changed == {("o", "written"), ("o", "gone"), ("o", "old-form"), ("o", "fresh")}
    assert out.parts["p4"] == "" and out.scopes["p4"] == {}
    assert mover._recorded_for(("o", "gone"), {"memory": out})[("memory", "p4")] == ""
    # Rows count every partition: as recorded where skipped, as read where recomputed.
    assert out.rows[("o", "same")] == 3 and out.rows[("o", "written")] == 4
    assert ("o", "gone") not in out.rows


@pytest.mark.asyncio
@pytest.mark.parametrize("marked", [mover.PENDING + _fp(3), mover.PENDING, "forgotten"])
async def test_a_scope_left_unverified_or_forgotten_is_copied_again(
    monkeypatch: pytest.MonkeyPatch, marked: str
) -> None:
    """A copy cut short or failing verification leaves its rows pending with no part set,
    and an erasure marks them forgotten: their partitions are read again and the scope
    counts as changed though nothing was written since, while a verified scope beside
    it stays unchanged."""
    _recording(
        monkeypatch,
        [("o", "a", "p1", _fp(3), "s1"), ("o", "s", "p1", marked, "")],
    )
    ch = _CH({"p1": "s1"}, {"p1": {("o", "a"): 3, ("o", "s"): 3}})
    out = await _pass(ch)
    assert ch.read == ["p1"]
    assert out.changed == {("o", "s")}


# ---- the pass loop ----------------------------------------------------------------------


class _Calls:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes, self.verified = outcomes, 0


def _loop(monkeypatch: pytest.MonkeyPatch, outcomes: list[Any]) -> _Calls:
    """`_copy_verified` with each copy's outcome scripted: a list of problems, or an
    exception the copy raises."""
    calls = _Calls(outcomes)

    async def copy_scope(*_: Any) -> mover.Copied:
        outcome = calls.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        calls.problems = outcome  # type: ignore[attr-defined]
        return mover.Copied(heads=1, revisions=2)

    async def verify_scope(scope: Any, copied: Any) -> list[str]:
        return calls.problems  # type: ignore[attr-defined,no-any-return]

    async def verified(scope: Any) -> None:
        calls.verified += 1

    monkeypatch.setattr(mover, "copy_scope", copy_scope)
    monkeypatch.setattr(mover, "verify_scope", verify_scope)
    monkeypatch.setattr(mover, "_verified", verified)
    return calls


@pytest.mark.asyncio
async def test_a_scope_verifying_on_a_later_try_is_recorded_verified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _loop(monkeypatch, [["hashes differ"], mover.Torn("torn"), []])
    copied = await mover._copy_verified(None, ("o", "n"), {}, 1, mover.ServerPin())
    assert (copied.heads, copied.revisions, calls.verified) == (1, 2, 1)


@pytest.mark.asyncio
async def test_three_failures_stop_the_run_naming_the_scope_its_rows_left_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _loop(monkeypatch, [["a"], mover.Torn("heads read without their revision"), ["c"]])
    with pytest.raises(mover.Refused, match=r"scope o/n failed verification 3 times: c"):
        await mover._copy_verified(None, ("o", "n"), {}, 1, mover.ServerPin())
    assert calls.verified == 0 and not calls.outcomes


@pytest.mark.asyncio
async def test_a_copy_error_is_not_retried_as_a_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _loop(monkeypatch, [RuntimeError("Postgres went away"), []])
    with pytest.raises(RuntimeError, match="went away"):
        await mover._copy_verified(None, ("o", "n"), {}, 1, mover.ServerPin())


# ---- preconditions ----------------------------------------------------------------------


class _GrantsCH:
    def __init__(
        self,
        grants: list[tuple[str, str | None]],
        *,
        roles: int = 0,
        users: dict[str, str] | None = None,
        me: str = "loom_mover",
        granted: bytes = b"1\n",
    ) -> None:
        self.grants, self.roles, self.me, self.granted = grants, roles, me, granted
        self.users = {"loom_app": "local_directory", "loom_next": "local_directory"}
        self.users.update(users or {})

    async def query_one(self, sql: str, params: dict[str, Any] | None = None) -> Any:
        if "currentUser" in sql:
            return {"u": self.me}
        if "system.users" in sql:
            storage = self.users.get((params or {})["u"])
            return None if storage is None else {"storage": storage}
        return {"n": self.roles}

    async def query_all(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"access_type": a, "database": d, "own": d == "loom"} for a, d in self.grants]

    async def raw_bytes(self, sql: str) -> bytes:
        return self.granted


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "grants",
    [[("INSERT", "loom")], [("ALL", "loom")], [("SELECT", "loom"), ("INSERT", None)]],
)
async def test_a_user_holding_insert_directly_can_be_fenced(
    grants: list[tuple[str, str | None]],
) -> None:
    await mover.check_fenceable(_GrantsCH(grants), "loom_app")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ch", "reason"),
    [
        (_GrantsCH([("INSERT", "loom"), ("ROLE ADMIN", None)]), "manage access"),
        (_GrantsCH([("ALL", None)]), "manage access"),
        (_GrantsCH([("INSERT", "other")]), "no INSERT directly"),
        (_GrantsCH([("INSERT", "loom")], roles=1), "holds roles"),
        (_GrantsCH([("INSERT", "loom")], users={"loom_app": "users_xml"}), "defined in XML"),
        (_GrantsCH([("INSERT", "loom")], me="loom_app"), "the user it fences"),
    ],
)
async def test_a_user_a_revoke_cannot_fence_is_refused(ch: _GrantsCH, reason: str) -> None:
    with pytest.raises(mover.Refused, match=reason):
        await mover.check_fenceable(ch, "loom_app")
    with pytest.raises(mover.Refused, match="no user loom_gone"):
        await mover.check_fenceable(_GrantsCH([]), "loom_gone")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ch", "next_user", "reason"),
    [
        (_GrantsCH([]), "loom_app", "a user of its own"),
        (_GrantsCH([], me="loom_next"), "loom_next", "a user of its own"),
        (_GrantsCH([], users={"loom_next": "users_xml"}), "loom_next", "defined in XML"),
        (_GrantsCH([]), "loom_none", "no user loom_none"),
        (_GrantsCH([], granted=b"0\n"), "loom_next", "lacks INSERT"),
    ],
)
async def test_a_next_user_the_switch_cannot_start_on_is_refused(
    ch: _GrantsCH, next_user: str, reason: str
) -> None:
    with pytest.raises(mover.Refused, match=reason):
        await mover.check_next_user(ch, "loom_app", next_user, "pw")


@pytest.mark.asyncio
async def test_a_next_user_that_writes_memory_passes() -> None:
    await mover.check_next_user(_GrantsCH([]), "loom_app", "loom_next", "pw")


class _OneCH:
    def __init__(self, one: Any = None, rows: list[dict[str, Any]] | None = None) -> None:
        self.one, self.rows = one, rows or []

    async def query_one(self, sql: str, params: Any = None) -> Any:
        return self.one

    async def query_all(self, sql: str, params: Any = None) -> list[dict[str, Any]]:
        return self.rows


@pytest.mark.asyncio
async def test_the_capacity_estimate_keeps_its_headroom() -> None:
    ch = _OneCH({"b": 8 * 10**9})
    assert await mover.check_capacity(ch, 10.5) == 8 * 10**9
    with pytest.raises(mover.Refused, match="30% headroom exceeds --pg-capacity-gb 10"):
        await mover.check_capacity(ch, 10)


@pytest.mark.asyncio
async def test_a_table_ttl_refuses_and_a_column_naming_ttl_does_not() -> None:
    column = "CREATE TABLE loom.memory (`c` String COMMENT ' TTL ') ENGINE = RMT ORDER BY c"
    await mover.check_no_ttl(_OneCH(rows=[{"name": "memory", "create_table_query": column}]))
    table = "CREATE TABLE loom.memory (`c` DateTime) ENGINE = RMT ORDER BY c TTL c + 1"
    with pytest.raises(mover.Refused, match="memory"):
        await mover.check_no_ttl(_OneCH(rows=[{"name": "memory", "create_table_query": table}]))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("record", "reason"),
    [
        (None, "records no authority"),
        ({"authority": "migrating", "epoch": 2}, "the switch has begun"),
        ({"authority": "postgres", "epoch": 1}, "already postgres"),
    ],
)
async def test_the_pre_copy_needs_a_clickhouse_record(
    monkeypatch: pytest.MonkeyPatch, record: Any, reason: str
) -> None:
    from server.core import pg_profile

    async def recorded(ch: Any, *, warn: bool = True) -> Any:
        return record

    monkeypatch.setattr(pg_profile, "ch_record_if_migrated", recorded)
    with pytest.raises(mover.Refused, match=reason):
        await mover.ch_record(None)


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("storage_authority", "postgres", "LOOM_STORAGE_AUTHORITY=clickhouse"),
        ("pg_dsn", "", "LOOM_PG_DSN"),
        ("retention_memory_days", 30, "TTLs"),
        ("retention_documents_days", 30, "TTLs"),
    ],
)
def test_the_settings_a_pre_copy_refuses(
    monkeypatch: pytest.MonkeyPatch, field: str, value: Any, reason: str
) -> None:
    monkeypatch.setattr(settings, "storage_authority", "clickhouse")
    monkeypatch.setattr(settings, "pg_dsn", "postgres://x")
    mover.check_settings()
    monkeypatch.setattr(settings, field, value)
    with pytest.raises(mover.Refused, match=reason):
        mover.check_settings()


class _PG:
    """A Postgres with the mover's binding statements: `held` is its authority record
    (absent when the table is), `memory` whether it holds a memory head."""

    def __init__(self, held: dict[str, Any] | None, *, tables: bool, memory: bool) -> None:
        self.held, self.tables, self.memory = held, tables, memory
        self.migrated = False
        self.inserted: list[Any] = []

    async def fetchval(self, sql: str, *args: Any) -> Any:
        if "to_regclass" in sql:
            return self.tables or self.migrated
        return 1 if self.memory else None

    async def fetchrow(self, sql: str, *args: Any) -> Any:
        return self.held

    async def execute(self, sql: str, *args: Any) -> None:
        self.inserted.append(args)


def _bound(monkeypatch: pytest.MonkeyPatch, store: _PG) -> None:
    from contextlib import asynccontextmanager

    from server.core.schema import pg_migrate

    async def migrate() -> None:
        store.migrated = True

    @asynccontextmanager
    async def transaction() -> Any:
        yield store

    monkeypatch.setattr(pg_migrate, "migrate", migrate)
    monkeypatch.setattr(pg, "fetchval", store.fetchval)
    monkeypatch.setattr(pg, "fetchrow", store.fetchrow)
    monkeypatch.setattr(pg, "transaction", transaction)


_RECORD = {"authority": "clickhouse", "epoch": 4, "deployment_id": "d1"}


@pytest.mark.asyncio
async def test_an_empty_postgres_is_bound_to_the_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _PG(None, tables=False, memory=False)
    _bound(monkeypatch, store)
    await mover.bind_postgres(_RECORD)
    assert store.migrated and store.inserted == [(4, "d1")]


@pytest.mark.asyncio
async def test_the_movers_own_copy_is_taken_up_again(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _PG({"authority": "migrating", "deployment_id": "d1"}, tables=True, memory=True)
    _bound(monkeypatch, store)
    await mover.bind_postgres(_RECORD)
    assert store.inserted == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("held", "memory", "reason"),
    [
        ({"authority": "migrating", "deployment_id": "d2"}, False, "not this mover's copy"),
        ({"authority": "postgres", "deployment_id": "d1"}, False, "records postgres"),
        (None, True, "holds memory and records no authority"),
    ],
)
async def test_a_postgres_another_deployment_holds_is_refused_before_it_is_migrated(
    monkeypatch: pytest.MonkeyPatch, held: Any, memory: bool, reason: str
) -> None:
    store = _PG(held, tables=True, memory=memory)
    _bound(monkeypatch, store)
    with pytest.raises(mover.Refused, match=reason):
        await mover.bind_postgres(_RECORD)
    assert not store.migrated and store.inserted == []


# ---- status and the command -------------------------------------------------------------


@pytest.mark.asyncio
async def test_status_refuses_before_any_pre_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fetchval(sql: str, *args: Any) -> Any:
        return False

    monkeypatch.setattr(pg, "fetchval", fetchval)
    with pytest.raises(mover.Refused, match="no pre-copy pass has run"):
        await mover.status(None, 1)


@pytest.mark.asyncio
async def test_status_counts_the_changed_scopes_rows_and_predicts_from_the_copy_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fetchval(sql: str, *args: Any) -> Any:
        return True

    async def fingerprints(ch: Any, threads: int, pin: Any) -> dict[str, mover.Pass]:
        return {
            "memory": mover.Pass(changed={("o", "a")}, rows={("o", "a"): 40, ("o", "quiet"): 9000}),
            "memory_versions": mover.Pass(changed=set(), rows={("o", "a"): 60}),
        }

    async def last_rate(ch: Any) -> float:
        return 50.0

    monkeypatch.setattr(pg, "fetchval", fetchval)
    monkeypatch.setattr(mover, "fingerprints", fingerprints)
    monkeypatch.setattr(mover, "last_rate", last_rate)
    state = await mover.status(None, 1)
    assert state.rows == 100 and state.changed == {"memory": 1, "memory_versions": 0}
    assert state.predicted_seconds == pytest.approx(state.fingerprint_seconds + 2.0)


@pytest.mark.asyncio
async def test_the_last_rate_is_rows_per_second_of_copying() -> None:
    assert await mover.last_rate(_OneCH({"rows": "600", "copy_ms": "2000"})) == 300.0
    assert await mover.last_rate(_OneCH(None)) is None


def _run(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser()
    authority_migrate.add_parser(parser.add_subparsers(dest="cmd"))
    args = parser.parse_args(argv)
    return int(args.func(args))


def test_the_command_refuses_bad_arguments_before_connecting(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_connect(*_: Any, **__: Any) -> int:
        raise AssertionError("connected")

    monkeypatch.setattr(authority_migrate, "run_connected", no_connect)
    assert _run(["authority", "migrate", "--status", "--threads", "0"]) == 2
    assert _run(["authority", "migrate", "--precopy", "--loom-user", "u"]) == 2
    assert "--next-user, --pg-capacity-gb" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_the_command_closes_its_postgres_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    closed: list[bool] = []

    async def close_pool() -> None:
        closed.append(True)

    async def work() -> int:
        raise mover.Refused("no")

    monkeypatch.setattr(pg, "close_pool", close_pool)
    with pytest.raises(mover.Refused):
        await authority_migrate._closing_pg(work())
    assert closed == [True]
