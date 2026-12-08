"""`loom authority migrate`'s pre-copy (docs/architecture/authority-migration.md): every
Postgres table has a class, a ClickHouse row converts to the row a commit stores, the
copy and its read-back hash alike, and a fingerprint pass reads again exactly the
partitions whose part set or fingerprint form changed."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import pytest

from server.cli import authority_mover as mover
from server.core import authority_copy, pg
from server.core.paths import PG_MIGRATIONS_DIR
from server.memory.store import pg_memory
from server.memory.store.rows import MEMORY_PERSISTED_COLS, build_first_version_row

NOW = datetime(2030, 1, 2, 3, 4, 5)


def test_every_postgres_table_has_a_class() -> None:
    created = {
        m.group(1)
        for path in sorted(PG_MIGRATIONS_DIR.glob("*.sql"))
        for m in re.finditer(r"CREATE TABLE IF NOT EXISTS loom\.(\w+)", path.read_text())
    }
    assert created == set(authority_copy.TABLE_CLASSES)


def _ch_row(**over: Any) -> dict[str, Any]:
    """A `loom.memory` row as a raw ClickHouse read returns it: the hash as padded
    bytes, the id as a UUID and `value_json` as a parsed object."""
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
        },
        now=NOW,
    )
    row.update(over)
    row["memory_id"] = UUID(str(row["memory_id"]))
    row["content_sha256"] = str(row["content_sha256"]).encode().ljust(64, b"\x00")
    row["value_json"] = {"x": 1}
    return {c: row.get(c) for c in MEMORY_PERSISTED_COLS}


def test_a_clickhouse_row_converts_to_the_stored_row() -> None:
    stored = mover.stored_row(_ch_row())
    assert stored == pg_memory.sparse_row(pg_memory.encode_row(stored | {}))
    assert stored["content_sha256"] == "ab" * 32
    assert stored["value_json"] == '{"x": 1}'
    assert isinstance(stored["memory_id"], str)
    conflicted = mover.stored_row(_ch_row(conflict_with=[UUID(int=7)]))
    assert conflicted["conflict_with"] == [str(UUID(int=7))]
    short = mover.stored_row(_ch_row(content_sha256="abc", value="plain text"))
    assert short["content_sha256"] == "abc"
    assert short["value_json"] == "{}"


def test_a_row_lacking_a_column_is_refused() -> None:
    row = _ch_row()
    del row["actor"]
    with pytest.raises(RuntimeError, match="actor"):
        mover.stored_row(row)


def test_a_revision_keeps_only_a_profile_payload_and_always_its_metadata() -> None:
    fact = mover.revision(mover.stored_row(_ch_row()), 7)
    assert fact["row"] is None
    assert (fact["seq"], fact["agent"], fact["memory_key"], fact["status"]) == (
        7,
        "a",
        "k",
        "active",
    )
    assert fact["committed_at"] == datetime(2030, 3, 17, 17, 46, 40, 123456, tzinfo=UTC)
    assert fact["audit"] == {"migrated": True}
    assert set(fact) == set(mover.REVISION_COLUMNS)
    profile = mover.revision(mover.stored_row(_ch_row(agent="-", memory_type="profile")), 1)
    assert profile["row"] is not None and profile["row"]["memory_type"] == "profile"


def test_the_copy_and_its_read_back_hash_alike() -> None:
    """Postgres reads a timestamptz back aware and a uuid as a UUID; the copy built them
    naive-or-aware and as text."""
    stored = mover.stored_row(_ch_row())
    built = mover.revision(stored, 1)
    read_back = dict(built) | {
        "memory_id": UUID(built["memory_id"]),
        "committed_at": built["committed_at"].astimezone(UTC),
    }
    assert mover.digest(built) == mover.digest(read_back)
    assert mover.digest(built) != mover.digest(built | {"status": "deleted"})
    assert mover.digest(mover.head(stored)) != mover.digest(
        mover.head(mover.stored_row(_ch_row(redacted_at=NOW)))
    )


def test_the_fingerprint_hashes_one_tuple() -> None:
    """cityHash64 of a NULL argument is NULL, which `sum` skips: hashing the columns as
    separate arguments would make every row with a NULL column invisible to it."""
    import inspect

    source = inspect.getsource(mover._partition_fingerprints)
    assert "cityHash64(tuple(" in source
    for col in ("tombstoned_at", "redacted_at", "value_len", "content_sha256", "version"):
        assert col in mover._SMALL


class _CH:
    def __init__(self, parts: dict[str, str], scopes: dict[str, dict[tuple[str, str], int]]):
        self.parts, self.scopes = parts, scopes
        self.read: list[str] = []

    async def query_all(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "system.parts" in sql:
            return [{"partition_id": p, "parts": s} for p, s in self.parts.items()]
        self.read.append(params["p"])
        return [
            {"org": o, "namespace": n, "n": f, "u": 1, "h": 2}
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
    out = await mover.fingerprint_pass(ch, "memory", threads=1)
    assert sorted(ch.read) == ["p2", "p3", "p5", "p6"]
    assert out.changed == {("o", "written"), ("o", "gone"), ("o", "old-form"), ("o", "fresh")}
    assert out.parts["p4"] == "" and out.scopes["p4"] == {}
    recorded = mover._recorded_for(("o", "gone"), {"memory": out})
    assert recorded[("memory", "p4")] == ("", "")
    # Rows count every partition: as recorded where skipped, as read where recomputed.
    assert out.rows[("o", "same")] == 3 and out.rows[("o", "written")] == 4
    assert ("o", "gone") not in out.rows


class _GrantsCH:
    def __init__(self, grants: list[tuple[str, str | None]], role_grants: int = 0) -> None:
        self.grants, self.role_grants = grants, role_grants

    async def query_one(self, sql: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if "currentUser" in sql:
            return {"u": "loom_mover"}
        if "system.users" in sql:
            return {"storage": "local_directory"}
        return {"n": self.role_grants}

    async def query_all(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"access_type": a, "database": d, "own": d == "loom"} for a, d in self.grants]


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
    ("grants", "role_grants", "reason"),
    [
        ([("INSERT", "loom"), ("ROLE ADMIN", None)], 0, "manage access"),
        ([("ALL", None)], 0, "manage access"),
        ([("INSERT", "other")], 0, "no INSERT directly"),
        ([("INSERT", "loom")], 1, "through a role"),
    ],
)
async def test_a_user_a_revoke_cannot_fence_is_refused(
    grants: list[tuple[str, str | None]], role_grants: int, reason: str
) -> None:
    with pytest.raises(mover.Refused, match=reason):
        await mover.check_fenceable(_GrantsCH(grants, role_grants), "loom_app")
