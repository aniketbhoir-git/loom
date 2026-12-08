"""An erasure or a redaction under the ClickHouse authority reaches a `loom authority
migrate` pre-copy (`server/core/authority_copy.py`): the marker says whether one exists,
the removal deletes the namespaces' rows from every table the copy fills and marks them
to be copied again under the per-org lock a copy holds, a process without the copy's
Postgres fails the step, and a census residue in the copy reopens the step."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import pytest

from server.core import authority_copy, pg
from server.erasure.app import saga_steps
from server.erasure.store import census
from server.settings import settings


class _Conn:
    def __init__(self, namespaces: list[str] | None = None) -> None:
        self.statements: list[tuple[str, tuple[Any, ...]]] = []
        self.namespaces = namespaces or []

    async def execute(self, sql: str, *args: Any) -> str:
        self.statements.append((sql, args))
        return "DELETE 2" if sql.startswith("DELETE") else "UPDATE 1"

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, str]]:
        self.statements.append((sql, args))
        return [{"namespace": n} for n in self.namespaces]

    async def fetchval(self, sql: str, *args: Any) -> int:
        self.statements.append((sql, args))
        return 0

    @asynccontextmanager
    async def transaction(self) -> Any:
        yield


def _dedicated(monkeypatch: pytest.MonkeyPatch, conn: _Conn) -> None:
    @asynccontextmanager
    async def dedicated(**_: Any) -> Any:
        yield conn

    monkeypatch.setattr(pg, "dedicated", dedicated)
    monkeypatch.setattr(settings, "pg_dsn", "postgres://copy")


@pytest.mark.asyncio
async def test_a_removal_deletes_the_namespaces_from_every_copied_table_under_the_org_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = _Conn()
    _dedicated(monkeypatch, conn)
    assert await authority_copy.forget("o", ["b", "a", "a"]) == 2 * len(
        authority_copy.FORGOTTEN_TABLES
    )
    sql = [s for s, _ in conn.statements]
    assert sql[0].startswith("SELECT pg_advisory_xact_lock")
    assert conn.statements[0][1] == (authority_copy.ORG_LOCK, "o")
    deleted = [s.split()[2] for s in sql if s.startswith("DELETE")]
    assert deleted == [f"loom.{t}" for t in authority_copy.FORGOTTEN_TABLES]
    assert all(args == ("o", ["a", "b"]) for s, args in conn.statements if s.startswith("DELETE"))
    marked = conn.statements[-1]
    assert "authority_mover_scopes SET fingerprint = $3, parts = ''" in marked[0]
    assert marked[1] == ("o", ["a", "b"], authority_copy.FORGOTTEN)


@pytest.mark.asyncio
async def test_a_users_removal_takes_every_namespace_the_copy_holds_them_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = _Conn(namespaces=["n1", "n2"])
    _dedicated(monkeypatch, conn)
    await authority_copy.forget_user("o", "u")
    union = conn.statements[0][0]
    assert all(
        f"FROM loom.{t} WHERE org = $1 AND user_id = $2" in union
        for t in authority_copy.FORGOTTEN_TABLES
    )
    assert conn.statements[-1][1] == ("o", ["n1", "n2"], authority_copy.FORGOTTEN)


@pytest.mark.asyncio
async def test_a_process_without_the_copys_postgres_fails_the_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "pg_dsn", "")
    with pytest.raises(RuntimeError, match="set LOOM_PG_DSN"):
        await authority_copy.forget("o", ["n"])


class _MarkerCH:
    def __init__(self, n: int) -> None:
        self.n = n

    async def query_one(self, sql: str, params: Any = None) -> dict[str, int]:
        assert "loom.authority_copy" in sql
        return {"n": self.n}


@pytest.mark.asyncio
@pytest.mark.authority_copy
async def test_the_marker_counts_only_under_the_clickhouse_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "storage_authority", "clickhouse")
    assert await authority_copy.held(_MarkerCH(1)) is True
    assert await authority_copy.held(_MarkerCH(0)) is False
    monkeypatch.setattr(settings, "storage_authority", "postgres")
    assert await authority_copy.held(_MarkerCH(1)) is False


@pytest.mark.asyncio
async def test_the_saga_steps_do_nothing_without_a_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    async def forget(*_: Any) -> int:
        raise AssertionError("reached the copy")

    monkeypatch.setattr(authority_copy, "forget", forget)
    monkeypatch.setattr(authority_copy, "forget_user", forget)
    assert await saga_steps._step_forget_copy_by_ns("o", ["n"]) == 0
    assert await saga_steps._step_forget_copy_by_user("o", "u") == 0


@pytest.mark.asyncio
async def test_the_saga_steps_reach_the_copy_while_it_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []

    async def held(ch: Any = None) -> bool:
        return True

    async def forget(org: str, namespaces: Any) -> int:
        calls.append((org, namespaces))
        return 3

    async def forget_user(org: str, user_id: str) -> int:
        calls.append((org, user_id))
        return 4

    monkeypatch.setattr(authority_copy, "held", held)
    monkeypatch.setattr(authority_copy, "forget", forget)
    monkeypatch.setattr(authority_copy, "forget_user", forget_user)
    assert await saga_steps._step_forget_copy_by_ns("o", "n") == 3
    assert await saga_steps._step_forget_copy_by_user("o", "u") == 4
    assert calls == [("o", ["n"]), ("o", "u")]


def test_the_steps_run_after_every_clickhouse_step_of_both_sagas() -> None:
    for steps in (saga_steps.USER_STEPS, saga_steps.NAMESPACE_STEPS):
        names = [name for name, _ in steps]
        assert "authority_copy.forget" in names
        later = names[names.index("authority_copy.forget") + 1 :]
        assert not {"memory.tombstone", "memory_versions.delete", "documents.tombstone"} & set(
            later
        )


def test_a_residue_in_the_copy_reopens_its_step() -> None:
    residue = {"copy:loom.memory_current": 2, "loom.memory": 0}
    assert census.steps_to_reopen(residue, "user_id") == {"authority_copy.forget"}
    assert census.steps_to_reopen({"copy:loom.memory_current": 0}, "user_id") == set()


@pytest.mark.asyncio
async def test_the_residue_counts_the_copy_only_while_it_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert await authority_copy.residue("o", "user_id", "u") == {}

    async def held(ch: Any = None) -> bool:
        return True

    conn = _Conn()
    _dedicated(monkeypatch, conn)
    monkeypatch.setattr(authority_copy, "held", held)
    out = await authority_copy.residue("o", "namespace", ["n"])
    assert out == dict.fromkeys(authority_copy.residue_tables(), 0)
    assert all(args == ("o", ["n"]) for _, args in conn.statements)
