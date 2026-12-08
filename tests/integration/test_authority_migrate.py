"""`loom authority migrate --precopy` against a real ClickHouse and Postgres: memory
written through the ClickHouse-authority write path is copied into an empty Postgres,
and Loom's own reads over the copy, under the Postgres authority, answer what they
answered over ClickHouse. A second pass copies only what changed, a lightweight UPDATE
counts as a change, and a redaction reaches the copy.

The test owns its ClickHouse database pair and its Postgres database: a pass reads the
whole deployment and binds the Postgres it fills to it."""

from __future__ import annotations

import contextlib
import os
import sys
import uuid
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest

from server.cli import authority_mover as mover
from server.core import authority_copy, pg, pg_profile
from server.core import ch as ch_core
from server.memory.api.models_crud import (
    MemoryDeleteInput,
    MemoryGetInput,
    MemoryRedactInput,
    MemorySetInput,
)
from server.memory.api.models_temporal import MemoryHistoryInput
from server.memory.app.curation import handle_memory_history, handle_memory_redact
from server.memory.app.handlers import handle_memory_delete, handle_memory_get
from server.memory.app.write import handle_memory_set
from server.settings import settings
from tests.integration._pg_database import create_database, drop_database
from tests.integration._resources import ch_client_from_env, unique_org

AGENT = "mover-agent"
NAMESPACES = ("mover-a", "mover-b")


@pytest.fixture(scope="module")
def clickhouse_databases() -> Iterator[tuple[str, str]]:
    """A migrated ClickHouse database pair of this module's own."""
    from server.core.schema import migrate

    for name in ("LOOM_PG_DSN", "LOOM_CH_HOST"):
        os.environ.get(name) or pytest.skip(f"{name} not set")
    suffix = uuid.uuid4().hex
    names = (f"loom_it_mover_{suffix}", f"loom_it_movert_{suffix}")
    admin = ch_client_from_env(database="")
    created: list[str] = []
    try:
        for name in names:
            admin.command(f"CREATE DATABASE {name}")
            created.append(name)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(settings, "ch_database", names[0])
            patch.setattr(settings, "ch_telemetry_database", names[1])
            normal_client = migrate.client
            bootstrap = normal_client()
            patch.setattr(
                migrate, "client", lambda **kwargs: normal_client(**kwargs) if kwargs else bootstrap
            )
            try:
                assert migrate.main([]) == 0
            finally:
                bootstrap.close()
        yield names
    finally:
        for name in reversed(created):
            with contextlib.suppress(Exception):
                admin.command(f"DROP DATABASE {name} SYNC")
        admin.close()


@pytest.fixture
async def stores(
    monkeypatch: pytest.MonkeyPatch, clickhouse_databases: tuple[str, str]
) -> AsyncIterator[Any]:
    """A ClickHouse-authority deployment on the module's databases, and an empty
    Postgres for its copy; yields the connected ClickHouse client."""
    admin_dsn = os.environ["LOOM_PG_DSN"]
    name, dsn = await create_database(admin_dsn)
    for setting, value in {
        "storage_authority": "clickhouse",
        "boot_migrate": True,
        "pg_dsn": dsn,
        "ch_cluster": "",
        "ch_database": clickhouse_databases[0],
        "ch_telemetry_database": clickhouse_databases[1],
        "retention_memory_days": 0,
        "retention_memory_embeddings_days": 0,
        "retention_documents_days": 0,
    }.items():
        monkeypatch.setattr(settings, setting, value)
    await pg.close_pool()
    ch = ch_core.CHClient()
    monkeypatch.setattr(ch_core, "_ch", ch)
    await ch.connect()
    try:
        await pg_profile.require_authority(ch)
        yield ch
    finally:
        await pg.close_pool()
        await ch.disconnect()
        if sys.exception() is None:
            await drop_database(admin_dsn, name)
        else:
            with contextlib.suppress(Exception):
                await drop_database(admin_dsn, name)


async def _pass(ch: Any) -> mover.Report:
    recorded = await mover.ch_record(ch)
    await mover.bind_postgres(recorded)
    await authority_copy.mark(ch, str(recorded["deployment_id"]))
    return await mover.precopy(ch, threads=2)


def _set(org: str, ns: str, key: str, value: Any, **more: Any) -> MemorySetInput:
    return MemorySetInput(org=org, namespace=ns, agent=AGENT, memory_key=key, value=value, **more)


async def _write(org: str) -> dict[str, Any]:
    """Sets, revisions, a delete and a conflicting write in each namespace: the keys
    written, and one revised key's first version for a redaction."""
    first: dict[str, Any] = {}
    for ns in NAMESPACES:
        for i in range(6):
            out = await handle_memory_set(_set(org, ns, f"k{i}", f"fact {i} in {ns}"))
            first.setdefault(ns, out)
        await handle_memory_set(_set(org, ns, "k0", {"revised": True, "in": ns}))
        await handle_memory_set(_set(org, ns, "k1", f"fact one revised in {ns}", tags=["t"]))
        await handle_memory_delete(
            MemoryDeleteInput(org=org, namespace=ns, agent=AGENT, memory_key="k2")
        )
    return first


def _plain(out: Any) -> dict[str, Any]:
    """A read's answer without what a read itself changes or times."""
    data: dict[str, Any] = out.model_dump(mode="json")
    for volatile in ("recall_count", "last_recalled_at", "served_count", "last_served_at"):
        data.pop(volatile, None)
    return data


async def _reads(org: str) -> dict[tuple[str, str], Any]:
    """Every key's `memory.get` and `memory.history` answer."""
    out: dict[tuple[str, str], Any] = {}
    for ns in NAMESPACES:
        for i in range(6):
            key = f"k{i}"
            got = await handle_memory_get(
                MemoryGetInput(org=org, namespace=ns, agent=AGENT, memory_key=key)
            )
            history = await handle_memory_history(
                MemoryHistoryInput(org=org, namespace=ns, agent=AGENT, memory_key=key)
            )
            out[(ns, key)] = (_plain(got), _plain(history))
    return out


async def _over_the_copy(monkeypatch: pytest.MonkeyPatch, org: str) -> dict[Any, Any]:
    """`_reads` under the Postgres authority, reading the copy."""
    with monkeypatch.context() as patch:
        patch.setattr(settings, "storage_authority", "postgres")
        return await _reads(org)


async def _copy_rows(org: str) -> dict[str, int]:
    out = {}
    for table in ("memory_current", "memory_revisions"):
        out[table] = int(
            await pg.fetchval(f"SELECT count(*) FROM loom.{table} WHERE org = $1", org)
        )
    return out


@pytest.mark.asyncio
async def test_a_precopy_serves_what_clickhouse_served(
    stores: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a copied head or revision differs from ClickHouse's in any field a
    read answers, or when a pass copies a scope nothing changed in."""
    org = unique_org("mover")
    await _write(org)
    over_clickhouse = await _reads(org)

    await _pass(stores)
    assert await _over_the_copy(monkeypatch, org) == over_clickhouse

    again = await _pass(stores)
    assert again.scopes == 0, "a pass recopied scopes nothing changed in"

    await handle_memory_set(_set(org, NAMESPACES[0], "k3", "fact three revised"))
    changed = await _pass(stores)
    assert changed.scopes == 1
    assert await _over_the_copy(monkeypatch, org) == await _reads(org)


@pytest.mark.asyncio
async def test_a_lightweight_update_is_a_change_the_next_pass_copies(
    stores: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a pass skips a partition whose only change is a patch part, which
    leaves the data partition's part set as it was."""
    org = unique_org("mover-patch")
    await _write(org)
    await _pass(stores)
    await stores.execute(
        "UPDATE loom.memory SET pinned = 1 WHERE org = {org:String} "
        "AND namespace = {ns:String} AND memory_key = 'k4'",
        params={"org": org, "ns": NAMESPACES[1]},
    )
    report = await _pass(stores)
    assert report.scopes == 1
    pinned = await pg.fetchval(
        "SELECT row->>'pinned' FROM loom.memory_current "
        "WHERE org = $1 AND namespace = $2 AND memory_key = 'k4'",
        org,
        NAMESPACES[1],
    )
    assert pinned in ("1", "true")


@pytest.mark.asyncio
async def test_a_redaction_reaches_the_copy_and_the_next_pass_copies_it_again(
    stores: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a redaction under the ClickHouse authority leaves the redacted text in
    the copy, or when the next pass does not copy the namespace again."""
    org = unique_org("mover-redact")
    first = await _write(org)
    await _pass(stores)
    ns = NAMESPACES[0]
    redacted = first[ns]
    await handle_memory_redact(
        MemoryRedactInput(
            org=org,
            memory_id=redacted.memory_id,
            version=redacted.version,
            reason="leaked",
        )
    )
    rows = await _copy_rows(org)
    held = int(
        await pg.fetchval(
            "SELECT count(*) FROM loom.memory_current WHERE org = $1 AND namespace = $2",
            org,
            ns,
        )
    )
    assert held == 0, "the redaction left the namespace's heads in the copy"
    assert rows["memory_current"] > 0, "the redaction removed another namespace"

    report = await _pass(stores)
    assert report.scopes == 1
    assert await _over_the_copy(monkeypatch, org) == await _reads(org)


@pytest.mark.asyncio
async def test_a_users_erasure_step_removes_their_namespaces_from_the_copy(
    stores: Any,
) -> None:
    """Fails when the erasure saga's copy step leaves a row of the erased user."""
    from server.erasure.app import saga_steps

    org = unique_org("mover-erase")
    user = "erased-user"
    for ns in NAMESPACES:
        await handle_memory_set(_set(org, ns, "kept", "another user's fact"))
    await handle_memory_set(_set(org, NAMESPACES[1], "theirs", "their fact", user_id=user))
    await _pass(stores)
    assert await saga_steps._step_forget_copy_by_user(org, user) > 0
    left = await pg.fetchval(
        "SELECT count(*) FROM loom.memory_revisions WHERE org = $1 AND user_id = $2", org, user
    )
    assert left == 0
    kept = await pg.fetchval(
        "SELECT count(*) FROM loom.memory_current WHERE org = $1 AND namespace = $2",
        org,
        NAMESPACES[0],
    )
    assert kept == 1, "the erasure removed a namespace the user holds nothing in"
    assert (await authority_copy.residue(org, "user_id", user)) == dict.fromkeys(
        authority_copy.residue_tables(), 0
    )


@pytest.mark.asyncio
async def test_an_erased_head_is_left_out_of_the_copy(stores: Any) -> None:
    """Fails when a pass refuses, or copies, a head a ClickHouse-authority erasure
    tombstoned in place and whose own version it deleted while an older one stays (a
    summary quoting the user keeps those)."""
    from server.erasure.store import steps_memory

    org = unique_org("mover-erased")
    ns, user = NAMESPACES[0], "erased-user"
    await handle_memory_set(_set(org, ns, "theirs", "their first fact", user_id=user))
    head = await handle_memory_set(_set(org, ns, "theirs", "their second fact", user_id=user))
    await handle_memory_set(_set(org, ns, "kept", "another user's fact"))
    await steps_memory.tombstone_memory_by_user(org, user, ch=stores)
    await stores.execute(
        "ALTER TABLE loom.memory_versions DELETE WHERE org = {org:String} "
        "AND user_id = {user:String} AND version = {v:UInt64} SETTINGS mutations_sync = 2",
        params={"org": org, "user": user, "v": int(head.version)},
    )
    await _pass(stores)
    heads = await pg.fetch(
        "SELECT memory_key FROM loom.memory_current WHERE org = $1 ORDER BY memory_key", org
    )
    assert [r["memory_key"] for r in heads] == ["kept"]
    older = await pg.fetchval(
        "SELECT count(*) FROM loom.memory_revisions WHERE org = $1 AND user_id = $2", org, user
    )
    assert older == 1
