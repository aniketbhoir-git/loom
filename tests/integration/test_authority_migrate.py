"""`loom authority migrate --precopy` against a real ClickHouse and Postgres: memory
written through the ClickHouse-authority write path is copied into an empty Postgres;
`memory.get` over the copy, under the Postgres authority, answers what it answered over
ClickHouse, and the copied revisions equal ClickHouse's history field by field. A
second pass copies only what changed, a lightweight UPDATE counts as a change, an
erasure and a redaction reach the copy, and verification catches each wrong copy.

The test owns its ClickHouse database pair and its Postgres database: a pass reads the
whole deployment and binds the Postgres it fills to it."""

from __future__ import annotations

import contextlib
import os
import sys
import uuid
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime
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
from server.memory.app.curation import handle_memory_redact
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
    """Every key's `memory.get` answer. `memory.history` reads ClickHouse's history under
    either authority, so the revisions are compared field by field instead
    (`_revisions_match`)."""
    out: dict[tuple[str, str], Any] = {}
    for ns in NAMESPACES:
        for i in range(6):
            got = await handle_memory_get(
                MemoryGetInput(org=org, namespace=ns, agent=AGENT, memory_key=f"k{i}")
            )
            out[(ns, f"k{i}")] = _plain(got)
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


_REVISION_FIELDS = (
    "namespace, memory_id, version, content_sha256, status, redacted_at, actor, "
    "source_class, agent, user_id, session_id, memory_key"
)


def _hash_text(value: Any) -> str:
    """A `FixedString(64)` hash as the driver answers it, as text."""
    text = value.decode() if isinstance(value, bytes) else str(value)
    return text.rstrip("\x00")


def _instant(value: Any) -> Any:
    """A time as a UTC instant to the second: the copy's `redacted_at` is ISO text."""
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if isinstance(value, datetime):
        return (value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)).replace(
            microsecond=0
        )
    return value


async def _revisions_match(ch: Any, org: str) -> list[tuple[Any, ...]]:
    """The org's revisions in the copy, which must equal ClickHouse's `memory_versions
    FINAL` field by field; returns them."""
    clickhouse = sorted(
        (
            r["namespace"],
            str(r["memory_id"]),
            int(r["version"]),
            _hash_text(r["content_sha256"]),
            str(r["status"]),
            _instant(r["redacted_at"]),
            *(r[c] for c in ("actor", "source_class", "agent", "user_id", "session_id")),
            r["memory_key"],
        )
        for r in await ch.query_all(
            f"SELECT {_REVISION_FIELDS} FROM loom.memory_versions FINAL WHERE org = {{org:String}}",
            params={"org": org},
        )
    )
    copy = sorted(
        (
            r["namespace"],
            str(r["memory_id"]),
            int(r["version"]),
            r["content_sha256"],
            r["status"],
            _instant(r["redacted_at"]),
            *(r[c] for c in ("actor", "source_class", "agent", "user_id", "session_id")),
            r["memory_key"],
        )
        for r in await pg.fetch(
            f"SELECT {_REVISION_FIELDS} FROM loom.memory_revisions WHERE org = $1", org
        )
    )
    assert copy == clickhouse
    return copy


async def _heads(org: str) -> list[tuple[Any, ...]]:
    rows = await pg.fetch(
        "SELECT namespace, memory_key, version, seq, content_sha256 FROM loom.memory_current "
        "WHERE org = $1 ORDER BY namespace, memory_key",
        org,
    )
    return [tuple(r) for r in rows]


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
    await _revisions_match(stores, org)

    again = await _pass(stores)
    assert again.scopes == 0, "a pass recopied scopes nothing changed in"
    # Every partition read is recorded at its part set, so the next pass skips it.
    unsettled = await pg.fetchval(
        "SELECT count(*) FROM loom.authority_mover_scopes WHERE parts = ''"
    )
    assert unsettled == 0

    await handle_memory_set(_set(org, NAMESPACES[0], "k3", "fact three revised"))
    changed = await _pass(stores)
    assert changed.scopes == 1
    assert await _over_the_copy(monkeypatch, org) == await _reads(org)
    await _revisions_match(stores, org)


@pytest.mark.asyncio
async def test_a_pass_over_unchanged_partitions_reads_none_of_them(
    stores: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a pass recomputes the fingerprints of a partition whose part set did
    not change since the pass that read it."""
    org = unique_org("mover-skip")
    await _write(org)
    await _pass(stores)
    read: list[str] = []
    real = mover._partition_fingerprints

    async def counted(ch: Any, table: str, partition: str, *rest: Any) -> Any:
        read.append(partition)
        return await real(ch, table, partition, *rest)

    monkeypatch.setattr(mover, "_partition_fingerprints", counted)
    await _pass(stores)
    assert read == []


@pytest.mark.asyncio
async def test_a_partition_the_scope_left_leaves_no_mover_row(stores: Any) -> None:
    """Fails when the empty pending row of a partition the scope no longer holds rows in
    survives verification, which counts the scope as changed on every pass."""
    org = unique_org("mover-left")
    await _write(org)
    await _pass(stores)
    await pg.execute(
        "INSERT INTO loom.authority_mover_scopes "
        "(org, namespace, source_table, partition_id, fingerprint, parts) "
        "VALUES ($1, $2, 'memory', '190001', 'f1:1:1:1', 'gone')",
        org,
        NAMESPACES[0],
    )
    assert (await _pass(stores)).scopes == 1
    left = await pg.fetch(
        "SELECT partition_id, fingerprint FROM loom.authority_mover_scopes "
        "WHERE org = $1 AND (partition_id = '190001' OR NOT fingerprint LIKE 'f1:%')",
        org,
    )
    assert left == []
    assert (await _pass(stores)).scopes == 0


@pytest.mark.asyncio
async def test_a_live_head_read_without_its_revision_refuses_and_keeps_the_copy(
    stores: Any,
) -> None:
    """Fails when a copy that read a live head and not its revision commits: the head
    is dropped, and its count with it, so verification cannot see the loss."""
    org = unique_org("mover-torn")
    await _write(org)
    await _pass(stores)
    before = await _heads(org)
    head = await handle_memory_set(_set(org, NAMESPACES[0], "k5", "fact five revised"))
    await stores.execute(
        "ALTER TABLE loom.memory_versions DELETE WHERE org = {org:String} "
        "AND version = {v:UInt64} SETTINGS mutations_sync = 2",
        params={"org": org, "v": int(head.version)},
    )
    try:
        with pytest.raises(mover.Refused, match="heads read without their revision"):
            await _pass(stores)
        assert await _heads(org) == before
    finally:
        # A later write gives the head its revision again: the other cases' passes read
        # this database too.
        await handle_memory_set(_set(org, NAMESPACES[0], "k5", "fact five again"))


@pytest.mark.asyncio
async def test_verification_names_each_way_a_copy_can_be_wrong(stores: Any) -> None:
    """Fails when `verify_scope` passes a copy whose rows hash differently, whose
    revisions are misnumbered, whose head points at no revision, or that owes a
    delivery."""
    org = unique_org("mover-verify")
    await _write(org)
    await _pass(stores)
    scope = (org, NAMESPACES[0])
    pin = mover.ServerPin()
    tampers = {
        "hashes differ": "UPDATE loom.memory_revisions SET status = 'superseded' "
        "WHERE org = $1 AND namespace = $2 AND seq = 1",
        "numbered out of seq order": "UPDATE loom.memory_revisions SET seq = seq + 1000 "
        "WHERE org = $1 AND namespace = $2 AND seq = 1",
        "point at no revision": "UPDATE loom.memory_current SET seq = 999999 "
        "WHERE org = $1 AND namespace = $2 AND memory_key = 'k3'",
        "a delivery is owed": "INSERT INTO loom.memory_deliveries "
        "(org, namespace, seq, targets, lease_until) VALUES ($1, $2, 1, 1, now())",
    }
    for problem, tamper in tampers.items():
        copied = await mover.copy_scope(stores, scope, {}, 2, pin)
        assert await mover.verify_scope(scope, copied) == []
        await pg.execute(tamper, *scope)
        problems = await mover.verify_scope(scope, copied)
        assert any(problem in p for p in problems), (problem, problems)
        await pg.execute("DELETE FROM loom.memory_deliveries WHERE org = $1", org)


@pytest.mark.asyncio
async def test_a_second_pass_refuses_while_one_runs(stores: Any) -> None:
    await _pass(stores)
    async with pg.connection() as other:
        assert await other.fetchval("SELECT pg_try_advisory_lock($1)", mover._PASS_LOCK)
        try:
            with pytest.raises(mover.Refused, match="another `loom authority migrate` pass"):
                await mover.precopy(stores, threads=2)
        finally:
            await other.execute("SELECT pg_advisory_unlock($1)", mover._PASS_LOCK)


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
    revisions = await _revisions_match(stores, org)
    scrubbed = [
        r for r in revisions if r[1] == str(redacted.memory_id) and r[2] == int(redacted.version)
    ]
    assert len(scrubbed) == 1 and scrubbed[0][5] is not None, "the copy lost the redaction"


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
    # The census counts the copy, and finds the user gone from it.
    from server.erasure.store import census

    spellings = await saga_steps.census_spellings(org, "user_id", user)
    counted = await census.residue_census(org, "user_id", user, ch=stores, spellings=spellings)
    assert {k: counted[k] for k in authority_copy.residue_tables()} == dict.fromkeys(
        authority_copy.residue_tables(), 0
    )
    evidence, errors = await census.evidence_census(
        org, "user_id", user, ch=stores, spellings=spellings
    )
    assert not errors
    assert {k: evidence[k] for k in authority_copy.residue_tables()} == dict.fromkeys(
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
