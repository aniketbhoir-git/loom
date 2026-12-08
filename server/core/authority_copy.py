"""The Postgres copy `loom authority migrate --precopy` keeps of a ClickHouse-authority
deployment's memory (docs/architecture/authority-migration.md), as the rest of Loom
sees it: which Postgres tables the copy holds, the ClickHouse marker that says a copy
exists, and the removal an erasure or a redaction makes from it.

While the marker is set, an erasure and a redaction under the ClickHouse authority also
delete what they erase from the copy, whole namespaces at a time, and mark those
namespaces for the next pass to copy again. A process that cannot reach the copy's
Postgres fails that step, to be retried. Under the Postgres authority the copy is the
authority, and the marker means nothing."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any

from clickhouse_connect.driver.exceptions import DatabaseError

from server.core import pg
from server.core.ch_errors import error_code
from server.settings import settings

# Every table the Postgres migrations create, by what the mover does with it
# (docs/architecture/authority-migration.md, "Table classification").
# `tests/unit/test_authority_mover.py` fails on a table this omits.
TABLE_CLASSES: Mapping[str, str] = {
    "authority": "mover record",
    "scope_generations": "derived at the switch",
    "memory_current": "copied, scope unit",
    "memory_revisions": "copied, scope unit",
    "memory_deliveries": "empty by design",
    "idempotency": "copied in the window",
    "idempotency_fences": "empty by design",
    "erased_memories": "empty by design",
    "erasure_ledger": "copied in the window, org unit",
    "audit_outbox": "empty by design",
    "knowledge_heads": "copied, scope unit",
    "knowledge_deliveries": "empty by design",
    "erased_documents": "empty by design",
    "knowledge_jobs": "drained first",
    "knowledge_datasets": "copied, org unit",
    "memory_refusals": "copied, scope unit",
    "cell_first": "empty by design",
    "tenancy_mode": "empty by design",
    "tenancy": "empty by design",
    "cell_self": "empty by design",
    "cell_probe": "empty by design",
    "mcp_worker_enrollment_challenges": "empty by design",
    "mcp_worker_accounts": "empty by design",
    "mcp_worker_approvals": "empty by design",
    "mcp_worker_source_readers": "empty by design",
    "authority_mover_scopes": "mover state",
}

# The tables the pre-copy fills between passes, each keyed by (org, namespace) with a
# user_id: what an erasure or a redaction removes from the copy. The window's copies run
# with every writer fenced, so no erasure meets them. A refusal survives an erasure under
# the Postgres authority too (`PG_NO_MEMORY_CONTENT`), so the copy keeps it.
FORGOTTEN_TABLES = tuple(
    t
    for t, c in TABLE_CLASSES.items()
    if c in ("copied, scope unit", "copied, org unit") and t != "memory_refusals"
)

# A mover row an erasure or a redaction marked: its namespace is copied again by the next
# pass. Not a verified fingerprint, so its partitions are read again.
FORGOTTEN = "forgotten"

# The advisory lock class (`pg_advisory_xact_lock(int, int)`, with the org's hash) a
# scope's copy and a removal from the copy take: a copy that read ClickHouse before an
# erasure commits before the erasure's removal runs, never after it.
ORG_LOCK = 0x6C6D6F76  # "lmov"

MARKER = "loom.authority_copy"


async def lock_org(conn: Any, org: str) -> None:
    await conn.execute("SELECT pg_advisory_xact_lock($1, hashtext($2))", ORG_LOCK, org)


async def mark(ch: Any, deployment_id: str) -> None:
    """Set the marker, before the copy holds any memory."""
    from server.core.ch_writes import committed_insert_settings

    await ch.insert(
        MARKER,
        [{"deployment_id": deployment_id}],
        settings=committed_insert_settings(),
    )


async def deployment(ch: Any | None = None) -> str | None:
    """The deployment a pre-copy exists for, an erasure or a redaction must also reach:
    the marker's, when it is set and this process is not on the Postgres authority. Read
    with sequential consistency, so a replica sees a marker another one wrote."""
    if pg.enabled():
        return None
    if ch is None:
        from server.core.ch import get_client

        ch = get_client()
    try:
        row = await ch.query_one(
            f"SELECT any(deployment_id) AS d, count() AS n FROM {MARKER} "
            "SETTINGS select_sequential_consistency = 1"
        )
    except DatabaseError as e:
        if error_code(e) != 60:  # UNKNOWN_TABLE: a schema before the marker's migration
            raise
        return None
    return str(row["d"]) if row and int(row["n"]) else None


async def _bound(conn: Any, deployment_id: str) -> None:
    """Refuse a Postgres that is not this deployment's pre-copy: a LOOM_PG_DSN naming
    another database must delete nothing there."""
    record = None
    if await conn.fetchval("SELECT to_regclass('loom.authority') IS NOT NULL"):
        record = await conn.fetchrow(
            "SELECT authority, deployment_id FROM loom.authority FOR SHARE"
        )
    if record is None or (record["authority"], record["deployment_id"]) != (
        "migrating",
        deployment_id,
    ):
        raise RuntimeError(
            f"LOOM_PG_DSN does not name the `loom authority migrate` pre-copy of deployment "
            f"{deployment_id}: set it to the mover's Postgres so this erasure or redaction "
            "removes what it erases from the copy too"
        )


@asynccontextmanager
async def _copy(deployment_id: str, org: str) -> AsyncIterator[Any]:
    """A transaction on the copy's Postgres, bound to `deployment_id`, holding the org's
    lock: any copy of the org in flight has committed."""
    if not settings.pg_dsn:
        raise RuntimeError(
            "a `loom authority migrate` pre-copy exists: set LOOM_PG_DSN to its Postgres "
            "so this erasure or redaction removes what it erases from the copy too"
        )
    async with pg.dedicated() as conn, conn.transaction():
        await _bound(conn, deployment_id)
        await lock_org(conn, org)
        yield conn


async def _forget(conn: Any, org: str, names: list[str]) -> int:
    removed = 0
    for table in FORGOTTEN_TABLES:
        status = await conn.execute(
            f"DELETE FROM loom.{table} WHERE org = $1 AND namespace = ANY($2::text[])",
            org,
            names,
        )
        removed += int(status.split()[-1])
    await conn.execute(
        "UPDATE loom.authority_mover_scopes SET fingerprint = $3, parts = '' "
        "WHERE org = $1 AND namespace = ANY($2::text[])",
        org,
        names,
        FORGOTTEN,
    )
    return removed


async def forget(deployment_id: str, org: str, namespaces: Sequence[str]) -> int:
    """Delete the copy's rows of `namespaces` and mark them to be copied again. Returns
    the rows deleted."""
    names = sorted({n for n in namespaces if not pg.unstorable(n)})
    if not names or pg.unstorable(org):
        return 0
    async with _copy(deployment_id, org) as conn:
        return await _forget(conn, org, names)


async def forget_user(deployment_id: str, org: str, user_id: str) -> int:
    """`forget` every namespace in which the copy holds a row of `user_id`, found under
    the org's lock, so a copy in flight that read the user's rows is among them. A
    summary another identity built from the user's memories sits in a namespace of
    theirs, so it goes too."""
    if pg.unstorable((org, user_id)):
        return 0
    async with _copy(deployment_id, org) as conn:
        rows = await conn.fetch(
            " UNION ".join(
                f"SELECT namespace FROM loom.{t} WHERE org = $1 AND user_id = $2"
                for t in FORGOTTEN_TABLES
            ),
            org,
            user_id,
        )
        names = sorted({r["namespace"] for r in rows})
        return await _forget(conn, org, names) if names else 0


async def residue(org: str, scope_type: str, scope_value: str | Sequence[str]) -> dict[str, int]:
    """Rows of the scope the copy still holds, per table (`copy:loom.<table>`), while a
    copy exists; nothing otherwise. Counted under the org's lock, so a copy in flight
    counts once it commits."""
    deployment_id = await deployment()
    if deployment_id is None:
        return {}
    arg: Any
    if scope_type == "namespace":
        names = [scope_value] if isinstance(scope_value, str) else list(scope_value)
        pred, arg = "namespace = ANY($2::text[])", [n for n in names if not pg.unstorable(n)]
    else:
        pred, arg = "user_id = $2", scope_value
    if pg.unstorable(org) or pg.unstorable(arg):
        return dict.fromkeys(residue_tables(), 0)
    out: dict[str, int] = {}
    async with _copy(deployment_id, org) as conn:
        for table in FORGOTTEN_TABLES:
            out[f"copy:loom.{table}"] = int(
                await conn.fetchval(
                    f"SELECT count(*) FROM loom.{table} WHERE org = $1 AND {pred}", org, arg
                )
            )
    return out


def residue_tables() -> list[str]:
    return [f"copy:loom.{t}" for t in FORGOTTEN_TABLES]
