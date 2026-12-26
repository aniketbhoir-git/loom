"""The hourly partitions of a Postgres table partitioned by range of an hour's time: the
memory journal's (`loom.memory_journal`, `server.memory.store.pg_journal`) and the
published document copies' (`loom.knowledge_published`). Which exist, the DDL that adds
one, and the DDL that takes one out.

A partition is created as a table of its own and attached in the same transaction:
`ATTACH PARTITION` takes a lock on the parent that no read or write waits on, where
`CREATE TABLE ... PARTITION OF` would take one that every statement on the parent queues
behind while it waits. The parent's indexes and a cell's org triggers reach the new
partition with the attach. A partition leaves by `DETACH PARTITION ... CONCURRENTLY` for
the same reason, then `DROP TABLE`. The partition workers' and a boot's DDL waits
`LOCK_TIMEOUT` at most for a lock; an absorb's copy (`add_partition_in`), whose session
holds the partition lock itself, waits for the locks its DDL needs.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, NamedTuple

from server.core import pg

# How far ahead of the current hour the partitions exist, so a refused DDL has two days of
# retries before a write finds no partition for its hour.
AHEAD = timedelta(hours=48)
# How long a partition's DDL waits for a lock before it is refused and left to the next
# pass: what a write queued behind it could wait at most.
LOCK_TIMEOUT = "100ms"


class Partitions(NamedTuple):
    # The Postgres clock, which stamps the rows.
    now: datetime
    # Every table named as a partition, attached or not.
    tables: set[str]
    # The partitions attached, a detach under way left out.
    attached: set[str]


def partition_name(table: str, hour: datetime) -> str:
    """The partition of `table` holding the rows of `hour` (UTC): <table>_YYYYMMDDHH."""
    return f"{table}_{hour.astimezone(UTC):%Y%m%d%H}"


def hour_of(name: str) -> datetime:
    """The hour whose rows the partition `name` holds."""
    return datetime.strptime(name[-10:], "%Y%m%d%H").replace(tzinfo=UTC)


def hours_ahead(now: datetime) -> list[datetime]:
    """The hours whose partitions should exist at `now`: the current one through AHEAD."""
    first = now.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    return [first + timedelta(hours=h) for h in range(int(AHEAD / timedelta(hours=1)) + 1)]


def behind(now: datetime, tables: set[str], keep: timedelta) -> list[str]:
    """The tables of `tables` whose hour ended `keep` or more before `now`, oldest first.
    `keep` is an hour at least: a write stamps the start of its transaction, so none still
    open writes an hour that ended that long ago."""
    cutoff = now - keep - timedelta(hours=1)
    return sorted(name for name in tables if hour_of(name) <= cutoff)


def ahead(table: str, now: datetime, attached: set[str]) -> timedelta:
    """From `now` to the start of the first hour, from the current one on, with no
    partition of `table` in `attached`: how long until a write finds none for its hour."""
    hour = now.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    while partition_name(table, hour) in attached:
        hour += timedelta(hours=1)
    return hour - now


def oldest_end(tables: set[str]) -> datetime | None:
    """When the hour of the oldest of `tables` ended; None for none."""
    if not tables:
        return None
    return min(hour_of(name) for name in tables) + timedelta(hours=1)


def state_sql(table: str) -> str:
    """One partition's state, by its qualified name ($1): NULL when it does not exist, else
    'attached', 'pending' (a detach stopped after its first transaction) or 'detached'."""
    return (
        "SELECT CASE WHEN i.inhrelid IS NULL THEN 'detached' "
        "WHEN i.inhdetachpending THEN 'pending' ELSE 'attached' END "
        "FROM pg_class c LEFT JOIN pg_inherits i ON i.inhrelid = c.oid "
        f"AND i.inhparent = 'loom.{table}'::regclass WHERE c.oid = to_regclass($1)"
    )


def pending_sql(table: str) -> str:
    """The partition of `table` whose detach stopped after its first transaction, if any:
    Postgres keeps at most one pending per table and refuses to begin another detach until
    it is finished."""
    return (
        "SELECT c.relname::text FROM pg_inherits i JOIN pg_class c ON c.oid = i.inhrelid "
        f"WHERE i.inhparent = 'loom.{table}'::regclass AND i.inhdetachpending"
    )


def lock_key(table: str) -> str:
    """The advisory lock key of `table`'s partitions: what the adds take for their
    transaction, the drops for their session, and an absorb's copy for its session
    (`server/cli/consolidate_pg.py`)."""
    return f"hashtextextended('loom.{table}', 0)"


def partition_lock_sql(table: str) -> str:
    """Serializes two passes over `table`'s partitions that overlap (a lease handover): the
    second finds the partition the first made."""
    return f"SELECT pg_advisory_xact_lock({lock_key(table)})"


def drop_lock_sql(table: str) -> str:
    """The same lock for the drops, held by their session, which a detach needs outside a
    transaction."""
    return f"SELECT pg_try_advisory_lock({lock_key(table)})"


def attach_sql(table: str, name: str) -> str:
    start = hour_of(name)
    return (
        f"ALTER TABLE loom.{table} ATTACH PARTITION loom.{name} "
        f"FOR VALUES FROM ('{start.isoformat()}') "
        f"TO ('{(start + timedelta(hours=1)).isoformat()}')"
    )


def detach_sql(table: str, name: str, how: str) -> str:
    return f"ALTER TABLE loom.{table} DETACH PARTITION loom.{name} {how}"


async def existing(table: str, conn: Any = None) -> Partitions:
    """The Postgres clock and the tables of `table`'s partitions, read on `conn` (None: a
    pooled session)."""
    row = await (pg if conn is None else conn).fetchrow(
        "SELECT now() AS now, "
        "ARRAY(SELECT relname::text FROM pg_class WHERE relnamespace = 'loom'::regnamespace "
        "AND relkind = 'r' AND relname ~ $1) AS tables, "
        "ARRAY(SELECT c.relname::text FROM pg_inherits i JOIN pg_class c ON c.oid = i.inhrelid "
        f"WHERE i.inhparent = 'loom.{table}'::regclass AND NOT i.inhdetachpending) "
        "AS attached",
        f"^{table}_[0-9]{{10}}$",
    )
    return Partitions(row["now"], set(row["tables"]), set(row["attached"]))


async def add_partition(table: str, hour: datetime) -> bool:
    """Create and attach the partition of `table` for `hour` unless it is attached; a table
    of its name left out is attached as it is. False when a lock it needs was not taken
    within LOCK_TIMEOUT."""
    import asyncpg

    try:
        async with pg.connection() as conn, conn.transaction():
            await conn.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
            await add_partition_in(conn, table, hour)
    except asyncpg.exceptions.LockNotAvailableError:
        return False
    return True


async def add_partition_in(conn: Any, table: str, hour: datetime) -> bool:
    """`add_partition`'s statements on `conn`, in its open transaction: the partition lock,
    then the create and the attach. An absorb's copy (`server/cli/consolidate_pg.py`) runs
    them on its own session, which holds the lock as a session lock already. True when it
    attached a partition."""
    name = partition_name(table, hour)
    await conn.execute(partition_lock_sql(table))
    state = await conn.fetchval(state_sql(table), f"loom.{name}")
    if state == "attached":
        return False
    if state == "pending":
        await conn.execute(detach_sql(table, name, "FINALIZE"))
    elif state is None:
        # No insert-triggered vacuum: a partition is written once and dropped whole, so it
        # would only set a visibility map nothing reads.
        await conn.execute(
            f"CREATE TABLE loom.{name} (LIKE loom.{table} INCLUDING DEFAULTS) "
            "WITH (autovacuum_vacuum_insert_threshold = -1)"
        )
    await conn.execute(attach_sql(table, name))
    return True


def missing(table: str, found: Partitions) -> list[datetime]:
    """The hours from the current one through AHEAD whose partitions of `table` `found`
    lacks, in order."""
    return [h for h in hours_ahead(found.now) if partition_name(table, h) not in found.attached]


async def add_due(table: str, hours: Sequence[datetime], added: set[str]) -> str:
    """Add the partitions of `table` for `hours` in order, each into `added` once made: the
    first a lock refused ('' for none), where it stopped."""
    for hour in hours:
        name = partition_name(table, hour)
        if not await add_partition(table, hour):
            return name
        added.add(name)
    return ""


async def prepare(table: str) -> None:
    """Add the partitions of `table` a write needs before this process's first one, whether
    or not a partition worker runs: what a server's boot does. Raises when the current
    hour's partition is still missing, since every write would fail. Nothing before the
    table's migration."""
    if not await pg.fetchval(f"SELECT to_regclass('loom.{table}') IS NOT NULL"):
        return
    found = await existing(table)
    refused = await add_due(table, missing(table, found), set())
    if refused == partition_name(table, found.now):
        raise RuntimeError(f"partition {refused}: a lock was not taken")


async def drop_partitions(table: str, names: Sequence[str]) -> tuple[int, str]:
    """Detach and drop, in order, each partition of `table` in `names`, starting with the
    one a detach left pending, for a table nothing points into: how many it dropped, and
    the one whose lock was not taken within LOCK_TIMEOUT ("" for none), which ends the
    step. Nothing is done while another session holds the drops."""
    import asyncpg

    dropped = 0
    async with pg.dedicated() as conn:
        await conn.execute(f"SET lock_timeout = '{LOCK_TIMEOUT}'")
        if not await conn.fetchval(drop_lock_sql(table)):
            return 0, ""
        pending = await conn.fetchval(pending_sql(table))
        if pending:
            names = [pending, *(name for name in names if name != pending)]
        for name in names:
            try:
                dropped += await _drop(conn, table, name)
            except asyncpg.exceptions.LockNotAvailableError:
                return dropped, name
    return dropped, ""


async def _drop(conn: Any, table: str, name: str) -> bool:
    state = await conn.fetchval(state_sql(table), f"loom.{name}")
    if state is None:
        return False
    if state == "attached":
        # Waits for every transaction that could still see the partition; a timeout in
        # that wait leaves it pending, finished by the next pass.
        await conn.execute(detach_sql(table, name, "CONCURRENTLY"))
    elif state == "pending":
        await conn.execute(detach_sql(table, name, "FINALIZE"))
    await conn.execute(f"DROP TABLE loom.{name}")
    return True
