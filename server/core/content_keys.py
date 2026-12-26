"""The content keys Postgres makes, the mark of an org whose keys a transaction deleted, and
the boot's seal of the rows stored plain (storage-authority.md, "Content keys").

Postgres alone makes a key: a writer inserts one, with `gen_random_bytes`, for each content
id it writes that has none, after it holds the locks that order its writes, and reads the
keys back in a statement of its own after the insert, which also sees a key another writer
inserted meanwhile.
The key is stored wrapped under its org's newest wrap key (`loom.content_key_wraps`) and
unwrapped by the statement that reads it. No process sees a wrap key, or supplies a content
key's bytes or keeps them past its transaction, so no stale copy can bring back a key an
erasure deleted.

A writer holds the content key lock of each org it inserts keys of, shared, so a
retirement's claim, which takes it alone, waits out every insert under the wrap it retires
(`server/erasure/store/key_retirement.py`). A transaction that deletes keys marks their org
owed a retirement, last (`mark_deleted`).

A boot that finds no mark in `loom.content_seal` seals the rows an earlier build,
`loom authority migrate`, migration 137's journal copies or the boot's copy of the shared
heads stored plain, since readers open sealed rows only, and rewrites their tables
(storage-authority.md, "Content keys").
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Any

from server.core import hourly_partitions, pg
from server.core.ch import query_tag
from server.core.seal import SEALED, WRAP_MODE, KeyRef, SealedTable, wrap_key_sql

log = logging.getLogger(__name__)


def lock_key(org_sql: str) -> str:
    """The advisory lock of an org's content key inserts (`org_sql` the org): a writer of
    the org's keys holds it shared, and a retirement's claim alone."""
    return f"hashtextextended('loom.content_keys/' || {org_sql}, 0)"


# The content key locks of the orgs $1, shared, each once in ascending order of the lock
# key, in a statement of their own, so the insert's snapshot follows them. A boot seal page
# passes the refs of every org on it.
_LOCK_ORGS = (
    "SELECT count(pg_advisory_xact_lock_shared(k)) FROM ("
    f"SELECT DISTINCT {lock_key('o')} AS k FROM unnest($1::text[]) AS t(o) ORDER BY 1) AS keys"
)

# The retirement row and generation 1 of each org of $1 that has no retirement row: an org
# that has had keys keeps its row until its deletion, so generation 1 is never made again
# after its first retirement deleted it. The NOT EXISTS keeps an org with a row from the
# insert's conflict check, which would wait for a claim or a mark holding that row.
_FIRST_WRAPS = """
WITH new AS (
    INSERT INTO loom.content_key_retirements (org)
    SELECT o FROM unnest($1::text[]) AS t(o)
    WHERE NOT EXISTS (SELECT 1 FROM loom.content_key_retirements r WHERE r.org = t.o)
    ORDER BY o COLLATE "C"
    ON CONFLICT DO NOTHING
    RETURNING org
)
INSERT INTO loom.content_key_wraps (org, generation, key)
SELECT org, 1, gen_random_bytes(32) FROM new
"""

# A key for each ref that has none in the statement's snapshot, wrapped under its org's
# newest generation. The NOT EXISTS keeps a ref with a key from the conflict check, which
# would wait for a retirement's page holding that row. A delete of the key is never in
# flight here: the locks that order the writes of `keys_for`'s caller, not the content key
# lock, wait for one to commit before this snapshot.
_INSERT_KEYS = f"""
INSERT INTO loom.content_keys (org, namespace, key_id, wrap, key)
SELECT m.org, m.namespace, m.key_id, w.generation,
       encrypt(gen_random_bytes(32), w.key, '{WRAP_MODE}')
FROM unnest($1::text[], $2::text[], $3::uuid[]) AS m(org, namespace, key_id)
CROSS JOIN LATERAL (
    SELECT n.generation, n.key FROM loom.content_key_wraps n WHERE n.org = m.org
    ORDER BY n.generation DESC LIMIT 1
) AS w
WHERE NOT EXISTS (
    SELECT 1 FROM loom.content_keys k
    WHERE k.org = m.org AND k.namespace = m.namespace AND k.key_id = m.key_id
)
ORDER BY m.org COLLATE "C", m.namespace COLLATE "C", m.key_id
ON CONFLICT DO NOTHING
"""

# Each key unwrapped under its wrap, read apart by the wraps' primary key (`wrap_key_sql`):
# NULL when the wrap is gone.
_READ_KEYS = f"""
SELECT k.org, k.namespace, k.key_id, decrypt(k.key, {wrap_key_sql("k")}, '{WRAP_MODE}') AS key
FROM unnest($1::text[], $2::text[], $3::uuid[]) AS m(org, namespace, key_id)
JOIN loom.content_keys k
  ON k.org = m.org AND k.namespace = m.namespace AND k.key_id = m.key_id
"""


def _columns(refs: list[KeyRef]) -> list[list[Any]]:
    return [[r[0] for r in refs], [r[1] for r in refs], [r[2] for r in refs]]


async def keys_for(conn: Any, refs: Iterable[KeyRef]) -> dict[KeyRef, bytes]:
    """The content key of each of `refs`, made by Postgres for one that has none, in the
    transaction `conn` holds. Its caller holds the locks that keep an erasure from deleting
    a key meanwhile."""
    wanted = sorted(set(refs))
    if not wanted:
        return {}
    orgs = sorted({r[0] for r in wanted})
    await conn.execute(_LOCK_ORGS, orgs)
    await conn.execute(_FIRST_WRAPS, orgs)
    await conn.execute(_INSERT_KEYS, *_columns(wanted))
    keys = await stored_keys(conn, wanted)
    if len(keys) != len(wanted):
        # Only a missing wrap leaves a key unread here: no write of Loom's removes the last.
        unwrapped = sorted({r[0] for r in wanted if r not in keys})
        raise RuntimeError(f"the orgs {unwrapped} have no wrap in loom.content_key_wraps")
    return keys


async def stored_keys(conn: Any, refs: Iterable[KeyRef]) -> dict[KeyRef, bytes]:
    """The content keys `refs` have, read in a statement of their own: one a row lock waited
    for is in its snapshot. A ref with no key, or whose wrap is gone, is left out."""
    wanted = sorted(set(refs))
    if not wanted:
        return {}
    return {
        (str(r["org"]), str(r["namespace"]), r["key_id"]): bytes(r["key"])
        for r in await conn.fetch(_READ_KEYS, *_columns(wanted))
        if r["key"] is not None
    }


# The mark of org $1 after a transaction deleted its keys: owed a retirement where it is not
# already, which leaves an owed org's row unwritten and unlocked, and the org's newest wrap
# generation, at least the one every key version the transaction deleted was under. Under a
# saga ($2, '' for none) its ledger row's `key_generation` is raised to it.
_MARK = """
WITH newest AS (SELECT max(generation) AS g FROM loom.content_key_wraps WHERE org = $1),
owed AS (
    UPDATE loom.content_key_retirements SET owed_since = now()
    WHERE org = $1 AND owed_since IS NULL
),
saga AS (
    UPDATE loom.erasure_ledger SET key_generation = GREATEST(key_generation, (SELECT g FROM newest))
    WHERE org = $1 AND id = ANY($2::uuid[])
)
SELECT g FROM newest
"""


async def mark_deleted(conn: Any, org: str, *sagas: str) -> None:
    """Mark `org` owed a retirement of its wrap, on `conn`, as the last statement of the
    transaction that deleted its keys: the retirement that claims the mark re-wraps the
    org's live keys and deletes the wrap the deleted ones sit under. The receipt of each of
    `sagas` ('' for none) records the generation that retirement retires
    (`erasure.status`'s `keys_retired`)."""
    await conn.execute(_MARK, org, [s for s in sagas if s])


# ---- the boot's seal of the rows stored plain ------------------------------------------

# A fixed key for pg_advisory_lock: every booting process seals under it.
_LOCK_KEY = 0x6C6F6F6D_7365616C  # "loomseal"
# not a setting: the rows a seal transaction reads at most
_PAGE_ROWS = 1000
# not a setting: the stored bytes a seal transaction, or a statement of a key rotation's
# (`pg_documents.rotate_keys`), reads past its first row, since a document's text can be
# megabytes
PAGE_BYTES = 32 << 20


def _names(sealed: SealedTable) -> list[str]:
    """The columns of the primary key of `sealed`, in order."""
    return [c for c, _ in sealed.key]


def _page(sealed: SealedTable, after: tuple[Any, ...] | None) -> str:
    """The statement reading the keys of up to the statement's last parameter of rows of
    `sealed` after `after` (None: from its first row), in key order, each with its stored
    `size`. `pg_column_size` reads a large value's TOAST pointer, not the value, so the
    statement reads no document."""
    names = ", ".join(_names(sealed))
    n = len(sealed.key) if after is not None else 0
    places = ", ".join(f"${i + 1}" for i in range(n))
    cursor = f"({names}) > ({places}) AND " if after is not None else ""
    return (
        f"SELECT {names}, pg_column_size({sealed.column}) AS size FROM loom.{sealed.table} "
        f"WHERE {cursor}{sealed.column} IS NOT NULL ORDER BY {names} LIMIT ${n + 1}"
    )


def within(rows: list[Any], max_bytes: int) -> list[Any]:
    """The first of `rows`, and each next one while the rows before it store under
    `max_bytes`."""
    taken: list[Any] = []
    total = 0
    for row in rows:
        if taken and total >= max_bytes:
            break
        taken.append(row)
        total += row["size"]
    return taken


def _arrays(key: tuple[tuple[str, str], ...]) -> str:
    """An array parameter for each column of the primary key `key`, from $1 on."""
    return ", ".join(f"${i + 1}::{t}[]" for i, (_, t) in enumerate(key))


def locked_rows(
    table: str, key: tuple[tuple[str, str], ...], selected: str, where: str = ""
) -> str:
    """The rows of `loom.<table>` with the keys given, an array for each column of its
    primary key `key`, and with `where` those it admits: each row's key and `selected`,
    locked in key order, as a writer locks them."""
    names = ", ".join(c for c, _ in key)
    admitted = f"WHERE {where} " if where else ""
    return (
        f"SELECT {names}, {selected} FROM loom.{table} t "
        f"JOIN unnest({_arrays(key)}) AS p({names}) USING ({names}) "
        f"{admitted}ORDER BY {names} FOR UPDATE OF t"
    )


def _plain_rows(sealed: SealedTable) -> str:
    """The rows of `sealed` with the keys given that are stored plain, locked in key order,
    as a writer locks them. The one reader of a plain row: a sealed one is a JSON object
    holding `enc`, and any other value of the column is plain, unless the table says what a
    plain value is (`SealedTable.plain`)."""
    selected = ", ".join([*(f"t.{c}" for c in sealed.extra), f"{sealed.column} AS stored"])
    column = f"t.{sealed.column}"
    plain = sealed.plain or f"NOT (jsonb_typeof({column}) = 'object' AND {column} ? '{SEALED}')"
    return locked_rows(sealed.table, sealed.key, selected, plain)


def update_rows(table: str, key: tuple[tuple[str, str], ...], write: str) -> str:
    """The statement that stores a value `s.sealed`, its last parameter, in each row of
    `loom.<table>` with the keys given before it, an array for each column of its primary
    key `key`, as `write` says: it changes no head's liveness
    (`tests/unit/test_org_quota_census.py`)."""
    names, n = [c for c, _ in key], len(key) + 1
    return (
        f"UPDATE loom.{table} t SET {write} "
        f"FROM unnest({_arrays(key)}, ${n}::jsonb[]) AS s({', '.join(names)}, sealed) "
        f"WHERE ({', '.join(f't.{c}' for c in names)}) = ({', '.join(f's.{c}' for c in names)})"
    )


def _update(sealed: SealedTable) -> str:
    """The statement that stores the sealed values of rows of `sealed` in place."""
    return update_rows(sealed.table, sealed.key, sealed.write or f"{sealed.column} = s.sealed")


async def seal_plain(
    conn: Any, sealed: SealedTable, after: tuple[Any, ...] | None, limit: int, max_bytes: int
) -> tuple[int, tuple[Any, ...] | None]:
    """Seal the plain rows of the next page of `sealed` after `after` in this transaction:
    up to `limit` rows, and past the first only while the rows before it store under
    `max_bytes`. Returns how many, and the key of the page's last row (None: no row was
    left)."""
    names = _names(sealed)
    page = within(await conn.fetch(_page(sealed, after), *(after or ()), limit), max_bytes)
    if not page:
        return 0, None
    rows = await conn.fetch(_plain_rows(sealed), *[[r[c] for r in page] for c in names])
    if rows:
        make = sealed.keys_for or keys_for
        keys = await make(conn, [sealed.key_ref(r) for r in rows])
        values = [sealed.seal(r["stored"], keys[sealed.key_ref(r)]) for r in rows]
        await conn.execute(_update(sealed), *[[r[c] for r in rows] for c in names], values)
    return len(rows), tuple(page[-1][c] for c in names)


async def seal_tables(conn: Any, tables: Sequence[SealedTable]) -> int:
    """Seal the rows of `tables` stored plain, a page a transaction: the rows sealed."""
    sealed = 0
    for table in tables:
        after = None
        while True:
            async with conn.transaction():
                n, after = await seal_plain(conn, table, after, _PAGE_ROWS, PAGE_BYTES)
            sealed += n
            if after is None:
                break
    return sealed


# What keeps VACUUM FULL copying a row version that an update before $1, an xid, left dead:
# a session of this database or a standby (a walsender's feedback, which has no database)
# whose snapshot is older, a replication slot whose xmin is older, or with $2 (a system
# catalog's rewrite) whose catalog_xmin is older, which a logical slot holds for decoding,
# and a session or prepared transaction of any database whose xid is older, which VACUUM
# FULL's own snapshot counts as running. A lazy VACUUM's snapshot holds back no row version.
_OLDER_SNAPSHOTS = """
SELECT format('session %s of %s', a.pid, coalesce(a.usename, 'a background process')) AS holder
FROM pg_stat_activity a
WHERE a.pid <> pg_backend_pid()
  AND a.pid NOT IN (SELECT v.pid FROM pg_stat_progress_vacuum v)
  AND (age(a.backend_xid) > age($1::xid)
       OR ((a.datname = current_database() OR a.datid IS NULL)
           AND age(a.backend_xmin) > age($1::xid)))
UNION ALL
SELECT format('replication slot %s', slot_name) FROM pg_replication_slots
WHERE age(xmin) > age($1::xid) OR ($2 AND age(catalog_xmin) > age($1::xid))
UNION ALL
SELECT format('prepared transaction %s', gid) FROM pg_prepared_xacts
WHERE age(transaction) > age($1::xid)
"""


async def wait_for_older_snapshots(
    conn: Any, waiter: str, *, catalog: bool = False, until: float = math.inf
) -> bool:
    """Wait until nothing that started before now keeps a row version an update committed
    before now left dead (`_OLDER_SNAPSHOTS`), so that a rewrite copies none of them;
    `catalog` for the rewrite of a system catalog. A backup or monitoring session that holds
    a snapshot, or a transaction in another database of the server, is waited for, and
    named every 30 s as what `waiter` waits for. False once `until` (monotonic) passed with
    one still there."""
    after = await conn.fetchval("SELECT pg_snapshot_xmax(pg_current_snapshot())::xid")
    waited = 0
    while True:
        holders = [r["holder"] for r in await conn.fetch(_OLDER_SNAPSHOTS, after, catalog)]
        if not holders:
            return True
        if time.monotonic() >= until:
            return False
        if waited % 30 == 0:
            log.warning(
                "%s waits for %s to end before it rewrites its tables: each keeps rows "
                "as they were before",
                waiter,
                ", ".join(holders),
            )
        waited += 1
        await asyncio.sleep(1)


# Whether a boot sealed this Postgres's plain rows; an absorb reads it on its source.
SEALED_MARK = "SELECT EXISTS (SELECT 1 FROM loom.content_seal)"
# Whether the tables $1 and their TOAST tables hold no page, as in a new deployment: no
# row, plain or dead, is left to seal or to rewrite. A partitioned table's pages are those
# of its leaf partitions.
_NO_PAGES = """
SELECT coalesce(bool_and(pg_relation_size(c.oid) = 0
                         AND coalesce(pg_relation_size(nullif(c.reltoastrelid, 0)), 0) = 0),
                true)
FROM pg_class c
WHERE c.relkind = 'r'
  AND (c.oid = ANY($1::text[]::regclass[])
       OR c.oid IN (SELECT p.relid FROM unnest($1::text[]::regclass[]) AS t(rel),
                    LATERAL pg_partition_tree(t.rel) AS p WHERE p.isleaf))
"""


async def _with_left_out(conn: Any, tables: Sequence[SealedTable]) -> list[SealedTable]:
    """`tables`, each hourly one followed by its partitions left out of it, detached or
    with their detach pending (`SealedTable.hourly`)."""
    out: list[SealedTable] = []
    for t in tables:
        out.append(t)
        if t.hourly:
            found = await hourly_partitions.existing(t.table, conn)
            left_out = sorted(found.tables - found.attached)
            out += [replace(t, table=n, hourly=False) for n in left_out]
    return out


async def seal_at_boot(tables: Sequence[SealedTable]) -> int:
    """Under the Postgres authority, seal the rows of `tables` stored plain unless an
    earlier boot did, and those of the partitions left out of an hourly one; the rows
    sealed."""
    if not pg.enabled():
        return 0
    with query_tag("boot.content_seal"):
        async with pg.migration_session() as conn:
            if await conn.fetchval(SEALED_MARK):
                return 0
            # Tried, never waited for: a statement waiting for it holds a snapshot older
            # than the seal, which `wait_for_older_snapshots` would wait for in turn. Held
            # until the session closes.
            while True:
                if await conn.fetchval("SELECT pg_try_advisory_lock($1)", _LOCK_KEY):
                    break
                await asyncio.sleep(1)
            if await conn.fetchval(SEALED_MARK):
                return 0
            tables = await _with_left_out(conn, tables)
            names = [f"loom.{t.table}" for t in tables]
            sealed = 0
            if not await conn.fetchval(_NO_PAGES, names):
                sealed = await seal_tables(conn, tables)
                await wait_for_older_snapshots(conn, "the boot's seal of the rows stored plain")
                await conn.execute(f"VACUUM FULL {', '.join(names)}")
            await conn.execute(
                "INSERT INTO loom.content_seal (done_at) VALUES (now()) ON CONFLICT DO NOTHING"
            )
    log.info("sealed %d rows stored plain under their content keys", sealed)
    return sealed
