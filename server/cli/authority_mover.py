"""`loom authority migrate`'s pre-copy: the preconditions, the scope fingerprint and the
copy of a scope's memory heads and revisions from ClickHouse into Postgres
(docs/architecture/authority-migration.md).

A scope, one `(org, namespace)`, is the copy unit. Copying it deletes its Postgres rows and
inserts them again from ClickHouse, in one Postgres transaction. A pass copies only the
scopes whose ClickHouse fingerprint changed since their last copy. The fingerprint
recorded for a scope is the one computed before its copy read, so a write landing
between them shows on the next pass."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import AsyncIterator, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from server.core import pg
from server.core.ch import as_analyst, set_query_tag
from server.memory.store import pg_memory
from server.memory.store.rows import MEMORY_PERSISTED_COLS, parse_memory_value
from server.settings import settings

log = logging.getLogger(__name__)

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

# The ClickHouse tables whose content must never expire: a TTL there would delete
# ClickHouse's rows alone once Postgres holds them.
CONTENT_TABLES = ("memory", "memory_versions", "documents")

# The ClickHouse tables the pre-copy fingerprints, each with the columns that identify a
# row within a scope and the small columns its hash covers: no content bytes. A
# redaction's rewrite sets `redacted_at` and changes `value_len`.
_IDENTITY = "agent, user_id, session_id, memory_key"
_SMALL = (
    "memory_id, version, content_sha256, tombstoned_at, redacted_at, redaction_reason, "
    "status, expires_at, updated_at, pinned, memory_type, actor, source_class, value_len"
)
# The fingerprint's form, which prefixes each recorded one: a partition holding one in
# another form is read again even when its part set did not change.
FORM = "f1"
FINGERPRINTED: Mapping[str, str] = {
    "memory": _IDENTITY,
    "memory_versions": f"{_IDENTITY}, version",
}

PAGE_ROWS = 1000  # rows per ClickHouse page and Postgres batch: bounds the mover's memory
VERIFY_TRIES = 3  # a scope failing verification this many times in a row stops the run
HEADROOM = 1.3  # the sizing estimate's margin over the bytes ClickHouse reports

# A migrated revision's commit record: it was not committed through Postgres.
MIGRATED_AUDIT = {"migrated": True}


class Refused(Exception):
    """A precondition does not hold: the mover writes nothing more and says why."""


Scope = tuple[str, str]


# ---- preconditions ----------------------------------------------------------------------


async def ch_record(ch: Any) -> dict[str, Any]:
    """ClickHouse's recorded authority, which must be `clickhouse` for a pre-copy."""
    from server.core import pg_profile

    recorded = await pg_profile._ch_record_if_migrated(ch, warn=False)
    if recorded is None:
        raise Refused(
            "this ClickHouse records no authority: boot the deployment once with "
            "LOOM_BOOT_MIGRATE on before moving it"
        )
    if recorded["authority"] == "migrating":
        raise Refused(
            "ClickHouse records `migrating`: the switch has begun; finish it with "
            "`loom authority migrate --apply`, or undo it with `--abort`"
        )
    if recorded["authority"] != "clickhouse":
        raise Refused(f"this deployment's memory authority is already {recorded['authority']}")
    return recorded


def check_settings() -> None:
    if settings.storage_authority != "clickhouse":
        raise Refused("run the mover with the deployment's LOOM_STORAGE_AUTHORITY=clickhouse")
    if not settings.pg_dsn:
        raise Refused("LOOM_PG_DSN must name the Postgres that will hold the memory")
    if (
        settings.retention_memory_days
        or settings.retention_memory_embeddings_days
        or settings.retention_documents_days
    ):
        raise Refused(
            "LOOM_RETENTION_MEMORY_DAYS, LOOM_RETENTION_MEMORY_EMBEDDINGS_DAYS and "
            "LOOM_RETENTION_DOCUMENTS_DAYS are ClickHouse TTLs, which the Postgres "
            "authority refuses: unset them first"
        )


async def check_no_ttl(ch: Any) -> None:
    rows = await ch.query_all(
        "SELECT name, create_table_query FROM system.tables "
        "WHERE database = currentDatabase() AND name IN {names:Array(String)}",
        params={"names": list(CONTENT_TABLES)},
    )
    held = [r["name"] for r in rows if " TTL " in str(r["create_table_query"])]
    if held:
        raise Refused(f"these tables carry a TTL, which would delete memory: {', '.join(held)}")


# Global privileges that let a user grant privileges or roles, itself included.
_GRANTS_ACCESS = ("ALL", "ACCESS MANAGEMENT", "ROLE ADMIN")


async def check_fenceable(ch: Any, loom_user: str) -> None:
    """Loom's ClickHouse user can be fenced by a revoke: SQL-managed, no access
    management, its `loom` privileges held directly, and not the mover's own user."""
    mover = await ch.query_one("SELECT currentUser() AS u")
    if mover and mover["u"] == loom_user:
        raise Refused(
            f"the mover runs as {loom_user}, the user it fences: give it a ClickHouse user of "
            "its own"
        )
    user = await ch.query_one(
        "SELECT storage FROM system.users WHERE name = {u:String}", params={"u": loom_user}
    )
    if user is None:
        raise Refused(f"ClickHouse has no user {loom_user}")
    if user["storage"] == "users_xml":
        raise Refused(f"{loom_user} is defined in XML, where a REVOKE cannot fence it")
    grants = await ch.query_all(
        "SELECT access_type, database, database = currentDatabase() AS own "
        "FROM system.grants WHERE user_name = {u:String} AND NOT is_partial_revoke",
        params={"u": loom_user},
    )
    if any(g["database"] is None and g["access_type"] in _GRANTS_ACCESS for g in grants):
        raise Refused(f"{loom_user} can manage access, so it could grant itself back")
    # `ch-setup` grants `CURRENT GRANTS ON loom.*`, which ClickHouse lists as `ALL`
    # there: a REVOKE of INSERT on one table still fences it (a partial revoke).
    if not any(
        g["access_type"] in ("INSERT", "ALL") and (g["database"] is None or g["own"])
        for g in grants
    ):
        raise Refused(
            f"{loom_user} holds no INSERT directly; a privilege through a role is not fenced"
        )
    via_role = await ch.query_one(
        "SELECT count() AS n FROM system.grants WHERE role_name IN "
        "(SELECT granted_role_name FROM system.role_grants WHERE user_name = {u:String}) "
        "AND (database IS NULL OR database = currentDatabase())",
        params={"u": loom_user},
    )
    if via_role and int(via_role["n"]):
        raise Refused(f"{loom_user} holds privileges through a role, which a REVOKE does not fence")


async def check_next_user(ch: Any, next_user: str, password: str) -> None:
    """The ClickHouse user the deployment starts on after the switch connects and can
    write memory."""
    try:
        with as_analyst(next_user, password, {}):
            # Its one result column has no name, so it is read as text.
            granted = (await ch.raw_bytes("CHECK GRANT INSERT ON loom.memory")).strip()
    except Exception as e:  # noqa: BLE001 — any failure is the refusal, named
        raise Refused(f"cannot connect as {next_user}: {e}") from None
    if granted != b"1":
        raise Refused(f"{next_user} lacks INSERT on loom.memory")


async def check_capacity(ch: Any, capacity_gb: float) -> int:
    """The bytes Postgres will hold, estimated from ClickHouse's uncompressed bytes,
    refused past the operator's capacity with headroom."""
    row = await ch.query_one(
        "SELECT sum(data_uncompressed_bytes) AS b FROM system.parts "
        "WHERE database = currentDatabase() AND active AND table IN {t:Array(String)}",
        params={"t": list(FINGERPRINTED)},
    )
    estimate = int(row["b"] or 0) if row else 0
    if estimate * HEADROOM > capacity_gb * 1e9:
        raise Refused(
            f"the estimate, {estimate / 1e9:.1f} GB, with {HEADROOM - 1:.0%} headroom exceeds "
            f"--pg-capacity-gb {capacity_gb:g}: one Postgres primary cannot hold this deployment"
        )
    return estimate


async def bind_postgres(recorded: Mapping[str, Any]) -> None:
    """Apply the Postgres migrations, then bind this Postgres to the deployment: absent
    and empty, it records `migrating` with the deployment's id; holding a record, that
    record must be this mover's own."""
    from server.core.schema import pg_migrate

    await pg_migrate.migrate()
    deployment = str(recorded["deployment_id"])
    async with pg.transaction() as conn:
        held = await conn.fetchrow("SELECT authority, deployment_id FROM loom.authority FOR UPDATE")
        if held is None:
            if await conn.fetchval("SELECT 1 FROM loom.memory_current LIMIT 1"):
                raise Refused(
                    "this Postgres holds memory and records no authority: name an empty one"
                )
            await conn.execute(
                "INSERT INTO loom.authority (authority, epoch, deployment_id) "
                "VALUES ('migrating', $1, $2)",
                int(recorded["epoch"]),
                deployment,
            )
            return
    if held["authority"] != "migrating" or held["deployment_id"] != deployment:
        raise Refused(
            f"this Postgres records {held['authority']} for deployment {held['deployment_id']}, "
            f"not this mover's copy of {deployment}"
        )


# ---- the fingerprint --------------------------------------------------------------------


@dataclass
class Pass:
    """One table's fingerprint pass: the partitions it read again, each with its part
    set and every scope's fingerprint there, and the scopes that changed."""

    parts: dict[str, str] = field(default_factory=dict)
    scopes: dict[str, dict[Scope, str]] = field(default_factory=dict)
    changed: set[Scope] = field(default_factory=set)
    # Each scope's rows across every partition: counted now where recomputed, as
    # recorded where skipped.
    rows: dict[Scope, int] = field(default_factory=dict)


def row_count(fingerprint: str) -> int:
    """The rows a fingerprint (`<form>:<count>:<keys>:<hash>`) counted."""
    return int(fingerprint.split(":")[1])


async def _part_sets(ch: Any, table: str) -> dict[str, str]:
    rows = await ch.query_all(
        "SELECT partition_id, toString(cityHash64(arraySort(groupArray(name)))) AS parts "
        "FROM system.parts WHERE database = currentDatabase() AND table = {t:String} AND active "
        "GROUP BY partition_id",
        params={"t": table},
    )
    return {str(r["partition_id"]): str(r["parts"]) for r in rows}


async def _partition_fingerprints(
    ch: Any, table: str, partition: str, threads: int
) -> dict[Scope, str]:
    rows = await ch.query_all(
        f"SELECT org, namespace, count() AS n, uniqExact({FINGERPRINTED[table]}) AS u, "
        # Hashed as one tuple: cityHash64 of a NULL argument is NULL, which `sum` skips.
        f"toString(sum(cityHash64(tuple({_IDENTITY}, {_SMALL})))) AS h "
        f"FROM loom.{table} FINAL WHERE _partition_id = {{p:String}} GROUP BY org, namespace "
        "SETTINGS max_threads = {threads:UInt32}",
        params={"p": partition, "threads": threads},
    )
    return {(r["org"], r["namespace"]): f"{FORM}:{r['n']}:{r['u']}:{r['h']}" for r in rows}


async def fingerprint_pass(ch: Any, table: str, threads: int) -> Pass:
    """The scopes of `table` whose fingerprint differs from the one recorded at their
    last copy. A partition whose active part set is the one recorded is skipped; one that
    left ClickHouse changes every scope recorded in it."""
    set_query_tag("authority.migrate.fingerprint")
    recorded: dict[str, dict[Scope, tuple[str, str]]] = {}
    for r in await pg.fetch(
        "SELECT org, namespace, partition_id, fingerprint, parts "
        "FROM loom.authority_mover_scopes WHERE source_table = $1",
        table,
    ):
        recorded.setdefault(r["partition_id"], {})[(r["org"], r["namespace"])] = (
            r["fingerprint"],
            r["parts"],
        )
    out = Pass()
    current = await _part_sets(ch, table)
    for partition in sorted(set(current) | set(recorded)):
        before = recorded.get(partition, {})
        parts = current.get(partition)
        if (
            parts is not None
            and before
            and all(p == parts and f.startswith(f"{FORM}:") for f, p in before.values())
        ):
            for scope, (fingerprint, _parts) in before.items():
                out.rows[scope] = out.rows.get(scope, 0) + row_count(fingerprint)
            continue
        now = await _partition_fingerprints(ch, table, partition, threads) if parts else {}
        out.parts[partition] = parts or ""
        out.scopes[partition] = now
        for scope, fingerprint in now.items():
            out.rows[scope] = out.rows.get(scope, 0) + row_count(fingerprint)
        for scope in set(now) | set(before):
            if now.get(scope) != before.get(scope, (None, None))[0]:
                out.changed.add(scope)
    return out


# ---- the copy ---------------------------------------------------------------------------


def _sha_text(raw: Any) -> str:
    """A `FixedString(64)` hash as text, without the NUL padding of a shorter value."""
    text = raw.decode("ascii", "replace") if isinstance(raw, bytes) else str(raw or "")
    return text.rstrip("\x00")


def stored_row(ch_row: Mapping[str, Any]) -> dict[str, Any]:
    """A `loom.memory` or `loom.memory_versions` row as the Postgres authority stores it:
    the columns a writer sets, in their insert forms, encoded and sparse as a commit
    stores them (`pg_memory.encode_row`, `sparse_row`)."""
    missing = set(MEMORY_PERSISTED_COLS) - set(ch_row)
    if missing:
        raise RuntimeError(f"the ClickHouse row lacks {sorted(missing)}")
    row = {c: ch_row[c] for c in MEMORY_PERSISTED_COLS}
    row["content_sha256"] = _sha_text(row["content_sha256"])
    # ClickHouse reads `Array(UUID)` as UUIDs; a writer's row holds their text.
    row["conflict_with"] = [str(i) for i in row["conflict_with"] or []]
    # A writer stores the value's own JSON text there for a dict value, else "{}".
    value = str(row.get("value") or "")
    row["value_json"] = value if isinstance(parse_memory_value(value), dict) else "{}"
    return pg_memory.sparse_row(pg_memory.encode_row(row))


def digest(record: Mapping[str, Any]) -> int:
    """One copied row's hash in the canonical form the copy and the read-back share:
    sorted-key JSON, a time as its UTC instant, a UUID as text."""

    def plain(v: Any) -> Any:
        if isinstance(v, datetime):
            return (v if v.tzinfo else v.replace(tzinfo=UTC)).astimezone(UTC).isoformat()
        return str(v) if isinstance(v, UUID) else v

    text = json.dumps({k: plain(v) for k, v in record.items()}, sort_keys=True, default=str)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:16], "big")


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def committed_at(stored: Mapping[str, Any]) -> datetime:
    """A migrated revision's commit time: its version, nanoseconds since the epoch."""
    return _EPOCH + timedelta(microseconds=int(stored["version"]) // 1000)


def revision(stored: Mapping[str, Any], seq: int) -> dict[str, Any]:
    """The `loom.memory_revisions` row a migrated version becomes. The payload is kept
    only where the payload clearing pass keeps it (`pg_memory.CLEARABLE` excludes a
    user's profile versions); ClickHouse's history holds every other one. The typed
    metadata columns are what the table's trigger derives from the payload, so a
    cleared revision has them too."""
    profile = stored.get("agent") == "-" and stored.get("memory_type") == "profile"
    return {
        "seq": seq,
        "user_id": stored["user_id"],
        "memory_id": str(stored["memory_id"]),
        "version": int(stored["version"]),
        "content_sha256": stored["content_sha256"],
        "actor": stored["actor"],
        "source_class": stored["source_class"],
        "committed_at": committed_at(stored),
        "row": dict(stored) if profile else None,
        "audit": MIGRATED_AUDIT,
        "agent": stored.get("agent") or "",
        "session_id": stored.get("session_id") or "",
        "memory_key": stored.get("memory_key") or "",
        "status": stored.get("status") or "active",
        "redacted_at": stored.get("redacted_at"),
        "redaction_reason": stored.get("redaction_reason") or "",
    }


def head(stored: Mapping[str, Any]) -> dict[str, Any]:
    """The `loom.memory_current` row a merged head becomes, without its `seq`, which the
    insert takes from the head's revision."""
    return {
        **{c: stored[c] for c in ("agent", "user_id", "session_id", "memory_key")},
        "memory_id": str(stored["memory_id"]),
        "version": int(stored["version"]),
        "content_sha256": stored["content_sha256"],
        "row": dict(stored),
    }


REVISION_COLUMNS = (
    "seq",
    "user_id",
    "memory_id",
    "version",
    "content_sha256",
    "actor",
    "source_class",
    "committed_at",
    "row",
    "audit",
    "agent",
    "session_id",
    "memory_key",
    "status",
    "redacted_at",
    "redaction_reason",
)
HEAD_COLUMNS = (
    "agent",
    "user_id",
    "session_id",
    "memory_key",
    "memory_id",
    "version",
    "content_sha256",
    "row",
)

_REVISION_TYPES = {
    "seq": "bigint",
    "memory_id": "uuid",
    "version": "bigint",
    "committed_at": "timestamptz",
    "row": "jsonb",
    "audit": "jsonb",
}

_INSERT_REVISIONS = (
    f"INSERT INTO loom.memory_revisions (org, namespace, {', '.join(REVISION_COLUMNS)}) "
    "SELECT $1, $2, * FROM unnest("
    + ", ".join(
        f"${i}::{_REVISION_TYPES.get(c, 'text')}[]" for i, c in enumerate(REVISION_COLUMNS, 3)
    )
    + ")"
)

# The scope's heads, read from ClickHouse before its revisions, wait in a temporary
# table until the revisions are in: a head then always finds its revision, since a
# write's revision lands with its head (`loom.memory_versions_mv`) and the revisions are
# read later. A head that still finds none was written between the two reads' sight of
# the tables; the copy rolls back and counts as a failed verification.
_HEADS_TEMP = (
    "CREATE TEMPORARY TABLE mover_heads (agent text, user_id text, session_id text, "
    "memory_key text, memory_id uuid, version bigint, content_sha256 text, row jsonb) "
    "ON COMMIT DROP"
)
_STAGE_HEADS = (
    "INSERT INTO mover_heads SELECT * FROM unnest($1::text[], $2::text[], $3::text[], "
    "$4::text[], $5::uuid[], $6::bigint[], $7::text[], $8::jsonb[])"
)
_HEAD_REVISION = (
    "r.org = $1 AND r.memory_id = h.memory_id AND r.namespace = $2 "
    "AND r.version = h.version AND r.agent = h.agent AND r.user_id = h.user_id "
    "AND r.session_id = h.session_id AND r.memory_key = h.memory_key"
)
_UNMATCHED_HEADS = (
    "SELECT count(*) FROM mover_heads h WHERE NOT EXISTS "
    f"(SELECT 1 FROM loom.memory_revisions r WHERE {_HEAD_REVISION})"
)
_INSERT_HEADS = (
    "INSERT INTO loom.memory_current (org, namespace, agent, user_id, session_id, memory_key, "
    "memory_id, version, seq, content_sha256, row) "
    "SELECT $1, $2, h.agent, h.user_id, h.session_id, h.memory_key, h.memory_id, h.version, "
    "r.seq, h.content_sha256, h.row FROM mover_heads h "
    f"JOIN loom.memory_revisions r ON {_HEAD_REVISION}"
)


class Torn(Exception):
    """A scope's copy read a head whose revision it did not read."""


def _columns(rows: list[dict[str, Any]], names: Iterable[str]) -> list[list[Any]]:
    return [[r[c] for r in rows] for c in names]


async def _pages(
    ch: Any, table: str, scope: Scope, order: str, threads: int
) -> AsyncIterator[list[dict[str, Any]]]:
    """A scope's rows of `table` FINAL in `order`, a page at a time, keyset-paginated on
    `order`'s columns."""
    params: dict[str, Any] = {
        "org": scope[0],
        "ns": scope[1],
        "limit": PAGE_ROWS,
        "threads": threads,
    }
    after = ""
    keys = [c.strip() for c in order.split(",")]
    while True:
        page = await ch.query_all(
            f"SELECT * FROM loom.{table} FINAL WHERE org = {{org:String}} "
            f"AND namespace = {{ns:String}}{after} ORDER BY {order} LIMIT {{limit:UInt32}} "
            "SETTINGS max_threads = {threads:UInt32}",
            params=params,
        )
        if not page:
            return
        yield page
        if len(page) < PAGE_ROWS:
            return
        last = page[-1]
        for i, k in enumerate(keys):
            params[f"k{i}"] = last[k]
        after = (
            f" AND ({order}) > ("
            + ", ".join(f"{{k{i}:{_KEY_TYPES[k]}}}" for i, k in enumerate(keys))
            + ")"
        )


_KEY_TYPES = {
    "agent": "String",
    "user_id": "String",
    "session_id": "String",
    "memory_key": "String",
    "version": "UInt64",
    "memory_id": "UUID",
}


@dataclass
class Copied:
    """What a scope's copy read from ClickHouse: its row counts and the sum of their
    `digest`s, heads and revisions apart."""

    heads: int = 0
    revisions: int = 0
    head_digest: int = 0
    revision_digest: int = 0


async def copy_scope(
    ch: Any,
    scope: Scope,
    recorded: Mapping[tuple[str, str], tuple[str, str]],
    threads: int,
) -> Copied:
    """Replace the scope's heads and revisions in Postgres with ClickHouse's, in one
    transaction, with its mover rows: `recorded` maps each recomputed (table, partition)
    to this scope's (fingerprint, part set) there, read before this copy. A recomputed
    partition where the scope has no rows any more loses its row. Raises `Torn`, having
    written nothing, when a head's revision was not among the revisions read."""
    org, namespace = scope
    out = Copied()
    set_query_tag("authority.migrate.copy")
    async with pg.transaction() as conn:
        for table in ("memory_current", "memory_revisions"):
            await conn.execute(
                f"DELETE FROM loom.{table} WHERE org = $1 AND namespace = $2", org, namespace
            )
        await conn.execute(_HEADS_TEMP)
        heads = _pages(ch, "memory", scope, "agent, user_id, session_id, memory_key", threads)
        async for page in heads:
            batch = [head(stored_row(raw)) for raw in page]
            await conn.execute(_STAGE_HEADS, *_columns(batch, HEAD_COLUMNS))
            out.heads += len(batch)
            out.head_digest += sum(digest(h) for h in batch)
        seq = 0
        async for page in _pages(ch, "memory_versions", scope, "version, memory_id", threads):
            batch = []
            for raw in page:
                seq += 1
                batch.append(revision(stored_row(raw), seq))
            await conn.execute(
                _INSERT_REVISIONS, org, namespace, *_columns(batch, REVISION_COLUMNS)
            )
            out.revisions += len(batch)
            out.revision_digest += sum(digest(r) for r in batch)
        unmatched = await conn.fetchval(_UNMATCHED_HEADS, org, namespace)
        if unmatched:
            raise Torn(f"{unmatched} heads were read without their revision")
        await conn.execute(_INSERT_HEADS, org, namespace)
        keys = [k for k, (fingerprint, _parts) in recorded.items() if fingerprint]
        await conn.execute(
            "DELETE FROM loom.authority_mover_scopes WHERE org = $1 AND namespace = $2 "
            "AND (source_table, partition_id) IN "
            "(SELECT * FROM unnest($3::text[], $4::text[]))",
            org,
            namespace,
            [t for t, _p in recorded],
            [p for _t, p in recorded],
        )
        await conn.execute(
            "INSERT INTO loom.authority_mover_scopes "
            "(org, namespace, source_table, partition_id, fingerprint, parts) "
            "SELECT $1, $2, * FROM unnest($3::text[], $4::text[], $5::text[], $6::text[])",
            org,
            namespace,
            [t for t, _p in keys],
            [p for _t, p in keys],
            [recorded[k][0] for k in keys],
            [recorded[k][1] for k in keys],
        )
    return out


async def verify_scope(scope: Scope, copied: Copied) -> list[str]:
    """What the Postgres copy of `scope` gets wrong, read back after its commit: the rows
    hash as the ones the copy read from ClickHouse, each head's seq is a revision of the
    same memory and version, and no delivery is owed."""
    org, namespace = scope
    problems: list[str] = []
    revisions = await pg.fetch(
        f"SELECT {', '.join(REVISION_COLUMNS)} FROM loom.memory_revisions "
        "WHERE org = $1 AND namespace = $2",
        org,
        namespace,
    )
    heads = await pg.fetch(
        f"SELECT {', '.join(HEAD_COLUMNS)} FROM loom.memory_current "
        "WHERE org = $1 AND namespace = $2",
        org,
        namespace,
    )
    if (len(heads), len(revisions)) != (copied.heads, copied.revisions):
        problems.append(
            f"{len(heads)} heads and {len(revisions)} revisions read back, "
            f"{copied.heads} and {copied.revisions} copied"
        )
    elif sum(digest(dict(r)) for r in revisions) != copied.revision_digest:
        problems.append("the revisions read back hash differently from the ones copied")
    elif sum(digest(dict(h)) for h in heads) != copied.head_digest:
        problems.append("the heads read back hash differently from the ones copied")
    orphans = await pg.fetchval(
        "SELECT count(*) FROM loom.memory_current c WHERE c.org = $1 AND c.namespace = $2 "
        "AND NOT EXISTS (SELECT 1 FROM loom.memory_revisions r WHERE r.org = c.org "
        "AND r.namespace = c.namespace AND r.seq = c.seq AND r.memory_id = c.memory_id "
        "AND r.version = c.version)",
        org,
        namespace,
    )
    if orphans:
        problems.append(f"{orphans} heads point at no revision of their memory and version")
    if await pg.fetchval(
        "SELECT 1 FROM loom.memory_deliveries WHERE org = $1 AND namespace = $2 LIMIT 1",
        org,
        namespace,
    ):
        problems.append("a delivery is owed")
    return problems


# ---- a pass -----------------------------------------------------------------------------


@dataclass
class Report:
    """One pass: the scopes that changed in each table, the scopes copied and the rows
    they held, and how long it took."""

    changed: dict[str, int] = field(default_factory=dict)
    scopes: int = 0
    rows: int = 0
    seconds: float = 0.0

    @property
    def rate(self) -> float:
        return self.rows / self.seconds if self.seconds else 0.0


async def fingerprints(ch: Any, threads: int) -> dict[str, Pass]:
    return {table: await fingerprint_pass(ch, table, threads) for table in FINGERPRINTED}


def _recorded_for(
    scope: Scope, passes: Mapping[str, Pass]
) -> dict[tuple[str, str], tuple[str, str]]:
    """The scope's (fingerprint, part set) in each recomputed partition: an empty
    fingerprint where it has no rows there now."""
    return {
        (table, partition): (now.get(scope, ""), p.parts[partition])
        for table, p in passes.items()
        for partition, now in p.scopes.items()
    }


async def _settle_parts(passes: Mapping[str, Pass]) -> None:
    """Record the part set each recomputed partition was read at for the scopes whose
    fingerprint there did not change, so the next pass skips the partition."""
    for table, p in passes.items():
        for partition, parts in p.parts.items():
            await pg.execute(
                "UPDATE loom.authority_mover_scopes SET parts = $3 "
                "WHERE source_table = $1 AND partition_id = $2 AND parts <> $3",
                table,
                partition,
                parts,
            )


async def precopy(ch: Any, threads: int) -> Report:
    """One pre-copy pass: fingerprint every table, then copy and verify each scope that
    changed. A scope failing verification `VERIFY_TRIES` times in a row stops the run."""
    started = time.monotonic()
    passes = await fingerprints(ch, threads)
    report = Report(changed={t: len(p.changed) for t, p in passes.items()})
    changed = sorted(set().union(*(p.changed for p in passes.values())))
    for scope in changed:
        for attempt in range(1, VERIFY_TRIES + 1):
            try:
                copied = await copy_scope(ch, scope, _recorded_for(scope, passes), threads)
                problems = await verify_scope(scope, copied)
            except Torn as e:
                problems = [str(e)]
            if not problems:
                break
            log.warning("scope %s/%s failed verification (%s)", *scope, "; ".join(problems))
            # Its mover rows go, so the next pass copies it again whatever happens here.
            await pg.execute(
                "DELETE FROM loom.authority_mover_scopes WHERE org = $1 AND namespace = $2",
                *scope,
            )
            if attempt == VERIFY_TRIES:
                raise Refused(
                    f"scope {scope[0]}/{scope[1]} failed verification {VERIFY_TRIES} times: "
                    + "; ".join(problems)
                )
        report.scopes += 1
        report.rows += copied.heads + copied.revisions
    await _settle_parts(passes)
    report.seconds = time.monotonic() - started
    return report


PASS_EVENT = "authority.migrate.precopy"


async def record_pass(ch: Any, report: Report) -> None:
    """The pass's `authority_mover` event in `loom.agent_events`, whose rate `--status`
    predicts the window from."""
    from server.core.ch_writes import batched_insert_settings
    from server.observability.events import AgentEvent

    event = AgentEvent(
        ts=datetime.now(UTC).replace(tzinfo=None),
        org="-",
        namespace="-",
        agent="authority_mover",
        user_id="-",
        session_id="-",
        operation=PASS_EVENT,
        request_id="",
        latency_ms=int(report.seconds * 1000),
        success=True,
        kind="worker",
        args={
            "scopes": str(report.scopes),
            "rows": str(report.rows),
            **{f"changed_{t}": str(n) for t, n in report.changed.items()},
        },
    )
    await ch.insert("loom.agent_events", [event.to_row()], settings=batched_insert_settings())


@dataclass
class Status:
    """What a pass would copy now, and how long the last pass's rate predicts it takes."""

    changed: dict[str, int]
    rows: int
    fingerprint_seconds: float
    last_rate: float | None

    @property
    def predicted_seconds(self) -> float | None:
        if not self.last_rate:
            return None
        return self.fingerprint_seconds + self.rows / self.last_rate


async def status(ch: Any, threads: int) -> Status:
    """A read-only fingerprint pass: the scopes changed since their last copy, the rows
    they hold now, and the window the last pass's rate predicts."""
    if not await pg.fetchval("SELECT to_regclass('loom.authority_mover_scopes') IS NOT NULL"):
        raise Refused("no pre-copy pass has run: start with `loom authority migrate --precopy`")
    started = time.monotonic()
    passes = await fingerprints(ch, threads)
    elapsed = time.monotonic() - started
    changed = set().union(*(p.changed for p in passes.values()))
    # A changed scope is copied whole: every row it holds in every partition.
    rows = sum(n for p in passes.values() for scope, n in p.rows.items() if scope in changed)
    last = await ch.query_one(
        "SELECT args['rows'] AS rows, latency_ms FROM loom.agent_events "
        "WHERE org = '-' AND namespace = '-' AND agent = 'authority_mover' "
        "AND operation = {op:String} AND toUInt64OrZero(args['rows']) > 0 "
        "ORDER BY ts DESC LIMIT 1",
        params={"op": PASS_EVENT},
    )
    rate = None
    if last and int(last["latency_ms"]) > 0 and int(last["rows"] or 0) > 0:
        rate = int(last["rows"]) / (int(last["latency_ms"]) / 1000)
    return Status(
        changed={t: len(p.changed) for t, p in passes.items()},
        rows=rows,
        fingerprint_seconds=elapsed,
        last_rate=rate,
    )
