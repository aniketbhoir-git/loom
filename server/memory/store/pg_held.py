"""Held writes under the Postgres authority (`loom.memory_held_writes`).

A `memory.set` or `memory.update_by_id` whose embedding failed, or whose admission
check kept moving past `pg_admission_deadline_ms`, is stored here instead of answering
503: not a revision, with no delivery, so no publisher sends it and no read serves its
value. `hold` stores one under the same scope locks a commit takes, so an erasure of
its scope either deletes it or runs after it; its answer is the idempotency key's in
the same transaction, so a retry replays it. A verdict later replaces `held`, and the
request is cleared then (docs/architecture/storage-authority.md#held-writes).
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from server.core import idempotency, pg
from server.memory.store import pg_memory, refusals
from server.memory.store.pg_memory import SUPERSEDE_HELD, IdempotencyFenced
from server.memory.store.rows import IdentityKey
from server.settings import settings

# The advisory lock of an org's holds (`$1`, the org): the bounds are counted under it.
_HOLD_LOCK = "hashtextextended('loom.held/' || $1::text, 0)"

_KEY_COLUMNS = ("org", "namespace", "agent", "user_id", "session_id", "memory_key")
_KEY = "org = $1 AND namespace = $2 AND agent = $3 AND user_id = $4 AND session_id = $5 "
_KEY += "AND memory_key = $6"


@dataclass(frozen=True)
class HeldWrite:
    """A write to hold: its key, the op and its validated input, the writer's claims and
    the provenance its commit stamps, the hash of its value and why it is held."""

    key: IdentityKey
    operation: str
    request: Mapping[str, Any]
    principal: Mapping[str, Any]
    actor: str
    source_class: str
    content_sha256: str
    reason: str
    # The head version the write read, for a revision of it (memory.update_by_id): held
    # only while that head is the key's, as its commit would check.
    over_version: int | None = None


@dataclass(frozen=True)
class Held:
    held_id: str
    held_at: datetime


async def hold(write: HeldWrite, answer: Mapping[str, Any]) -> Held | None:
    """Store `write` and, when the request claimed an idempotency key, `answer` as that
    key's answer. None, with nothing stored, past a bound (`pg_held_writes_per_namespace`,
    `pg_held_writes_per_org`) or when the head a revision read is no longer the key's:
    the write answers the error it failed with. Raises IdempotencyFenced when a retry
    took the key over."""
    org, namespace, agent, user_id, session_id, memory_key = write.key
    held_id = str(uuid.uuid4())
    async with pg.transaction() as conn:
        await pg_memory.bound_lock_waits(conn)
        # The scope's admission locks, which an erasure of it holds alone while it runs,
        # then the namespace's generation, which a redaction updates: neither runs
        # beside a hold, so each deletes or refuses the held writes stored before it.
        await refusals.lock_postgres(
            conn, [{"org": org, "namespace": namespace, "user_id": user_id}]
        )
        await conn.execute(
            "SELECT 1 FROM loom.scope_generations WHERE org = $1 AND scope = $2 FOR SHARE",
            org,
            namespace,
        )
        # Text an erasure refused, or a scope an unfinished erasure may reach, refuses the
        # hold as it would the commit.
        value = write.request.get("value")
        if value is not None:
            policy_row = dict(zip(_KEY_COLUMNS, write.key, strict=True))
            await refusals.check_postgres(conn, [refusals.content_policy_row(policy_row, value)])
        await conn.execute(f"SELECT pg_advisory_xact_lock({_HOLD_LOCK})", org)
        counts = await conn.fetchrow(
            "SELECT (SELECT count(*) FROM (SELECT 1 FROM loom.memory_held_writes "
            "  WHERE org = $1 AND namespace = $2 AND verdict = 'held' LIMIT $3) n) AS ns, "
            "(SELECT count(*) FROM (SELECT 1 FROM loom.memory_held_writes "
            "  WHERE org = $1 AND verdict = 'held' LIMIT $4) o) AS org",
            org,
            namespace,
            settings.pg_held_writes_per_namespace,
            settings.pg_held_writes_per_org,
        )
        if (
            counts["ns"] >= settings.pg_held_writes_per_namespace
            or counts["org"] >= settings.pg_held_writes_per_org
        ):
            return None
        base = await conn.fetchrow(
            f"SELECT seq, memory_id, version FROM loom.memory_current WHERE {_KEY}",
            *write.key,
        )
        if write.over_version is not None and (
            base is None or int(base["version"]) != write.over_version
        ):
            return None
        held_at = await conn.fetchval(
            "INSERT INTO loom.memory_held_writes (org, held_id, namespace, agent, user_id, "
            "session_id, memory_key, operation, request, principal, actor, source_class, "
            "content_sha256, base_seq, memory_id, reason) "
            "VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16) "
            "RETURNING held_at",
            org,
            uuid.UUID(held_id),
            namespace,
            agent,
            user_id,
            session_id,
            memory_key,
            write.operation,
            _json(write.request),
            _json(write.principal),
            write.actor,
            write.source_class,
            write.content_sha256,
            int(base["seq"]) if base else 0,
            base["memory_id"] if base else None,
            write.reason,
        )
        claim = idempotency.claim_of(write.operation)
        if claim is not None:
            stored = await conn.fetchval(
                "UPDATE loom.idempotency SET state = 'done', status_code = 200, "
                "response_body = $4, response_headers = '{}', lease_until = NULL "
                "WHERE org = $1 AND key_hash = $2 AND lease_token = $3 AND state = 'running' "
                "RETURNING 1",
                *claim,
                _json({**answer, "held_id": held_id}),
            )
            if stored is None:
                raise IdempotencyFenced()
    return Held(held_id=held_id, held_at=held_at)


async def forget(org: str, namespace: str, user_id: str, session_id: str, memory_key: str) -> None:
    """Supersede the key's held writes under `user_id` and `session_id`, any agent's: a
    delete of a key with no head forgets them as a delete of its head does
    (`pg_memory.commit_versions`)."""
    if pg.unstorable((org, namespace, user_id, session_id, memory_key)):
        return
    async with pg.transaction() as conn:
        await pg_memory.bound_lock_waits(conn)
        await refusals.lock_postgres(
            conn, [{"org": org, "namespace": namespace, "user_id": user_id}]
        )
        await conn.execute(
            SUPERSEDE_HELD, [org], [namespace], [user_id], [session_id], [memory_key]
        )


async def status(org: str, held_id: str) -> dict[str, Any] | None:
    """The held write `held_id` of `org` and its verdict, without its request; None for
    an id that names none."""
    try:
        hid = uuid.UUID(held_id)
    except ValueError:
        return None
    if pg.unstorable(org):
        return None
    row = await pg.fetchrow(
        "SELECT held_id::text AS held_id, namespace, agent, user_id, session_id, memory_key, "
        "operation, content_sha256, reason, held_at, verdict, verdict_at, revision, detail "
        "FROM loom.memory_held_writes WHERE org = $1 AND held_id = $2",
        org,
        hid,
    )
    return None if row is None else dict(row)


async def newest_held(key: IdentityKey, *, any_agent: bool = False) -> dict[str, Any] | None:
    """The newest write still held for `key`, or None; with `any_agent`, under any agent
    of the key's user and session."""
    if pg.unstorable(key):
        return None
    args: list[Any] = list(key)
    where = _KEY
    if any_agent:
        args.pop(2)
        where = "org = $1 AND namespace = $2 AND user_id = $3 AND session_id = $4 "
        where += "AND memory_key = $5"
    row = await pg.fetchrow(
        "SELECT held_id::text AS held_id, held_at, content_sha256, operation "
        f"FROM loom.memory_held_writes WHERE {where} AND verdict = 'held' "
        "ORDER BY held_at DESC LIMIT 1",
        *args,
    )
    return None if row is None else dict(row)


def _json(value: Mapping[str, Any]) -> Any:
    """Through JSON once: a datetime or an enum in the value becomes its text."""
    return json.loads(json.dumps(value, default=str))
