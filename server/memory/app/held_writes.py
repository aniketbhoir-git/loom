"""Holding a write instead of refusing it, under the Postgres authority.

The `memory.set` and `memory.update_by_id` ops (never an in-process caller of the write
path, which needs its commit) hold a write that failed in one of two ways: its embedder
was unreachable (EmbedderUnreachableError), or its admission check kept moving past
`pg_admission_deadline_ms` (AdmissionDeadlineError, memory.set's only). The write is
stored in `loom.memory_held_writes` (`pg_held.hold`) and answers `admission: "held"`
with its `held_id`; reads serve what the key held before, and `memory.held_status`
answers what became of it. A dry run, a write without the Postgres authority, one
while either bound is 0 (the default) and one past a bound is not held: it answers the
error it failed with.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from server.core import pg
from server.core.errors import EmbedderUnreachableError
from server.core.hashing import sha256_value
from server.memory.api.models_crud import (
    MemoryHeldStatusInput,
    MemoryHeldStatusOutput,
    MemorySetInput,
    MemorySetOutput,
    MemoryUpdateByIdInput,
    MemoryUpdateByIdOutput,
)
from server.memory.app import provenance as app_provenance
from server.memory.store import pg_held
from server.memory.store.pg_memory import AdmissionDeadlineError
from server.settings import settings

# What a write may be held on; any other failure, another contention included, answers
# as it did. memory.update_by_id reaches no deadline: it is held on its embedder only.
HOLDABLE: tuple[type[Exception], ...] = (AdmissionDeadlineError, EmbedderUnreachableError)


def reason(error: Exception) -> str:
    return "embedder_unreachable" if isinstance(error, EmbedderUnreachableError) else "deadline"


def holding() -> bool:
    """Whether this deployment holds writes: the Postgres authority, with both bounds
    above 0."""
    return (
        pg.enabled()
        and settings.pg_held_writes_per_namespace > 0
        and settings.pg_held_writes_per_org > 0
    )


def _principal() -> dict[str, Any]:
    """The writer's claims, as the token carried them: what the admission checks again."""
    from server.auth.context import current_auth

    auth = current_auth()
    return {} if auth is None else dataclasses.asdict(auth)


async def hold_set(input: MemorySetInput, error: Exception) -> MemorySetOutput:
    """Hold `input`, a memory.set that failed with `error`, or raise `error` when it
    cannot be held."""
    if not holding() or input.dry_run:
        raise error
    sha = sha256_value(input.value)
    answer = MemorySetOutput(
        version=0,
        namespace=input.namespace,
        memory_key=input.memory_key,
        content_sha256=sha,
        admission="held",
    )
    write = pg_held.HeldWrite(
        key=(
            input.org,
            input.namespace,
            input.agent,
            input.user_id,
            input.session_id,
            input.memory_key,
        ),
        operation="memory.set",
        request=input.model_dump(mode="json"),
        principal=_principal(),
        actor=app_provenance.writer_actor(),
        source_class=app_provenance.set_source_class(input),
        content_sha256=sha,
        reason=reason(error),
    )
    held = await pg_held.hold(write, answer.model_dump(mode="json"))
    if held is None:
        raise error
    answer.held_id = held.held_id
    return answer


async def hold_update_by_id(
    input: MemoryUpdateByIdInput, head: Any, error: Exception
) -> MemoryUpdateByIdOutput:
    """Hold `input`, a memory.update_by_id of `head` that failed with `error`, under
    `head`'s key, or raise `error` when it cannot be held."""
    if not holding():
        raise error
    sha = sha256_value(input.value) if input.value is not None else ""
    answer = MemoryUpdateByIdOutput(updated=False, content_sha256=sha, admission="held")
    write = pg_held.HeldWrite(
        key=(
            input.org,
            head.namespace,
            head.agent,
            head.user_id,
            head.session_id,
            head.memory_key,
        ),
        operation="memory.update_by_id",
        request=input.model_dump(mode="json"),
        principal=_principal(),
        actor=app_provenance.writer_actor(fallback=str(head.actor or "")),
        source_class=str(head.source_class or ""),
        content_sha256=sha,
        reason=reason(error),
        over_version=int(head.version),
    )
    held = await pg_held.hold(write, answer.model_dump(mode="json"))
    if held is None:
        raise error
    answer.held_id = held.held_id
    return answer


async def handle_memory_held_status(input: MemoryHeldStatusInput) -> MemoryHeldStatusOutput:
    """What became of a held write. Addressed by an org-wide id: a write outside the
    caller's namespaces or read scope answers as one that does not exist."""
    from server.auth.authz import row_in_scope
    from server.identity.app.request_scope import request_scope
    from server.identity.domain.read_scope import row_in_read_scope
    from server.operations.base import Role

    row = await pg_held.status(input.org, input.held_id) if pg.enabled() else None
    if row is None:
        return MemoryHeldStatusOutput(found=False)
    if not await row_in_scope(input.org, row["namespace"], Role.VIEWER):
        return MemoryHeldStatusOutput(found=False)
    if not row_in_read_scope(request_scope(), row["user_id"], row["session_id"]):
        return MemoryHeldStatusOutput(found=False)
    revision = row["revision"] or {}
    return MemoryHeldStatusOutput(
        found=True,
        held_id=row["held_id"],
        status=row["verdict"],
        namespace=row["namespace"],
        memory_key=row["memory_key"],
        operation=row["operation"],
        content_sha256=row["content_sha256"],
        reason=row["reason"],
        held_at=row["held_at"],
        decided_at=row["verdict_at"],
        memory_id=str(revision.get("memory_id") or ""),
        version=int(revision.get("version") or 0),
        detail=row["detail"],
    )
