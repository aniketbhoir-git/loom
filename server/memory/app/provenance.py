"""The writing principal a memory row is stamped with: the request's token,
else the enclosing pipeline stage's actor. It reads the request's auth
context, so it lives in app; the source-class rules and the pipeline actor
are server.memory.domain.provenance."""

from __future__ import annotations

from typing import TYPE_CHECKING

from server.memory.domain import trust
from server.memory.domain.provenance import pipeline_actor_var, source_class_for

if TYPE_CHECKING:
    from server.memory.api.models_crud import MemorySetInput


def writer_actor(fallback: str = "") -> str:
    """The writing principal as `kind:subject`, kind from the token; then the
    pipeline actor of the enclosing stage (`pipeline_actor`); then `fallback`."""
    # Lazy: server.auth.context pulls in authz → operations → handlers, and
    # the handlers import this module at load time.
    from server.auth.context import current_auth

    auth = current_auth()
    if auth is None:
        return pipeline_actor_var.get() or fallback or ""
    subject = str(getattr(auth, "subject", "") or "")
    if not subject:
        return pipeline_actor_var.get() or fallback or ""
    return trust.actor_for(subject, is_service_account=bool(auth.is_service_account))


def label_actor() -> str:
    """The principal an agent's usage label (`used`, `evidence`, `harm`) is stamped
    with: the token's actor, '-' with no auth. Never '', which marks the server's own
    usage events, so a caller's retraction never reaches them. Case-folded
    (`trust.fold_principal`): a subject is one principal in any case, so
    `run.retract_credit` and a user erasure match the spellings, folded the same way,
    exactly and through the `actor` index."""
    return trust.fold_principal(writer_actor() or "-")


def set_source_class(input: MemorySetInput) -> str:
    """The source class a `memory.set` commit stamps: from the op and its source trace,
    the server's own trace (`MemorySetInput._trace`) standing in for the caller's; the
    body may only downgrade it to external or imported."""
    return source_class_for(
        default="asserted",
        requested=input.source_class,
        source_trace=input._trace or input.source_trace,
    )
