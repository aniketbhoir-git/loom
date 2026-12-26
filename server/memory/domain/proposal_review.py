"""Exact review permits for proposal activation at the storage commit boundary."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from server.core.errors import AuthInsufficientError
from server.core.hashing import served_row_value, sha256_value
from server.core.naming import key_names, target_of

_permits: ContextVar[frozenset[tuple[Any, ...]]] = ContextVar(
    "proposal_review_permits", default=frozenset()
)
_PENDING = frozenset({"proposed"})
_Key = tuple[str, str, str, str, str, str]  # `rows.IdentityKey`
_SERVED = frozenset({"active", "conflicted"})


def row_field(row: Any, name: str) -> Any:
    return row.get(name) if isinstance(row, Mapping) else getattr(row, name, None)


def row_identity(row: Any) -> tuple[str, ...]:
    """The identity key of a row, as the store reads heads by it (`rows.identity_key`): an
    empty name is its own, and only a column the row lacks reads as '-'."""
    named = (
        row_field(row, c)
        for c in ("org", "namespace", "agent", "user_id", "session_id", "memory_key")
    )
    return tuple("-" if name is None else str(name) for name in named)


def rule_scope(row: Any) -> tuple[str, str]:
    """The (org, namespace) whose rules judge `row`. A derived shadow has none of its own:
    its rows answer to its target's."""
    return str(row_field(row, "org")), target_of(str(row_field(row, "namespace")))


def other_name(key: tuple[str, ...]) -> _Key:
    """The identity key `key` has under the other of its two names: a target's under the
    derived shadow, and a shadow's under the target."""
    org, namespace, agent, user_id, session_id, memory_key = key
    [other] = (name for name in key_names(namespace) if name != namespace)
    return org, other, agent, user_id, session_id, memory_key


def served_sha256(row: Any) -> str:
    """The hash of the value the row serves, never the stored `content_sha256` column."""
    return sha256_value(served_row_value(row) if isinstance(row, Mapping) else row.value)


def _stamp(row: Any) -> tuple[Any, ...]:
    return (
        *row_identity(row),
        str(row_field(row, "memory_id")),
        int(row_field(row, "version") or 0),
        str(row_field(row, "content_sha256") or ""),
        served_sha256(row),
    )


def pending_review(row: Any) -> bool:
    if row is None:
        return False
    flag = row_field(row, "requires_review")
    status = row_field(row, "status")
    # Native history and snapshots written before the flag cannot distinguish a
    # rejected proposal from another rejection; require review for that legacy case.
    return bool((flag if flag is not None else status == "rejected") or status in _PENDING)


@contextmanager
def reviewed_changes(heads: Sequence[Any], rows: Sequence[Mapping[str, Any]]) -> Iterator[None]:
    """Only the authenticated review handler grants these exact head-to-row writes."""
    token = _permits.set(
        frozenset((_stamp(head), _stamp(row)) for head, row in zip(heads, rows, strict=True))
    )
    try:
        yield
    finally:
        _permits.reset(token)


def permitted(head: Any, row: Any) -> bool:
    """Whether the review handler granted this exact write of `row` over `head`."""
    return head is not None and (_stamp(head), _stamp(row)) in _permits.get()


def enforce_review(rows: Sequence[Mapping[str, Any]], current: Mapping[Any, Any]) -> None:
    """No ordinary writer can activate pending content or discard its review state."""
    heads = {row_identity(head): head for head in current.values() if head is not None}
    for row in rows:
        head = heads.get(row_identity(row))
        pending = pending_review(head)
        clears = pending and not pending_review(row)
        serves = (
            (pending or pending_review(row))
            and row_field(row, "status") in _SERVED
            and row_field(row, "tombstoned_at") is None
        )
        if (clears or serves) and not permitted(head, row):
            raise AuthInsufficientError(
                "An independent human administrator must approve this proposal "
                "before it can be served."
            )
