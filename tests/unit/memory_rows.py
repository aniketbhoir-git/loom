"""A loom.memory row as the full FINAL projection returns it, for stubs of the
readers that hydrate full rows (`memory_rows_by_identity_keys`, `get_by_key`), and as
the locate of a bulk key read answers it (`bulk_located`); and a row as a Postgres writer
stores it, sealed under `CONTENT_KEY` (`sealed`), for stubs of the Postgres reads."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# The content key the stubs of Postgres reads seal their rows under.
CONTENT_KEY = bytes(32)


def projection_row(
    *,
    org: str,
    namespace: str,
    agent: str = "-",
    user_id: str = "-",
    session_id: str = "-",
    **cols: Any,
) -> dict[str, Any]:
    """Every persisted column (schema defaults, then `cols`), plus the
    projection's `value_text` alias."""
    from server.memory import store as mr

    base = mr.MemoryRow.from_snapshot(
        {
            "memory_key": cols.get("memory_key", "k"),
            "agent": agent,
            "user_id": user_id,
            "session_id": session_id,
        },
        org=org,
        namespace=namespace,
    )
    row = mr.build_memory_version_row(
        base, **{k: v for k, v in cols.items() if k in mr.MEMORY_PERSISTED_COLS}
    )
    row["value_text"] = row["value"]
    return row


def memory_head(*, org: str, namespace: str, **cols: Any) -> Any:
    """The `MemoryRow` a head read returns for `projection_row(...)`."""
    from server.memory import store as mr

    return mr._hydrate(projection_row(org=org, namespace=namespace, **cols))


def bulk_located(row: Mapping[str, Any]) -> dict[str, Any]:
    """`row` as the locate of `get_many_by_keys` answers it: the columns it locates a head
    by and `created_at`, without the value the fetch then reads by `(memory_id, version)`."""
    from server.memory.store.reads import _LOCATE_COLUMNS

    columns = (*(c.strip() for c in _LOCATE_COLUMNS.split(",")), "created_at")
    return {c: row[c] for c in columns}


def sealed(row: Mapping[str, Any], key: bytes = CONTENT_KEY) -> dict[str, Any]:
    """`row` as a Postgres writer stores it: its content sealed under `key`."""
    from server.memory.domain.sealed_memory import seal_row

    return seal_row(row, key)
