"""A lock is a write-time invariant: another write's refines / newest_wins /
repair retirement never supersedes a locked row (read_only refuses any
change, no_delete refuses consolidate-away). CH-free."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pytest

import server.memory.store.lifecycle as lc
from server.memory.domain.lock import refuses_cross_key_retirement, refuses_retirement
from server.memory.store.rows import MemoryRow, build_memory_version_row, identity_key
from tests.unit.memory_store import heads_from


def _row(mid: str, **kw: Any) -> MemoryRow:
    return MemoryRow(
        memory_id=mid,
        org="o",
        namespace="ns",
        agent="a",
        user_id="-",
        session_id="-",
        memory_key=f"k-{mid}",
        memory_type="semantic",
        value="v",
        confidence=1.0,
        version=7,
        pinned=False,
        created_at=datetime(2026, 9, 24),
        expires_at=None,
        **kw,
    )


class _CH:
    def __init__(self, heads=()) -> None:
        self.inserted: list[tuple[str, list[dict[str, Any]]]] = []
        self.heads = {identity_key(row): build_memory_version_row(row) for row in heads}

    async def query_all(self, sql: str, params: Any = None) -> list[dict[str, Any]]:
        return [self.heads[key] for key in (params or {}).get("keys", []) if key in self.heads]

    async def insert(self, table: str, rows: list[dict[str, Any]], settings: Any = None) -> None:
        self.inserted.append((table, rows))


@pytest.mark.asyncio
async def test_supersede_leaves_a_locked_victim_live_in_both_tables(monkeypatch) -> None:
    heads = {
        "free": _row("free"),
        "ro": _row("ro", lock_mode="read_only"),
        "nd": _row("nd", lock_mode="no_delete"),
        "lapsed": _row("lapsed", lock_mode="read_only", lock_until=datetime(2000, 1, 1)),
    }

    async def _get(
        mid: str,
        *,
        org: str,
        namespace: str | None = None,
        ch: Any = None,
        scope: Any = None,
        strong: bool = False,
    ) -> MemoryRow | None:
        return heads.get(mid)

    embedded: list[str] = []

    async def _reemit(items: Any, *, ch: Any = None) -> int:
        embedded.extend(key[5] for key, _ in items)
        return 0

    async def _mirror(rows: Any, *, ch: Any = None, **_: Any) -> None:
        embedded.extend(r["memory_key"] for r in rows)

    monkeypatch.setattr(lc, "heads_by_ids", heads_from(_get))
    monkeypatch.setattr(lc, "reemit_embedding_rows_for_keys", _reemit)
    monkeypatch.setattr(lc, "mirror_status_to_embeddings", _mirror)
    victims = [
        {
            "memory_id": mid,
            "namespace": "ns",
            "agent": "a",
            "user_id": "-",
            "session_id": "-",
            "memory_key": f"k-{mid}",
            "superseded_by": "new",
        }
        for mid in heads
    ]
    ch = _CH(heads.values())
    n = await lc.supersede_duplicates("o", victims, ch=ch, skip=refuses_retirement, namespace="ns")
    written = {r["memory_id"] for _, rows in ch.inserted for r in rows}
    assert written == {"free", "lapsed"} and n == 2
    assert sorted(embedded) == ["k-free", "k-lapsed"]  # locked rows stay live in recall too


def test_refuses_retirement_follows_the_lock_in_force() -> None:
    later = datetime.now() + timedelta(days=1)
    assert refuses_retirement(_row("a", lock_mode="read_only"))
    assert refuses_retirement(_row("b", lock_mode="no_delete", lock_until=later))
    assert not refuses_retirement(_row("c"))
    assert not refuses_retirement(_row("d", lock_mode="no_delete", lock_until=datetime(2000, 1, 1)))


def test_a_definition_is_refused_by_the_retirements_its_rule_covers() -> None:
    shared = _row("e").model_copy(update={"agent": "-", "memory_type": "definition"})
    private = _row("f").model_copy(update={"memory_type": "definition", "session_id": "s1"})
    # Every automatic retirement leaves the namespace-wide row; one judged against another
    # key leaves any definition, its private copies included.
    assert refuses_retirement(shared) and not refuses_retirement(private)
    assert refuses_cross_key_retirement(shared) and refuses_cross_key_retirement(private)
    assert not refuses_cross_key_retirement(_row("g"))
