"""Keyed, by-id and Postgres memory reads take their namespace condition from `label_scope`.

Under a request whose scope leaves out rows of the namespace (a removal entry lapsed and
the reader does not hold it), a read of one key or one id tests `reach_removed` where
versions are resolved (a FINAL WHERE, an `argMax` HAVING), and names the namespaces
alone where it runs before them (a PREWHERE, a locate without FINAL, a fetch of located
versions). A read that loads heads and filters them in Python applies `admits`; a
Postgres head read binds the condition beside its other terms. A write that goes above a
key's head, or refuses or scrubs by it, reads it whatever its caller may read.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

from server.core import label_scope, naming, pg
from server.core.hashing import sha256_value
from server.core.label_scope import LabelScope
from server.identity.domain.read_scope import WHOLE_NAMESPACE
from server.memory.api.models_crud import MemorySetInput
from server.memory.app import conflicts
from server.memory.domain.head_row import TYPED_HEAD_FIELDS
from server.memory.domain.search_types import RowKey
from server.memory.store import Identity, conflict_candidates, dedup, history, pg_memory
from server.memory.store import conflicts as conflicts_repo
from server.memory.store import reads as memory_reads
from server.memory.store.rows import _hydrate, version_over
from tests.unit.ch_fake import RecordingCH
from tests.unit.memory_rows import CONTENT_KEY, projection_row, sealed

ORG, NS = "acme", "team"
ENTRY = "finance#0:default_label"
HIDING = LabelScope(targets=(NS,), unheld={NS: (ENTRY,)})
TESTS = "NOT hasAny(reach_removed, {ls_u0:Array(String)})"
NAMES = "namespace IN {lk_n:Array(String)}"
MID = "00000000-0000-0000-0000-000000000001"


@pytest.fixture
def hiding(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[str, tuple[str, ...]]]]:
    """A loader whose scope of the namespace leaves out the rows carrying `ENTRY`; the
    (org, targets) of every call it answers."""
    asked: list[tuple[str, tuple[str, ...]]] = []

    async def load(org: str, targets: tuple[str, ...] | None) -> LabelScope:
        asked.append((org, tuple(targets or ())))
        return replace(HIDING, targets=targets)

    monkeypatch.setattr(label_scope, "_loader", load)
    yield asked


def _identity(agent: str = "bot") -> Identity:
    return Identity(org=ORG, namespace=NS, agent=agent, user_id="-", session_id="-")


def _before_and_after(sql: str) -> tuple[str, str]:
    """A statement's PREWHERE and what follows it."""
    before, after = sql.split("PREWHERE", 1)[1].split("\n        WHERE", 1)
    return before, after


async def test_a_key_read_tests_the_removals_after_the_merge(
    hiding: list[tuple[str, tuple[str, ...]]],
) -> None:
    """Fails when `get_by_key` tests a removal in its PREWHERE, where an older version that
    lacks it would answer for the key, or serves a row the scope leaves out."""
    ch = RecordingCH(strict=False)
    assert await memory_reads.get_by_key(_identity(), "k", scope=WHOLE_NAMESPACE, ch=ch) is None
    (statement,) = ch.calls
    before, after = _before_and_after(statement.sql)
    assert NAMES in before and "reach_removed" not in before
    assert TESTS in after and "{ns:String}" not in statement.sql
    assert statement.params["lk_n"] == [NS] and statement.params["ls_u0"] == [ENTRY]
    assert hiding == [(ORG, (NS,))]


async def test_an_id_read_locates_by_names_and_tests_the_removals_on_the_head(
    hiding: list[tuple[str, tuple[str, ...]]],
) -> None:
    ch = RecordingCH().on(
        "SELECT created_at, memory_key", [{"created_at": "2026-01-01 00:00:00", "memory_key": "k"}]
    )
    ch.on("PREWHERE", [])
    got = await memory_reads.get_by_id(MID, scope=WHOLE_NAMESPACE, org=ORG, namespace=NS, ch=ch)
    assert got is None
    locate, head = ch.calls
    assert NAMES in locate.sql and "reach_removed" not in locate.sql
    before, after = _before_and_after(head.sql)
    assert NAMES in before and "reach_removed" not in before and TESTS in after


async def test_a_bulk_key_read_fetches_its_located_versions_by_names_alone(
    hiding: list[tuple[str, tuple[str, ...]]],
) -> None:
    row = projection_row(org=ORG, namespace=NS, memory_key="k", agent="bot")
    head = {c: row[c] for c in ("memory_id", "version", "agent", "user_id", "session_id")}
    head |= {"memory_key": "k", "created_at": row["created_at"]}
    ch = RecordingCH().on("FROM loom.memory FINAL", [head]).on("FROM loom.memory\n", [row])
    got = await memory_reads.get_many_by_keys(_identity(), ["k"], scope=WHOLE_NAMESPACE, ch=ch)
    assert [r.memory_key for r in got] == ["k"]
    locate, fetch = ch.calls
    assert TESTS in locate.sql
    assert NAMES in fetch.sql and "reach_removed" not in fetch.sql
    assert fetch.params["lk_n"] == [NS] and "ns" not in fetch.params


async def test_the_newest_version_of_an_id_is_judged_in_the_having(
    hiding: list[tuple[str, tuple[str, ...]]],
) -> None:
    """Fails when a status or version read by id tests a removal before `argMax` picks
    the newest version, which brings back a version a hidden head replaced."""
    ch = RecordingCH(strict=False)
    await memory_reads.statuses_by_ids(ORG, NS, [MID], scope=WHOLE_NAMESPACE, ch=ch)
    await memory_reads.versions_by_ids(ORG, NS, [MID], scope=WHOLE_NAMESPACE, ch=ch)
    assert len(ch.calls) == 2
    for statement in ch.calls:
        grouped, having = statement.sql.split("HAVING", 1)
        assert "argMax(reach_removed, version) AS reach_removed" in grouped
        assert TESTS in having and "reach_removed, {" not in grouped
        assert NAMES in grouped.split("PREWHERE", 1)[1]


async def test_heads_read_by_id_leave_out_what_the_scope_hides(
    hiding: list[tuple[str, tuple[str, ...]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A serving read by id applies `admits` after the heads are resolved; the write
    path's read keeps every head, so a rewrite never skips a row it was asked for."""
    other = "00000000-0000-0000-0000-000000000002"
    heads = {
        MID: SimpleNamespace(namespace=NS, reach_removed=[ENTRY], label_set_id=0),
        other: SimpleNamespace(namespace=NS, reach_removed=[], label_set_id=0),
    }

    async def resolved(*_a: Any, **_k: Any) -> dict[str, Any]:
        return heads

    monkeypatch.setattr(memory_reads, "_clickhouse_heads_by_ids", resolved)
    assert list(await memory_reads.heads_by_ids(ORG, NS, [MID, other])) == [other]
    assert list(await memory_reads.heads_by_ids_for_write(ORG, NS, [MID, other])) == [MID, other]


async def test_a_status_recompute_reads_every_kind_row(
    hiding: list[tuple[str, tuple[str, ...]]],
) -> None:
    """Fails when the rows a hypothesis's status is derived from are read through the
    caller's label scope, so the status a write sets depends on who wrote last."""
    ch = RecordingCH(strict=False)
    await memory_reads.kind_heads(ORG, NS, ["k"], scope=WHOLE_NAMESPACE, ch=ch)
    await memory_reads.kind_heads_for_write(ORG, NS, ["k"], ch=ch)
    served, written = ch.calls
    assert TESTS in served.sql
    assert TESTS not in written.sql and "(namespace = {ls_t0:String})" in written.sql
    assert hiding == [(ORG, (NS,))]


async def test_the_heads_of_an_id_are_judged_by_their_own_namespace(
    hiding: list[tuple[str, tuple[str, ...]]],
) -> None:
    def head(namespace: str, removed: list[str]) -> dict[str, Any]:
        return {
            "namespace": namespace,
            "id": MID,
            "deleted_at": None,
            "head_status": "active",
            "redacted": False,
            "reach_removed": removed,
            "label_set_id": 0,
        }

    ch = RecordingCH().on("argMax(memory_id", [head(NS, [ENTRY]), head("other", [])])
    heads = await memory_reads.live_heads(ORG, [MID], strong=False, ch=ch)
    assert [h.namespace for h in heads] == ["other"]
    # The org-wide scope leaves rows out, so the heads carry their label columns.
    (statement,) = ch.calls
    assert "argMax(reach_removed, version) AS reach_removed" in statement.sql
    assert sorted(hiding) == [(ORG, ()), (ORG, ("other",)), (ORG, (NS,))]


async def test_an_id_resolved_in_an_org_that_leaves_nothing_out_reads_no_label_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when the id resolution behind a read by id selects the label columns for a
    caller whose org-wide scope leaves no row out, or judges its heads by scopes loaded
    after that one, under either authority: that scope alone decides, and leaves out
    only a shadow's head."""
    asked: list[tuple[str, ...] | None] = []

    async def load(org: str, targets: tuple[str, ...] | None) -> LabelScope:
        asked.append(targets)
        return LabelScope(targets=targets)

    monkeypatch.setattr(label_scope, "_loader", load)
    heads = [
        {"namespace": ns, "id": MID, "deleted_at": None, "head_status": "active"}
        for ns in (NS, naming.shadow_of(NS))
    ]
    ch = RecordingCH().on("argMax(memory_id", [h | {"redacted": False} for h in heads])
    assert await memory_reads.namespaces_of_id(ORG, MID, strong=True, ch=ch) == [NS]
    # The shadow's head is read again under its target's names, as a read of the target
    # reads it, and neither statement selects a label column.
    assert len(ch.calls) == 2
    for statement in ch.calls:
        assert "reach_removed" not in statement.sql and "label_set_id" not in statement.sql
    calls: list[str] = []

    async def fetch(sql: str, *args: Any) -> list[Any]:
        calls.append(sql)
        return [
            {"namespace": h["namespace"], "memory_id": MID, "deleted_at": None}
            | {"head_status": "active", "redacted": False}
            for h in heads
        ]

    monkeypatch.setattr(pg, "enabled", lambda: True)
    monkeypatch.setattr(pg, "fetch", fetch)
    assert await memory_reads.namespaces_of_id(ORG, MID, strong=True) == [NS]
    assert len(calls) == 2
    assert not any("reach_removed" in sql or "label_set_id" in sql for sql in calls)
    # Beside the org-wide scope, only the target's is loaded, for the shadow head's read.
    assert asked == [None, (NS,), None, (NS,)]


@pytest.mark.parametrize("unheld", [{}, {"other": (ENTRY,)}], ids=["plain", "narrowed"])
async def test_an_id_resolution_serves_no_shadow_head(
    unheld: dict[str, tuple[str, ...]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when the id resolution behind a read by id resolves an id to a shadow whose
    label set its target's scope may read, in an org that holds a removal the caller
    lacks or in one that holds none: an org-wide read serves no shadow row, so the answer
    must not hang on an unrelated removal."""
    shadow = naming.shadow_of(NS)

    async def load(org: str, targets: tuple[str, ...] | None) -> LabelScope:
        if targets is None:
            return LabelScope(targets=None, unheld=unheld)
        mine = {t: e for t, e in unheld.items() if t in targets}
        return LabelScope(targets=targets, unheld=mine, shadows={shadow: (5,)})

    monkeypatch.setattr(label_scope, "_loader", load)
    heads = [
        {"namespace": ns, "id": MID, "deleted_at": None, "head_status": "active"}
        | {"redacted": False, "reach_removed": [], "label_set_id": 5}
        for ns in (NS, shadow)
    ]
    ch = RecordingCH().on("argMax(memory_id", heads)
    assert await memory_reads.namespaces_of_id(ORG, MID, strong=True, ch=ch) == [NS]


async def test_both_authorities_resolve_an_id_in_the_same_namespaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when the Postgres heads of an id are read in other namespaces than the
    ClickHouse statement names, so an id held in a readable shadow resolves under one
    authority alone."""
    shadow = naming.shadow_of(NS)

    async def load(org: str, targets: tuple[str, ...] | None) -> LabelScope:
        return LabelScope(targets=targets, shadows={shadow: (5,)})

    monkeypatch.setattr(label_scope, "_loader", load)
    ch = RecordingCH(strict=False)
    await memory_reads.live_heads(ORG, [MID], [NS], strong=False, ch=ch)
    (statement,) = ch.calls
    assert statement.params[label_scope.names_param()] == [NS, shadow]
    calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(sql: str, *args: Any) -> list[Any]:
        calls.append((sql, args))
        return []

    monkeypatch.setattr(pg, "enabled", lambda: True)
    monkeypatch.setattr(pg, "fetch", fetch)
    await memory_reads.live_heads(ORG, [MID], [NS], strong=False)
    ((_sql, args),) = calls
    assert [NS] in args and shadow in args and [5] in args


async def test_an_id_in_a_capped_shadow_resolves_for_a_request_holding_its_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when the heads of an id are read without the entries a shadow row carries: in
    a shadow whose label sets the loader could not read whole, a head is judged by the
    entries the request holds, so a row a search serves would resolve to no namespace and
    a read by id of it would answer as missing. The store answers the columns the
    statement names alone. One carrying an entry the request does not hold resolves to
    none."""
    shadow = naming.shadow_of(NS)
    held = f"{NS}#1"
    head: dict[str, Any] = {
        "namespace": shadow,
        "id": MID,
        "deleted_at": None,
        "head_status": "active",
        "redacted": False,
        "reach_removed": [],
        "label_set_id": label_scope.label_identity([held], 0),
        "input_namespaces": [held],
    }

    async def load(org: str, targets: tuple[str, ...] | None) -> LabelScope:
        admit = label_scope.AdmitContext(allowed=frozenset({held}))
        return LabelScope(targets=targets, capped=frozenset({shadow}), admit=admit)

    def named(sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        return [{c: v for c, v in head.items() if re.search(rf"\b{c}\b", sql)}]

    monkeypatch.setattr(label_scope, "_loader", load)
    ch = RecordingCH().on("argMax(memory_id", named)
    assert await memory_reads.namespaces_of_id(ORG, MID, strong=True, ch=ch) == [NS]
    head["input_namespaces"] = [held, "other#1"]
    head["label_set_id"] = label_scope.label_identity([held, "other#1"], 0)
    assert await memory_reads.namespaces_of_id(ORG, MID, strong=True, ch=ch) == []


async def test_successor_keys_are_found_by_names_and_the_removals_tested_on_the_heads(
    hiding: list[tuple[str, tuple[str, ...]]],
) -> None:
    """Fails when the successor read tests a removal before the merge, where an older version
    that lacks it would name a successor the scope leaves out."""
    ch = RecordingCH(strict=False)
    row = RowKey(NS, "bot", "-", "-", "k")
    await dedup.superseded_successors(ORG, [row], scope=WHOLE_NAMESPACE, ch=ch)
    (statement,) = ch.calls
    replaced, successors = statement.sql.split("LEFT JOIN", 1)
    before, after = successors.split("PREWHERE", 1)[1].split("\n            WHERE", 1)
    assert NAMES in before and "reach_removed" not in before
    assert TESTS in replaced and TESTS in after


async def test_a_pooled_row_is_scoped_by_its_target(
    hiding: list[tuple[str, tuple[str, ...]]],
) -> None:
    """Fails when a dedupe read of the rows a search pooled scopes a shadow's row by the
    shadow's name, where a read by id scopes it by its target."""
    shadow = naming.shadow_of(NS)
    row = RowKey(shadow, "bot", "-", "-", "k")
    ch = RecordingCH(strict=False)
    await dedup.status_by_rows(ORG, [row], scope=WHOLE_NAMESPACE, ch=ch)
    await dedup.superseded_successors(ORG, [row], scope=WHOLE_NAMESPACE, ch=ch)
    await dedup.canonical_rows_by_ids(ORG, [shadow], [MID], scope=WHOLE_NAMESPACE, ch=ch)
    await dedup.live_ids_in_scope(ORG, [shadow], [MID], scope=WHOLE_NAMESPACE, ch=ch)
    assert hiding == [(ORG, (NS,))] * 4


async def test_a_postgres_read_of_pooled_ids_is_scoped_by_their_target(
    hiding: list[tuple[str, tuple[str, ...]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fetch(sql: str, *args: Any) -> list[Any]:
        return []

    monkeypatch.setattr(pg, "fetch", fetch)
    shadow = naming.shadow_of(NS)
    await pg_memory.keys_by_ids(ORG, [shadow], [MID], scope=WHOLE_NAMESPACE)
    await pg_memory.active_heads_by_ids(ORG, [shadow], [MID], scope=WHOLE_NAMESPACE)
    assert hiding == [(ORG, (NS,))] * 2


async def test_the_postgres_search_reads_of_the_heads_bind_the_condition(
    hiding: list[tuple[str, tuple[str, ...]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a Postgres read that decides what a search serves (a document's head, a
    chunk's heads and parent, a pooled row's status, the usage rows) reads a head the
    request's scope leaves out; a redaction's read of the chunk heads keeps every head."""
    calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(sql: str, *args: Any) -> list[Any]:
        calls.append((sql, args))
        return []

    monkeypatch.setattr(pg, "fetch", fetch)
    await pg_memory.duplicate_status(ORG, [RowKey(NS, "bot", "-", "-", "k")], scope=WHOLE_NAMESPACE)
    await pg_memory.live_versions(ORG, [(NS, "bot", "-", "-", "k", "", 1, "")])
    await pg_memory.chunk_heads(ORG, [(NS, "bot", "-", "k")])
    await pg_memory.parent_heads(ORG, NS, [("bot", "-", "-", "k")], ["k"])
    await pg_memory.usage_rows(ORG, [NS], ["k"])
    assert len(calls) == 5
    for sql, args in calls:
        assert "?|" in sql and [ENTRY] in args and [NS] in args, sql
    calls.clear()
    await pg_memory.chunk_heads(ORG, [(NS, "bot", "-", "k")], servable=False)
    ((sql, args),) = calls
    assert "?|" not in sql and [ENTRY] not in args


async def test_a_history_reads_each_version_under_the_condition(
    hiding: list[tuple[str, tuple[str, ...]]],
) -> None:
    ch = RecordingCH(strict=False)
    assert await history.list_history(_identity(), "k", scope=WHOLE_NAMESPACE, ch=ch) == []
    (statement,) = ch.calls
    assert statement.sql.count(TESTS) == 2  # memory_versions, and the unmerged rows
    assert "{ns:String}" not in statement.sql


async def test_the_conflict_listing_fetches_values_by_names_alone(
    hiding: list[tuple[str, tuple[str, ...]]],
) -> None:
    located = {
        "memory_id": MID,
        "version": 1,
        "conflict_with": [],
        "sensitivity": "normal",
        "memory_key": "k",
    }
    ch = RecordingCH().on("FROM loom.memory FINAL", [located]).on("value\n", [])
    rows = await conflicts_repo.list_conflicted(ORG, NS, scope=WHOLE_NAMESPACE, ch=ch)
    assert [r["memory_id"] for r in rows] == [MID]
    listing, fetch = ch.calls
    assert TESTS in listing.sql
    assert NAMES in fetch.sql and "reach_removed" not in fetch.sql


@pytest.mark.parametrize("hides", [False, True])
async def test_a_conflict_names_no_peer_the_scope_hides_under_the_whole_namespace(
    hides: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a reader of the whole namespace is served the id of a peer its label
    scope leaves out, or is not told that one was left out; with nothing to leave out, the
    peers are named with no statement."""
    hidden, readable = MID, "00000000-0000-0000-0000-000000000002"

    async def load(org: str, targets: tuple[str, ...] | None) -> LabelScope:
        return replace(HIDING, targets=targets) if hides else LabelScope(targets=targets)

    monkeypatch.setattr(label_scope, "_loader", load)
    located = {
        "memory_id": "00000000-0000-0000-0000-000000000003",
        "version": 1,
        "conflict_with": [hidden, readable],
        "sensitivity": "high",
        "memory_key": "k",
    }
    ch = RecordingCH().on("FROM loom.memory FINAL", [located])
    ch.on("GROUP BY namespace, memory_id", [{"mid": readable}])
    (row,) = await conflicts_repo.list_conflicted(ORG, NS, scope=WHOLE_NAMESPACE, ch=ch)
    named = [readable] if hides else [hidden, readable]
    assert (row["conflict_with"], row["conflict_with_hidden"]) == (named, hides)
    assert [TESTS in c.sql for c in ch.calls[1:]] == ([True] if hides else [])


@pytest.mark.parametrize("hides", [False, True])
async def test_a_proposal_names_no_conflicting_peer_the_scope_hides_under_the_whole_namespace(
    hides: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when `memory.proposals` serves a reader of the whole namespace the id of a
    conflicting peer its label scope leaves out; with nothing to leave out, the peers are
    named with no statement."""
    from server.memory.api.models_proposals import MemoryProposal
    from server.memory.app import proposals_ops

    hidden, readable = MID, "00000000-0000-0000-0000-000000000002"

    async def load(org: str, targets: tuple[str, ...] | None) -> LabelScope:
        return replace(HIDING, targets=targets) if hides else LabelScope(targets=targets)

    monkeypatch.setattr(label_scope, "_loader", load)
    page = [MemoryProposal(memory_key="k", memory_id=MID, conflict_with=[hidden, readable])]
    ch = RecordingCH().on("GROUP BY namespace, memory_id", [{"mid": readable}])
    await proposals_ops._keep_visible_conflicts(ch, ORG, NS, page, WHOLE_NAMESPACE)
    assert page[0].conflict_with == ([readable] if hides else [hidden, readable])
    assert [TESTS in c.sql for c in ch.calls] == ([True] if hides else [])


async def test_a_duplicate_names_no_canonical_the_scope_hides(
    hiding: list[tuple[str, tuple[str, ...]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when `memory.dedup_list` serves the id of a canonical the caller's label scope
    leaves out; its duplicates, which the caller reads, are still listed."""
    from server.core import ch as ch_module
    from server.memory import store as memory_repo
    from server.memory.api.models_graph import MemoryDedupListInput
    from server.memory.app.dedup import handle_memory_dedup_list

    readable = "00000000-0000-0000-0000-000000000002"
    dup = ("00000000-0000-0000-0000-000000000003", "k", "bot", datetime(2026, 1, 1), 1)
    clusters = [
        dedup.DuplicateCluster(canonical_id=canonical, dup_count=1, dups=(dup,))
        for canonical in (MID, readable)
    ]

    async def found(*_a: Any, **_k: Any) -> list[dedup.DuplicateCluster]:
        return clusters

    ch = RecordingCH().on("GROUP BY namespace, memory_id", [{"mid": readable}])
    ch.on(
        "LIMIT 1 BY memory_id",
        [{"mid": readable, "memory_key": "canon", "agent": "bot", "version": 1}],
    )
    monkeypatch.setattr(memory_repo, "find_duplicate_clusters", found)
    monkeypatch.setattr(ch_module, "get_client", lambda: ch)
    out = await handle_memory_dedup_list(MemoryDedupListInput(org=ORG, namespace=NS))
    assert [(c.canonical_id, c.canonical_key, c.dup_count) for c in out.clusters] == [
        ("", "", 1),
        (readable, "canon", 1),
    ]
    assert not any(c.bulk_revision for c in out.clusters)
    statement, refs = ch.calls
    assert TESTS in statement.sql and statement.params["ids"] == [MID, readable]
    assert TESTS in refs.sql and refs.params["ids"] == [readable]


def test_every_peer_statement_carries_the_condition_where_versions_are_resolved() -> None:
    """Fails when a conflict check's statement keeps a namespace term of its own, or tests
    a removal in a PREWHERE."""
    params: dict[str, Any] = {}
    stage_a = label_scope.fill(conflict_candidates._peer_candidates_sql(32), HIDING, params)
    stage_b = label_scope.fill(conflict_candidates._PEER_ROWS_SQL, HIDING, params)
    pinned = label_scope.fill(conflict_candidates.pinned_peers_sql(), HIDING, params)
    for sql in (stage_a, stage_b, pinned):
        assert "/*" not in sql and "{ns:String}" not in sql
    assert TESTS in stage_a
    before, after = stage_b.split("PREWHERE", 1)[1].split("WHERE", 1)
    assert NAMES in before and "reach_removed" not in before and TESTS in after
    assert pinned.count("NOT hasAny(m.reach_removed, {ls_u0:Array(String)})") == 2
    assert TESTS in pinned  # the pinned rows' vectors
    assert params["ls_u0"] == [ENTRY] and params["lk_n"] == [NS]


async def test_a_shared_copy_check_prunes_by_names_and_tests_the_vectors(
    hiding: list[tuple[str, tuple[str, ...]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a promotion's check against the shared copies drops the namespace prune
    on `loom.shared`, which holds no label column, or reads a vector row the scope hides."""
    ch = RecordingCH(strict=False)

    async def threshold(*_a: Any, **_k: Any) -> float:
        return 0.9

    monkeypatch.setattr(conflicts, "get_client", lambda: ch)
    monkeypatch.setattr(conflicts, "_resolve_threshold", threshold)
    await conflicts.check_against_shared(
        org=ORG, namespace=NS, target_key="k", memory_type="semantic", embedding=[0.1, 0.2]
    )
    (statement,) = ch.calls
    assert "s.namespace IN {lk_n:Array(String)}" in statement.sql
    assert "NOT hasAny(e.reach_removed, {ls_u0:Array(String)})" in statement.sql
    assert statement.params["lk_n"] == [NS] and hiding == [(ORG, (NS,))]


async def test_the_peer_heads_leave_out_what_the_scope_hides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def head(key: str, removed: list[str]) -> dict[str, Any]:
        return {
            "namespace": NS,
            "agent": "bot",
            "user_id": "-",
            "session_id": "-",
            "memory_key": key,
            "memory_id": str(uuid.uuid4()),
            "memory_type": "semantic",
            "value": "v",
            "status": "active",
            "reach_removed": removed,
            "label_set_id": 0,
        }

    async def heads_by_keys(keys: list[Any]) -> dict[Any, dict[str, Any]]:
        return {k: head(k[-1], [ENTRY] if k[-1] == "hidden" else []) for k in keys}

    monkeypatch.setattr(pg_memory, "heads_by_keys", heads_by_keys)
    monkeypatch.setattr(conflicts, "_live_peer", lambda _h: True)
    candidates = [
        {"namespace": NS, "agent": "bot", "user_id": "-", "session_id": "-", "memory_key": key}
        for key in ("hidden", "shown")
    ]
    params = {"org": ORG, "ns": NS, "mt": "semantic"}
    rows = await conflicts._peer_heads(params, candidates, HIDING)
    assert [r["memory_key"] for r in rows] == ["shown"]


SHADOW = naming.shadow_of(NS)


def _peer(namespace: str, **more: Any) -> dict[str, Any]:
    """A live peer row of key `k`, its value naming its namespace."""
    return {
        "org": ORG,
        "namespace": namespace,
        "agent": "bot",
        "user_id": "-",
        "session_id": "-",
        "memory_key": "k",
        "memory_id": f"id-{namespace}",
        "memory_type": "semantic",
        "status": "active",
        "value": f"v {namespace}",
        "pinned": 0,
        "run_id": "-",
        "valid_at": None,
        "tags": [],
        "scope_tags": [],
        "sensitivity": "",
        "redacted_at": None,
        "tombstoned_at": None,
        "label_set_id": 7 if namespace == SHADOW else 0,
        "reach_removed": [],
        **more,
    }


class _PeerCH:
    """Stage A finds key `k` in the target and in its shadow; stage B answers each
    identity it is asked for with that namespace's row."""

    async def query_all(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "{ids:Array(Tuple" in sql:
            return [_peer(n) for n, *_rest in params["ids"]]
        if "loom.memory_embeddings" in sql:
            ident = {"agent": "bot", "user_id": "-", "session_id": "-", "memory_key": "k"}
            return [
                {"namespace": NS, **ident, "dist": 0.1},
                {"namespace": SHADOW, **ident, "dist": 0.2},
            ]
        raise AssertionError(f"unexpected statement: {sql[:80]}")


@pytest.mark.parametrize("from_heads", [False, True])
async def test_a_peer_pairs_only_with_the_row_of_its_own_namespace(
    monkeypatch: pytest.MonkeyPatch, from_heads: bool
) -> None:
    """Fails when the conflict check pairs a candidate with its row by agent, user, session
    and key alone: once the scope admits a readable shadow beside the target, as for a write
    of the shadow's label set, the shadow's row of the same identity would stand for the
    target's, or the other way round."""
    from server.memory.domain.fact_scope import EVERYWHERE_KEY

    async def load(_org: str, targets: tuple[str, ...] | None) -> LabelScope:
        return LabelScope(targets=targets, shadows={SHADOW: (7,)})

    async def heads_by_keys(keys: list[tuple[str, ...]]) -> dict[Any, dict[str, Any]]:
        return {k: _peer(k[1]) for k in keys}

    async def serving(*_a: Any) -> str:
        return "exact"

    monkeypatch.setattr(label_scope, "_loader", load)
    monkeypatch.setattr(pg_memory, "heads_by_keys", heads_by_keys)
    monkeypatch.setattr(conflicts, "_serving_method", serving)
    params = {"org": ORG, "ns": NS, "mt": "semantic", "self_key": "me"}
    params |= {"emb": [0.1, 0.2], "max_dist": 0.3, "dim": 2}
    rows = await conflicts.nearest_peer_rows(
        _PeerCH(), params, write_scope=EVERYWHERE_KEY, from_heads=from_heads, label_set_id=7
    )
    assert [(r["namespace"], r["value"], r["dist"]) for r in rows] == [
        (NS, f"v {NS}", 0.1),
        (SHADOW, f"v {SHADOW}", 0.2),
    ]


async def test_a_gap_revision_the_scope_hides_joins_no_verdict(
    hiding: list[tuple[str, tuple[str, ...]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a Postgres write's verdict, reached again over the revisions committed
    since its peers were read, takes a revision the caller's label scope leaves out as a
    peer, which the peer read itself would have left out."""
    from server.memory.app import pg_admission
    from server.memory.domain.fact_scope import EVERYWHERE_KEY
    from server.memory.store.rows import identity_key

    gap = [
        _peer(NS, memory_key=key, memory_id=str(uuid.uuid4()), version=3, reach_removed=removed)
        for key, removed in (("hidden", [ENTRY]), ("shown", []))
    ]
    for row in gap:
        pg_admission.remember(identity_key(row), 3, [1.0, 0.0])

    async def committed(*_a: Any) -> tuple[int, list[dict[str, Any]]]:
        return 7, gap

    async def measure(*args: Any, **_k: Any) -> list[list[float] | None]:
        return [[1.0, 0.0] for _ in args[3]]

    monkeypatch.setattr(pg_admission, "_gap", committed)
    monkeypatch.setattr(pg_admission, "_measure", measure)
    out = await pg_admission.absorb(
        captured={},
        moved={},
        org=ORG,
        namespace=NS,
        memory_type="semantic",
        memory_key="mine",
        embedding=[1.0, 0.0],
        max_distance=0.3,
        peers=[],
        user_id="-",
        write_scope=EVERYWHERE_KEY,
        deadline=1234.5,
    )
    assert out is not None and [r["memory_key"] for r in out[1]] == ["shown"]
    assert hiding == [(ORG, (NS,))]


async def test_a_postgres_key_read_binds_the_condition_beside_its_terms(
    hiding: list[tuple[str, tuple[str, ...]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetchrow(sql: str, *args: Any) -> None:
        calls.append((sql, args))

    async def fetch(sql: str, *args: Any) -> list[Any]:
        calls.append((sql, args))
        return []

    monkeypatch.setattr(pg, "fetchrow", fetchrow)
    monkeypatch.setattr(pg, "fetch", fetch)
    key = (ORG, NS, "bot", "-", "-", "k")
    assert await pg_memory.head_by_key(key, scope=WHOLE_NAMESPACE) is None
    assert await pg_memory.head_by_id(MID, scope=WHOLE_NAMESPACE, org=ORG, namespace=NS) is None
    assert len(calls) == 2
    for sql, args in calls:
        assert "?|" in sql and "namespace = $" not in sql.replace("namespace = ANY", "")
        assert [ENTRY] in args and [NS] in args
    # A write's read of the head names the key's namespace and leaves no row out.
    calls.clear()
    assert await pg_memory.head_by_key(key, scope=WHOLE_NAMESPACE, for_write=True) is None
    ((sql, args),) = calls
    assert "?|" not in sql and [NS] in args and [ENTRY] not in args
    assert hiding == [(ORG, (NS,))] * 2


async def test_a_write_reads_the_head_whatever_its_caller_may_read(
    hiding: list[tuple[str, tuple[str, ...]]],
) -> None:
    """Fails when the head read of a write that refuses or scrubs by it consults the
    caller's label scope: a hidden head would read as absent to it."""
    ch = RecordingCH(strict=False)
    await memory_reads.get_by_key_for_write(_identity(), "k", ch=ch)
    (statement,) = ch.calls
    assert "hasAny(reach_removed" not in statement.sql
    assert "(namespace = {ls_t0:String})" in statement.sql
    assert hiding == []


_OWN = {"value": "old", "content_sha256": sha256_value("old")}
_LOCK = {
    "lock_mode": "read_only",
    "lock_reason": "release freeze",
    "locked_by": "human:alice",
    "lock_until": datetime(2099, 1, 1),
}


@pytest.mark.parametrize("version, refusal", [(7, None), (6, "LOCKED")])
async def test_a_redaction_is_refused_by_a_head_its_caller_cannot_read(
    hiding: list[tuple[str, tuple[str, ...]]],
    monkeypatch: pytest.MonkeyPatch,
    version: int,
    refusal: str | None,
) -> None:
    """Fails when `memory.redact` reads the key's head through the caller's label scope: a
    head the scope leaves out would read as absent, so its live version would be scrubbed
    and its lock would not refuse the scrub of an older one. Its 423 names none of the
    lock's reason, locker or expiry, as memory.set's over such a head names none."""
    from server.memory.app import curation
    from server.memory.store.history import HistoryTarget

    head = _hidden_head(**_LOCK) | {"lock_mode": "no_delete"}
    ch = RecordingCH().on(
        "FROM loom.memory FINAL",
        lambda sql, _p: [] if "hasAny(reach_removed" in sql else [head],
    )
    monkeypatch.setattr(memory_reads, "_default_client", lambda: ch)
    target = HistoryTarget.from_row({**head, "version": version})
    if refusal is None:
        out = await curation.redact_version(
            ORG, target, version, memory_id=MID, reason="r", redacted_by="t"
        )
        assert out.refused_head is True and out.redacted is False
    else:
        with pytest.raises(HTTPException) as refused:
            await curation.redact_version(
                ORG, target, version, memory_id=MID, reason="r", redacted_by="t"
            )
        detail = refused.value.detail
        assert detail["code"] == refusal and detail["memory_id"] == MID
        assert (detail["lock_reason"], detail["locked_by"], detail["lock_until"]) == ("", "", None)


def _hidden_head(**cols: Any) -> dict[str, Any]:
    head = projection_row(
        org=ORG, namespace=NS, agent="bot", memory_key="k", memory_id=MID, version=7, **cols
    )
    return head | {"reach_removed": [ENTRY]}


async def _set_reads(
    monkeypatch: pytest.MonkeyPatch, authority: str, head: dict[str, Any]
) -> tuple[Any, str]:
    """What `memory.set` reads of its key under `authority` while the store holds `head`
    (`_set_fetch_existing`: the head under the name the row lands in and the pair split by
    the caller's label scope), and the statement it read them with. The store leaves the
    head out of a statement that tests its removal, as the label condition does."""
    from server.memory.app import conflicts as write_config
    from server.memory.app import write

    async def no_holder(*_a: Any, **_kw: Any) -> None:
        return None  # no pinned row holds the key under another identity

    monkeypatch.setattr(write_config, "start_write_config", lambda *_a: None)
    monkeypatch.setattr(write, "_key_holder", no_holder)
    sent: list[str] = []
    if authority == "postgres":

        async def fetch(sql: str, *_args: Any) -> list[dict[str, Any]]:
            sent.append(sql)
            if "?|" in sql:
                return []
            typed = {col: head[col] for col in TYPED_HEAD_FIELDS}
            stored = {"row": sealed(pg_memory.encode_row(head)), "content_key": CONTENT_KEY}
            return [typed | stored | dict.fromkeys(_FOLDED)]

        monkeypatch.setattr(pg, "enabled", lambda: True)
        monkeypatch.setattr(pg, "fetch", fetch)
    else:
        ch = RecordingCH().on(
            "FROM loom.memory FINAL",
            lambda sql, _p: [] if "hasAny(reach_removed" in sql else [head],
        )
        monkeypatch.setattr(memory_reads, "_default_client", lambda: ch)
    reads = await write._set_fetch_existing(_set_input(), None)
    (sql,) = sent or [statement.sql for statement in ch.calls]
    return reads, sql


_FOLDED = ("folded_evidence", "folded_recall", "folded_recalled_at")


def _set_input(value: str = "new", **over: Any) -> MemorySetInput:
    return MemorySetInput(
        org=ORG, namespace=NS, agent="bot", memory_key="k", value=value, classify=False, **over
    )


@pytest.mark.parametrize(
    "authority, deleted", [("clickhouse", False), ("postgres", False), ("postgres", True)]
)
async def test_a_set_goes_above_a_head_its_caller_cannot_read(
    hiding: list[tuple[str, tuple[str, ...]]],
    monkeypatch: pytest.MonkeyPatch,
    authority: str,
    deleted: bool,
) -> None:
    """Fails when `memory.set` reads its key's head through the caller's label scope: a
    hidden head would read as absent, so under Postgres the commit's recheck would find a
    head the write never read and send it back every round, and on ClickHouse the write's
    version would not go above it. The head is read whatever the caller may read, then
    split by its label scope: it is never the version the write is served."""
    tomb = {"tombstoned_at": datetime(2026, 1, 1)} if deleted else {}
    head = _hidden_head(**tomb)
    reads, sql = await _set_reads(monkeypatch, authority, head)
    read = reads.head
    assert read is not None and read.memory_id == MID and ENTRY in read.reach_removed
    assert "hasAny(reach_removed" not in sql and "?|" not in sql
    assert reads.pair.served is None
    assert version_over(read, 5) > 7
    if authority == "postgres":
        row = {"pinned": 0, "version": version_over(read, 5), "content_sha256": "0" * 64}
        pg_memory.write_recheck(read, row)(head)  # the head it read: the write lands
        with pytest.raises(pg_memory.HeadMoved):
            pg_memory.write_recheck(None, row)(head)


@pytest.mark.parametrize("authority", ["clickhouse", "postgres"])
@pytest.mark.parametrize("sent", ["absent", "other", "its own"])
async def test_a_set_held_to_a_hash_compares_no_hidden_head(
    hiding: list[tuple[str, tuple[str, ...]]],
    monkeypatch: pytest.MonkeyPatch,
    authority: str,
    sent: str,
) -> None:
    """Fails when `memory.set`'s `if_match_sha256` check compares a head the caller cannot
    read: `absent` holds over a key whose only version is hidden, as over a key with none,
    and any hash, the hidden head's own included, fails with an empty `current_sha256`
    that names none of it."""
    from server.memory.app import set_commit, write

    reads, _sql = await _set_reads(monkeypatch, authority, _hidden_head())
    held = write.served_sha256(reads.head)
    if_match = {"absent": "absent", "other": "0" * 64, "its own": held}[sent]
    w = set_commit._SetWrite(
        input=_set_input(if_match_sha256=if_match),
        version=1,
        retyped_from="",
        existing=reads.pair.served,
        expires_at=None,
    )
    if sent == "absent":
        await write._set_check_if_match(w)
        return
    with pytest.raises(HTTPException) as refused:
        await write._set_check_if_match(w)
    detail = refused.value.detail
    assert refused.value.status_code == 409 and detail["code"] == "PRECONDITION_FAILED"
    assert detail["current_sha256"] == "" and held not in detail["message"]


async def test_a_set_held_to_a_hash_names_a_readable_heads_hash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from server.memory.app import set_commit, write

    reads, _sql = await _set_reads(monkeypatch, "postgres", _hidden_head(reach_removed=[]))
    assert reads.pair.served is not None
    w = set_commit._SetWrite(
        input=_set_input(if_match_sha256="0" * 64),
        version=1,
        retyped_from="",
        existing=reads.pair.served,
        expires_at=None,
    )
    with pytest.raises(HTTPException) as refused:
        await write._set_check_if_match(w)
    assert refused.value.detail["current_sha256"] == write.served_sha256(reads.head) != ""


async def test_a_sets_chunks_carry_its_label_and_stand_over_a_hidden_head(
    hiding: list[tuple[str, tuple[str, ...]]],
) -> None:
    """Fails when a set's chunks lack its row's label columns, which a read of the chunks
    alone applies, or when the writer's check that the key's head still serves reads
    through the caller's label scope: the head the set wrote above would read as absent,
    and the set would retire the chunks it just wrote."""
    from server.memory.app import set_chunks

    head = _hidden_head(memory_type="semantic")
    ch = RecordingCH(strict=False).on(
        "FROM loom.memory FINAL",
        lambda sql, _p: [] if "hasAny(reach_removed" in sql else [head],
    )

    class Embedder:
        model_name, dim = "fake", 2

        async def embed_many(self, texts: list[str]) -> list[list[float]]:
            return [[0.6, 0.8] for _ in texts]

    write = SimpleNamespace(
        org=ORG,
        namespace=NS,
        agent="bot",
        user_id="-",
        session_id="-",
        memory_key="k",
        value="Plain notes about the release plan. " * 60,
    )
    written = await set_chunks.write_set_chunks(
        write, head=head, memory_type="semantic", limit=100, ch=ch, embedder=Embedder()
    )
    rows = ch.inserted("loom.memory_chunks")
    assert written == len(rows) > 0
    assert all((r["reach_removed"], r["label_set_id"]) == ([ENTRY], 0) for r in rows)
    assert hiding == []


@pytest.mark.parametrize("authority", ["clickhouse", "postgres"])
async def test_a_hidden_heads_lock_pin_and_writer_guard_no_set(
    hiding: list[tuple[str, tuple[str, ...]]], monkeypatch: pytest.MonkeyPatch, authority: str
) -> None:
    """Fails when a head the caller cannot read guards a `memory.set`: its lock, its pin or
    a code-namespace member's rule over its writer would refuse the write, and the refusal
    would tell the caller that the key holds a row it cannot read. The write is served no
    version, so its guard meets none, as over a key with none."""
    from server.code.app import member_writes
    from server.memory.app.write import _guard_existing_row

    theirs = _hidden_head(**_OWN, **_LOCK, pinned=1, actor="human:alice")
    reads, _sql = await _set_reads(monkeypatch, authority, theirs)
    assert reads.head is not None and reads.pair.served is None
    token = member_writes._member_write.set(True)
    try:
        for value in ("old", "new"):
            assert await _guard_existing_row(None, _set_input(value), "") == (False, None)
    finally:
        member_writes._member_write.reset(token)


async def test_a_no_delete_refusal_over_a_hidden_head_names_its_id_alone(
    hiding: list[tuple[str, tuple[str, ...]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a 423 over a head the caller cannot read names its lock's reason or
    locker: under no_delete a write lands above the head and answers its id, which the
    refusal names alone."""
    from server.memory.domain import lock

    reads, _sql = await _set_reads(monkeypatch, "clickhouse", _hidden_head(**_OWN, **_LOCK))
    kept = lock.refusal(reads.head, "delete", op="memory.redact", mode="no_delete", hidden=True)
    assert [kept.detail[f] for f in ("memory_id", "lock_reason", "locked_by")] == [MID, "", ""]


async def _bulk_over(monkeypatch: pytest.MonkeyPatch, head: Any, **entry: Any) -> Any:
    """The state of a `memory.bulk_set` of the value "old" under key k over `head` (a
    `MemoryRow`), with `entry`'s other fields, once its steps are settled."""
    import server.memory.store as memory_repo
    from server.memory.api.models_bulk import MemoryBulkSetInput
    from server.memory.app import blacklist_guard
    from server.memory.app.bulk_rows import _bulk_build_rows, _BulkWriteState, settle_steps
    from server.memory.app.bulk_set import _bulk_existing_lookup

    async def no_match(**_kw: Any) -> None:
        return None

    async def live_rows(keys: list[tuple[str, ...]], **_kw: Any) -> dict[Any, Any]:
        return dict.fromkeys(keys, head)

    async def never_judged(_step: Any) -> None:
        raise AssertionError("a step without a verdict is not judged again")

    monkeypatch.setattr(blacklist_guard, "find_match", no_match)
    monkeypatch.setattr(memory_repo, "memory_rows_by_identity_keys", live_rows)
    batch = MemoryBulkSetInput(
        org=ORG, namespace=NS, agent="bot", entries=[{"memory_key": "k", "value": "old", **entry}]
    )
    state = _BulkWriteState()
    await _bulk_existing_lookup(None, batch, state)
    await _bulk_build_rows(batch, state, {})
    await settle_steps(state, never_judged)
    return state


@pytest.mark.parametrize("pinned", [False, True])
async def test_a_bulk_entry_of_a_hidden_heads_own_value_restates_nothing(
    hiding: list[tuple[str, tuple[str, ...]]], monkeypatch: pytest.MonkeyPatch, pinned: bool
) -> None:
    """Fails when `memory.bulk_set` takes an entry of the value a head the caller cannot
    read holds for a restatement, by its skip gate or by the replay: it would write nothing
    and reinforce the head, which confirms the hidden content. Over a readable head the
    same entry is unchanged."""
    from server.memory.app.bulk_rows import StepOutcome

    cols = {**_OWN, "pinned": int(pinned)}
    shown = _hydrate(_hidden_head(**cols) | {"reach_removed": []})
    readable = await _bulk_over(monkeypatch, shown, pinned=pinned)
    assert readable.skipped_unchanged == 1 and readable.restated_ids == [MID]
    state = await _bulk_over(monkeypatch, _hydrate(_hidden_head(**cols)), pinned=pinned)
    assert state.skipped_unchanged == 0 and state.restated_ids == []
    (step,) = state.steps
    assert step.outcome is StepOutcome.LAND and step.row["memory_id"] == MID


async def test_a_hidden_heads_lock_and_pin_refuse_a_bulk_entry_of_its_own_value(
    hiding: list[tuple[str, tuple[str, ...]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a bulk entry of the value a head the caller cannot read holds passes its
    lock or its pin, as a restatement does."""
    locked = await _bulk_over(monkeypatch, _hydrate(_hidden_head(**_OWN, **_LOCK)))
    assert (locked.skipped_locked, locked.skipped_unchanged) == (["k"], 0)
    pinned = await _bulk_over(monkeypatch, _hydrate(_hidden_head(**_OWN, pinned=1)))
    assert pinned.skipped_pinned == ["k"] and pinned.skipped_unchanged == 0
    assert pinned.results[0].pinned_blocker_id == MID


async def test_an_update_by_key_reads_its_candidates_under_the_condition(
    hiding: list[tuple[str, tuple[str, ...]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when `memory.update` reads a key's candidates without the label condition: a
    row the caller cannot read would make the key ambiguous and be named in the 409."""
    from server.memory.api.models_crud import MemoryUpdateInput
    from server.memory.app import update

    ch = RecordingCH(strict=False)
    await update.live_rows_for_key(MemoryUpdateInput(org=ORG, namespace=NS, memory_key="k"), ch)
    assert TESTS in ch.calls[0].sql and "{ns:String}" not in ch.calls[0].sql
    calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(sql: str, *args: Any) -> list[Any]:
        calls.append((sql, args))
        return []

    monkeypatch.setattr(pg, "fetch", fetch)
    await pg_memory.update_key_candidates(ORG, NS, "k", scope=WHOLE_NAMESPACE)
    ((sql, args),) = calls
    assert "?|" in sql and [ENTRY] in args and [NS] in args
    assert "namespace = $" not in sql.replace("namespace = ANY", "")


async def test_a_plain_scope_selects_no_label_column() -> None:
    """Fails when a read that resolves versions with argMax selects the label columns for a
    scope that tests none of them, or leaves them out for one that does."""
    for label, selected in ((LabelScope(targets=(NS,)), False), (HIDING, True)):
        for sql in (
            memory_reads._STATUSES_SQL,
            memory_reads._LIVE_VERSIONS_SQL,
        ):
            rendered = label_scope.fill(sql, label, {})
            assert ("argMax(reach_removed" in rendered) is selected
            assert "/*newest_label*/" not in rendered and "/*key*/" not in rendered
        for scope in (label, replace(label, targets=None)):
            rendered = memory_reads._live_heads_sql(scope, {})
            assert ("argMax(reach_removed" in rendered) is selected


async def test_with_nothing_left_out_a_key_read_is_the_plain_filter() -> None:
    ch = RecordingCH(strict=False)
    await memory_reads.get_by_key(_identity(), "k", scope=WHOLE_NAMESPACE, ch=ch)
    (statement,) = ch.calls
    assert "(namespace = {ls_t0:String})" in statement.sql
    assert "reach_removed" not in statement.sql.split("FROM loom.memory FINAL", 1)[1]
