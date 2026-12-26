"""A namespace whose first graph link was written by a build that keys every link is
read under the support test from that write on, before any relink sweep has gone past
it, against ClickHouse. Each case runs with no relink cursor stored (workers off) and
with the first sweep standing at the namespace, and reads `facts.list` and
`facts.traverse` through the handlers."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest

from server.memory.domain.graph_relink import Cursor
from tests.integration._resources import unique_org
from tests.integration.same_key._rows import NS, _legacy_stated

OWNED = ("report-builder", "own_by", "growth team")
OWNED_NOW = ("report-builder", "own_by", "platform team")
DEPENDS = ("report-builder", "depend_on", "session-cache")
SAID = "Report-builder is owned by the growth team and depends on session-cache."
SAID_NOW = "Report-builder is owned by the platform team and depends on session-cache."
ENTITIES = ["Report-builder", "growth team", "session-cache"]
ENTITIES_NOW = ["Report-builder", "platform team", "session-cache"]
RELATIONS = [
    ("Report-builder", "owned_by", "growth team"),
    ("Report-builder", "depends_on", "session-cache"),
]
RELATIONS_NOW = [
    ("Report-builder", "owned_by", "platform team"),
    ("Report-builder", "depends_on", "session-cache"),
]


@pytest.fixture
async def ch() -> Any:
    from server.core.ch import get_client

    c = get_client()
    await c.connect()
    yield c
    await c.disconnect()


@pytest.fixture
def org() -> str:
    return unique_org("born-keyed")


@pytest.fixture(autouse=True, params=["workers_off", "before_the_sweep"])
def cursor(
    request: pytest.FixtureRequest, org: str, ch: Any, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """The relink worker's cursor as this process reads it: none stored, or the first
    sweep standing at the test's namespace. Neither has gone past it. `ch` connects the
    client the handlers use."""
    from server.memory.app import facts, graph_support, graph_write_marks
    from server.workers import status_store

    rows = [] if request.param == "workers_off" else [Cursor(0, org, NS).text()]

    async def cursor_rows(worker: str, **_: Any) -> list[str]:
        assert worker == "graph_relink"
        return rows

    monkeypatch.setattr(status_store, "read_resume_cursors", cursor_rows)
    monkeypatch.setattr(graph_support, "_REFRESH_SECONDS", 0.0)
    graph_support.forget()
    graph_write_marks._reset_for_tests()
    facts.reset_traverse_cache()
    yield
    graph_support.forget()
    facts.reset_traverse_cache()


async def _set(org: str, key: str, value: str, entities: list[str], relations: list) -> Any:
    from server.memory.api.models_crud import MemorySetInput
    from server.memory.app import after_write
    from server.memory.app.write import handle_memory_set

    out = await handle_memory_set(
        MemorySetInput(
            org=org,
            namespace=NS,
            agent="bot",
            memory_key=key,
            value=value,
            entities=entities,
            relations=[list(r) for r in relations],
        )
    )
    await after_write.drain()
    return out


async def _delete(org: str, key: str) -> None:
    from server.memory.api.models_crud import MemoryDeleteInput
    from server.memory.app import after_write
    from server.memory.app.handlers import handle_memory_delete

    out = await handle_memory_delete(
        MemoryDeleteInput(org=org, namespace=NS, agent="bot", memory_key=key)
    )
    assert out.tombstoned
    await after_write.drain()


async def _list(org: str, **args: Any) -> Any:
    from server.memory.api.models_facts import FactsListInput
    from server.memory.app.facts import handle_facts_list

    return await handle_facts_list(FactsListInput(org=org, namespace=NS, **args))


async def _listed(org: str) -> set[tuple[str, str, str]]:
    return {(r.subject, r.relation, r.object) for r in (await _list(org)).rows}


async def _walked(org: str, *, labeled: bool) -> set[str]:
    """The entities a `facts.traverse` from report-builder reaches, read anew."""
    from server.memory.api.models_facts import FactsTraverseInput
    from server.memory.app import facts

    facts.reset_traverse_cache()
    walk = await facts.handle_facts_traverse(
        FactsTraverseInput(org=org, namespace=NS, seed_entity="report-builder", labeled=labeled)
    )
    return {n.entity for n in walk.nodes}


async def _read(org: str) -> tuple[set[tuple[str, str, str]], set[str], set[str]]:
    """The relations listed, and the entities a walk over pairs and a labeled walk reach."""
    return await _listed(org), await _walked(org, labeled=False), await _walked(org, labeled=True)


async def _marker(org: str) -> int | None:
    from server.memory.store import graph_projections

    return await graph_projections.link_format(org, NS)


async def test_a_deleted_memorys_facts_are_not_served(org) -> None:
    # Fails when a namespace no relink sweep has gone past serves the relations and the
    # pairs of a memory deleted after its first write.
    await _set(org, "note-1", SAID, ENTITIES, RELATIONS)
    assert await _read(org) == (
        {OWNED, DEPENDS},
        {"growth team", "session-cache"},
        {"growth team", "session-cache"},
    )

    await _delete(org, "note-1")
    assert await _read(org) == (set(), set(), set())


async def test_a_revised_memory_serves_only_its_new_values_facts(org) -> None:
    # Fails when the pairs and relations of the value a memory was revised from are
    # still served.
    await _set(org, "note-1", SAID, ENTITIES, RELATIONS)
    await _set(org, "note-1", SAID_NOW, ENTITIES_NOW, RELATIONS_NOW)
    assert await _read(org) == (
        {OWNED_NOW, DEPENDS},
        {"platform team", "session-cache"},
        {"platform team", "session-cache"},
    )


async def test_a_revised_then_deleted_memory_serves_nothing(org) -> None:
    # Fails when a delete after a revision leaves the facts of either value served.
    await _set(org, "note-1", SAID, ENTITIES, RELATIONS)
    await _set(org, "note-1", SAID_NOW, ENTITIES_NOW, RELATIONS_NOW)
    await _delete(org, "note-1")
    assert await _read(org) == (set(), set(), set())


async def test_a_relation_two_memories_state_is_held_by_the_one_left(org) -> None:
    # Fails when a deleted memory still counts among the sources of a relation, or a
    # relation leaves the reads while another live memory states it.
    await _set(org, "note-a", SAID, ENTITIES, RELATIONS)
    await _set(
        org,
        "note-b",
        "Report-builder depends on session-cache, per the architecture page.",
        ["Report-builder", "session-cache"],
        [("Report-builder", "depends_on", "session-cache")],
    )
    await _delete(org, "note-a")
    (row,) = (await _list(org, include_sources=True)).rows
    assert ((row.subject, row.relation, row.object), row.source_keys) == (DEPENDS, ["note-b"])
    assert await _walked(org, labeled=False) == {"session-cache"}

    await _delete(org, "note-b")
    assert await _read(org) == (set(), set(), set())


async def test_a_namespace_with_legacy_links_reads_as_before_the_sweep(org, ch) -> None:
    # Fails when a namespace that held links before its first keyed write is read
    # under the support test before a sweep has gone past it: its older values are
    # linked to their memory key only.
    from server.memory.store import graph_projections

    knows = ("alice", "know", "bob")
    await _legacy_stated(ch, org, "Alice knows Bob", knows, "legacy")
    await _set(org, "note-1", SAID, ENTITIES, RELATIONS)
    assert await _marker(org) == graph_projections.LEGACY

    await _delete(org, "note-1")
    assert await _listed(org) == {knows, OWNED, DEPENDS}


async def test_a_facet_written_first_leaves_the_namespace_keyed(org) -> None:
    # Fails when a first write that makes a key link and no row link (a topic's facet)
    # records no format: the next write then finds that link, records the namespace as
    # legacy, and a deleted memory's relations are served until a sweep.
    from server.memory.api.models_bulk import MemoryBulkSetInput, _BulkSetEntry
    from server.memory.app import after_write
    from server.memory.app.bulk_set import handle_memory_bulk_set
    from server.memory.store import graph_projections

    entry = _BulkSetEntry(memory_key="trip", value="Notes on the spring trip", topics=["travel"])
    await handle_memory_bulk_set(
        MemoryBulkSetInput(org=org, namespace=NS, agent="bot", entries=[entry])
    )
    await after_write.drain()
    assert await _marker(org) == graph_projections.LINK_FORMAT

    await _set(org, "note-1", SAID, ENTITIES, RELATIONS)
    assert await _marker(org) == graph_projections.LINK_FORMAT
    assert {OWNED, DEPENDS} <= await _listed(org)

    await _delete(org, "note-1")
    listed, walked, labeled = await _read(org)
    assert not {OWNED, DEPENDS} & listed
    assert walked == set() and labeled == set()


async def test_a_reader_follows_the_format_another_replicas_first_write_recorded(
    org, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fails when a process that read the namespace with no format recorded keeps that
    # answer: after another replica's first write and its delete, its walk would follow
    # the open pair unsupported and keep that walk. The walk memo is never reset here.
    from server.memory.api.models_facts import FactsTraverseInput
    from server.memory.app import facts, graph_support

    async def walked() -> set[str]:
        walk = await facts.handle_facts_traverse(
            FactsTraverseInput(org=org, namespace=NS, seed_entity="report-builder")
        )
        return {n.entity for n in walk.nodes}

    assert await _marker(org) is None
    assert await walked() == set() and not await graph_support.applies(org, NS)

    await _set(org, "note-1", SAID, ENTITIES, RELATIONS)
    await _delete(org, "note-1")
    # The reader is another process than the writer: it never saw the claim.
    graph_support._formats.clear()

    assert await walked() == set()
    # Past the settling window a walk is kept, and the kept one is the supported one.
    monkeypatch.setattr(facts, "_settling", lambda marks: False)
    assert await walked() == set()
    assert await walked() == set()
    assert await _listed(org) == set()


async def _empty_keeper(ch: Any, org: str) -> None:
    """What a native restore into a fresh Keeper leaves of the namespace: its links and
    the format kept beside them, and no key in the KeeperMap no backup holds. The
    processes that serve after it start with nothing remembered."""
    from server.memory.app import facts, graph_support
    from server.memory.store import graph_projections as gp

    await ch.execute(gp._layout._DROP, {"token": gp._layout._format_key(org, NS)})
    row = await ch.query_one(gp._layout._FORMAT, {"token": gp._layout._format_key(org, NS)})
    assert row is None
    graph_support.forget()
    facts.reset_traverse_cache()


async def test_a_namespace_restored_into_an_empty_keeper_keeps_its_format(org, ch) -> None:
    # Fails when a namespace keyed from its first link loses its format with the Keeper:
    # with no sweep, its reads would follow the open pair of a deleted memory again, and
    # its next write would find the links and record it as legacy.
    from server.core import pg
    from server.memory.store import graph_projections

    if pg.enabled():
        pytest.skip("under the Postgres authority the format is a Postgres row, not a Keeper key")
    await _set(org, "note-1", SAID, ENTITIES, RELATIONS)
    await _delete(org, "note-1")
    assert await _read(org) == (set(), set(), set())

    await _empty_keeper(ch, org)
    assert await _read(org) == (set(), set(), set())
    assert await _marker(org) == graph_projections.LINK_FORMAT

    # A write is the first to reach the namespace after the restore.
    await _empty_keeper(ch, org)
    await _set(org, "note-2", SAID_NOW, ENTITIES_NOW, RELATIONS_NOW)
    assert await _marker(org) == graph_projections.LINK_FORMAT
    await _delete(org, "note-2")
    assert await _read(org) == (set(), set(), set())


async def test_two_first_writes_leave_one_marker(org) -> None:
    # Fails when two writes that race to a namespace's first link record two markers,
    # or a claim answers a value other than the one recorded.
    from server.memory.app import graph_support
    from server.memory.store import graph_projections

    await asyncio.gather(
        _set(org, "note-a", SAID, ENTITIES, RELATIONS),
        _set(org, "note-b", SAID_NOW, ENTITIES_NOW, RELATIONS_NOW),
    )
    assert await _marker(org) == graph_projections.LINK_FORMAT

    graph_support.forget()
    other = f"{NS}-race"
    got = await asyncio.gather(
        graph_projections.claim_link_format(org, other, graph_projections.LINK_FORMAT),
        graph_projections.claim_link_format(org, other, graph_projections.LEGACY),
    )
    assert got[0] == got[1] == await graph_projections.link_format(org, other)


async def test_a_relink_pass_over_a_born_keyed_namespace_finds_nothing(org, ch) -> None:
    # Fails when the write path leaves a link the relink legs would write or key: a
    # namespace read under the support test from its first write would miss that fact
    # until a sweep wrote it.
    from server.memory.app.graph_relink import relink_namespace
    from server.memory.store import graph_projections

    await _set(org, "note-a", SAID, ENTITIES, RELATIONS)
    await _set(org, "note-a", SAID_NOW, ENTITIES_NOW, RELATIONS_NOW)
    await _set(
        org,
        "note-b",
        "Report-builder depends on session-cache, per the architecture page.",
        ["Report-builder", "session-cache"],
        [("Report-builder", "depends_on", "session-cache")],
    )
    await _set(org, "note-c", SAID, ENTITIES, RELATIONS)
    await _delete(org, "note-c")
    assert await _marker(org) == graph_projections.LINK_FORMAT

    found = keyed = 0
    cursor = Cursor(0, org, NS)
    for _ in range(20):
        progress = await relink_namespace(ch, cursor)
        found, keyed = found + progress.found, keyed + progress.keyed
        if progress.finished:
            break
        cursor = progress.cursor
    assert progress.finished
    assert (found, keyed) == (0, 0)


async def test_a_replay_that_names_no_row_links_the_row_its_key_holds(org, ch) -> None:
    # A projection failure recorded before results named their row, replayed into a
    # namespace keyed from its first link. Fails when the replay leaves its facts with
    # no row link: the read then hides relations a live memory states.
    import uuid

    from server.memory.app.projection_failures import ProjectionFailureRow, retry_failures
    from server.memory.store import graph_projections

    # The row the failed projection belongs to: its write stated no relation.
    await _set(org, "note-1", SAID, [], [])
    assert await _marker(org) == graph_projections.LINK_FORMAT
    assert not {OWNED, DEPENDS} & await _listed(org)
    entry = {
        "memory_key": "note-1",
        "memory_type": "semantic",
        "value": SAID,
        "entities": ENTITIES,
        "relations": [list(r) for r in RELATIONS],
    }
    for projection in ("entity_edges", "entity_triples"):
        failure = ProjectionFailureRow(
            failure_id=str(uuid.uuid4()),
            org=org,
            namespace=NS,
            agent="bot",
            projection=projection,
            source_operation="memory.bulk_set",
            source_resource_id="",
            memory_keys=["note-1"],
            error_type="RuntimeError",
            error_message="boom",
            payload={"entries": [entry], "results": [{"memory_key": "note-1", "version": 1}]},
        )
        (result,) = await retry_failures([failure], ch=ch)
        assert result.resolved and not result.abandoned, result
    assert await _marker(org) == graph_projections.LINK_FORMAT

    reached = {"growth team", "session-cache"}
    listed, walked, labeled = await _read(org)
    assert {OWNED, DEPENDS} <= listed
    assert reached <= walked and reached <= labeled

    await _delete(org, "note-1")
    listed, walked, labeled = await _read(org)
    assert not {OWNED, DEPENDS} & listed
    assert walked == set() and labeled == set()
