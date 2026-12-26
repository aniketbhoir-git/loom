"""A user erasure's `entity_names.prune` on a live ClickHouse: the alias map rows, the
blocking keys and the one-time pass's entries of the names only the user's rows held go,
every version; a mention mapped onto one of them is mapped as itself; a name another
writer's row or a person's decision holds stays, with that writer's join. Skips without
LOOM_CH_HOST."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from server.core.ch import get_client
from server.erasure.app import saga_steps
from server.erasure.store import mutations as erasure_mutations
from server.erasure.store import steps_memory as memory_steps
from server.memory.app import graph_write_marks
from server.memory.store import entity_identity, graph_projections
from tests.integration._resources import unique_org

pytestmark = pytest.mark.asyncio

_SEQ = " SETTINGS select_sequential_consistency = 1"


@pytest.fixture
async def ch() -> AsyncIterator[Any]:
    client = get_client()
    await client.connect()
    yield client
    await client.disconnect()


_MEMORY_COLS = ["org", "namespace", "agent", "user_id", "session_id", "memory_key"]
_MEMORY_COLS += ["memory_type", "value", "version", "entities"]


def _memory(ch_client: Any, org: str, user_id: str, key: str, entities: list[str]) -> None:
    row = [org, "ns", "a", user_id, "-", key, "fact", key, 1, entities]
    ch_client.insert("loom.memory", [row], column_names=_MEMORY_COLS)


async def _map(ch: Any, org: str, *pairs: tuple[str, str]) -> None:
    rows = [
        {"org": org, "namespace": "ns", "mention_text": m, "canonical_text": c} for m, c in pairs
    ]
    await entity_identity.insert_map_rows(ch, rows)


async def _decision(ch: Any, org: str, kind: str, entity: str, other: str) -> None:
    rows = entity_identity.decision_rows(
        org=org,
        namespace="ns",
        decision_id=str(uuid.uuid4()),
        kind=kind,
        entity=entity,
        other=other,
        actor="human:bob" if kind != "upgrade_separated" else "",
        source_class="direct",
        decided_at=datetime.now(UTC),
        version=1,
    )
    await entity_identity.insert_decision_rows(ch, rows)


async def _seed(ch: Any, ch_client: Any, org: str) -> None:
    # alice alone names `ada lovelace` and `grace`; bob's row also names `shared`
    _memory(ch_client, org, "alice", "k1", ["ada lovelace", "shared", "grace"])
    _memory(ch_client, org, "bob", "k2", ["ada", "shared"])
    # bob's join of `ada` onto alice's name, an older version of it, and a third name
    await _map(ch, org, ("ada", "lovelace"))
    await _map(
        ch, org, ("ada lovelace", "ada lovelace"), ("ada", "ada lovelace"), ("shared", "shared")
    )
    await _map(ch, org, ("grace", "grace"))
    keyed = ["ada lovelace", "ada", "shared", "grace"]
    await entity_identity.insert_keys(ch, entity_identity.key_rows(org, "ns", keyed))
    await _decision(ch, org, "upgrade_separated", "ada lovelace", "lovelace")
    # a person's decision keeps `grace`, which only alice's rows hold
    await _decision(ch, org, "not_entity", "grace", "")


async def _mapped(ch: Any, org: str) -> dict[str, str]:
    rows = await ch.query_all(
        "SELECT mention_text, canonical_text FROM loom.entity_canonical_map FINAL "
        "WHERE org = {org:String} AND tombstoned_at IS NULL" + _SEQ,
        params={"org": org},
    )
    return {r["mention_text"]: r["canonical_text"] for r in rows}


async def _prune(org: str, ch: Any, user_id: str = "alice") -> int:
    with erasure_mutations.step_scope("entity_names.prune"):
        return await memory_steps.prune_entity_names_by_user(org, user_id, ch=ch)


async def _erasing(ch: Any, org: str, user_id: str) -> None:
    """A user erasure the ledger holds as running."""
    now = datetime.now(UTC)
    row = {"id": str(uuid.uuid4()), "org": org, "scope_type": "user_id", "scope_value": user_id}
    row |= {"requester": "test", "status": "in_progress", "version": 1}
    await ch.insert(
        "loom.erasure_requests", [row | {"requested_at": now, "last_checkpoint_at": now}]
    )


async def test_prune(ch: Any, ch_client: Any) -> None:
    org = unique_org("eprune")
    await _seed(ch, ch_client, org)
    assert await _prune(org, ch) > 0
    # bob's mention is his own again, `shared` and the decided `grace` stay
    assert await _mapped(ch, org) == {"ada": "ada", "shared": "shared", "grace": "grace"}
    raw = await ch.query_one(
        "SELECT count() AS n FROM loom.entity_canonical_map WHERE org = {org:String} "
        "AND 'ada lovelace' IN (mention_text, canonical_text)" + _SEQ,
        params={"org": org},
    )
    assert raw == {"n": 0}  # every version
    keyed = await ch.query_all(
        "SELECT DISTINCT name FROM loom.entity_name_keys WHERE org = {org:String} "
        "ORDER BY name" + _SEQ,
        params={"org": org},
    )
    assert [r["name"] for r in keyed] == ["ada", "grace", "shared"]
    kinds = await ch.query_all(
        "SELECT DISTINCT toString(kind) AS kind FROM loom.entity_decisions "
        "WHERE org = {org:String}" + _SEQ,
        params={"org": org},
    )
    assert [r["kind"] for r in kinds] == ["not_entity"]
    # a rerun finds nothing left to remove
    assert await _prune(org, ch) == 0


async def test_other_writer_join_survives(ch: Any, ch_client: Any) -> None:
    """A name bob's link row also holds is his as much as alice's: it and his join stay."""
    org = unique_org("eprune")
    await _seed(ch, ch_client, org)
    ch_client.insert(
        "loom.entity_edge_rows",
        [[org, "ns", uuid.uuid4(), "bob", "0" * 64, "ada lovelace", "babbage"]],
        column_names=["org", "namespace", "memory_id", "user_id", "content_sha256"]
        + ["entity_a", "entity_b"],
    )
    await _prune(org, ch)
    mapped = await _mapped(ch, org)
    assert mapped["ada"] == "ada lovelace" and mapped["ada lovelace"] == "ada lovelace"


async def test_users_erased_at_once_keep_no_name_only_they_shared(ch: Any, ch_client: Any) -> None:
    """alice's prune runs while carol, whose erasure also runs, still has a memory and a
    link naming `ada lovelace`: neither counts, so the name goes, and carol's prune then
    finds it gone. `shared`, which bob's row holds, stays."""
    org = unique_org("eprune")
    _memory(ch_client, org, "alice", "k1", ["ada lovelace", "shared"])
    _memory(ch_client, org, "carol", "k3", ["ada lovelace", "shared"])
    _memory(ch_client, org, "bob", "k2", ["shared"])
    ch_client.insert(
        "loom.entity_edge_rows",
        [[org, "ns", uuid.uuid4(), "carol", "0" * 64, "ada lovelace", "babbage"]],
        column_names=["org", "namespace", "memory_id", "user_id", "content_sha256"]
        + ["entity_a", "entity_b"],
    )
    await _map(ch, org, ("ada lovelace", "ada lovelace"), ("ada", "ada lovelace"))
    await _map(ch, org, ("shared", "shared"))
    for user_id in ("alice", "carol"):
        await _erasing(ch, org, user_id)
    assert await _prune(org, ch) > 0
    assert await _mapped(ch, org) == {"ada": "ada", "shared": "shared"}
    assert await _prune(org, ch, "carol") == 0


async def test_step_check_fails(ch: Any, ch_client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A delete that left a row fails the step, naming a count and no name."""
    org = unique_org("eprune")
    await _seed(ch, ch_client, org)

    async def kept(*_: Any, **__: Any) -> int:
        return 0

    monkeypatch.setattr(memory_steps, "delete_scoped", kept)
    with pytest.raises(memory_steps.EntityNamesLeft) as failed:
        await _prune(org, ch)
    assert "ada" not in str(failed.value) and str(failed.value)[0].isdigit()


async def test_the_saga_step_waits_out_a_projection_in_flight(ch: Any, ch_client: Any) -> None:
    """A projection alice's write started before the tombstone writes its key and map row
    after it: the saga's step prunes once it ends, so those rows go with the rest, even
    after a walk here gave up on it."""
    org = unique_org("eprune")
    await _seed(ch, ch_client, org)
    stale_s = graph_write_marks.STALE_PENDING_S
    token = await graph_projections.begin(org, "ns", stale_s=stale_s)
    assert token is not None
    assert (await graph_write_marks.last_write(org, "ns", wait_s=0.2)).write_now

    async def step() -> int:
        with erasure_mutations.step_scope("entity_names.prune"):
            return await dict(saga_steps.USER_STEPS)["entity_names.prune"](org, "alice")

    pruned = asyncio.create_task(step())
    await asyncio.sleep(1.0)
    assert not pruned.done()
    await entity_identity.insert_keys(ch, entity_identity.key_rows(org, "ns", ["ada lovelace"]))
    await _map(ch, org, ("ada lovelace", "ada lovelace"))
    await graph_projections.end(org, "ns", token, held_s=1.0, stale_s=stale_s)
    assert await pruned > 0
    left = await ch.query_one(
        "SELECT (SELECT count() FROM loom.entity_canonical_map WHERE org = {org:String} "
        "AND 'ada lovelace' IN (mention_text, canonical_text)) + (SELECT count() FROM "
        "loom.entity_name_keys WHERE org = {org:String} AND name = 'ada lovelace') AS n" + _SEQ,
        params={"org": org},
    )
    assert left == {"n": 0}


async def test_a_writers_type_rows_and_clears_leave_with_a_user_erasure(ch: Any) -> None:
    """A writer's type rows and its clears (type '') carry the identity of the memory row
    they type, so the user erasure's graph step deletes alice's and leaves bob's."""
    from server.erasure.store import steps_graph
    from server.memory.app.triple_projections import project_stated_types

    org = unique_org("etypes")
    at = datetime.now(UTC).replace(tzinfo=None)
    for user_id in ("alice", "bob"):
        row = {
            "org": org,
            "namespace": "ns",
            "agent": "a",
            "user_id": user_id,
            "session_id": "-",
            "memory_key": f"k-{user_id}",
            "memory_id": str(uuid.uuid4()),
            "content_sha256": "0" * 64,
            "status": "active",
            "entities": ["acme", "globex"],
        }
        # Both typed, then the same value again with acme alone: globex cleared.
        for types, later in (
            ({"acme": "account", "globex": "account"}, 0),
            ({"acme": "account"}, 1),
        ):
            await project_stated_types(
                row,
                types,
                (),
                revised=bool(later),
                keep_from=None,
                typed_at=at + timedelta(milliseconds=later),
                op="t",
                ch=ch,
            )

    async def held() -> list[tuple[str, str, str]]:
        rows = await ch.query_all(
            "SELECT DISTINCT user_id, entity, entity_type FROM loom.entity_type_rows "
            "WHERE org = {org:String} ORDER BY user_id, entity, entity_type" + _SEQ,
            params={"org": org},
        )
        return [(r["user_id"], r["entity"], r["entity_type"]) for r in rows]

    bobs = [("bob", "acme", "account"), ("bob", "globex", ""), ("bob", "globex", "account")]
    alices = [("alice", "acme", "account"), ("alice", "globex", ""), ("alice", "globex", "account")]
    assert await held() == [*alices, *bobs]
    with erasure_mutations.step_scope("graph_links.delete"):
        await steps_graph.delete_graph_links_by_user(org, "alice", ch=ch)
    assert await held() == bobs


async def test_the_entity_extractors_type_rows_leave_with_a_user_erasure(ch: Any) -> None:
    """The entity extractor's type rows carry the identity of the memory row they type, as
    a writer's do, so the user erasure's graph step deletes alice's and leaves bob's."""
    from server.erasure.store import steps_graph
    from server.identity.api.models_namespace_catalog import NamespaceRegisterOntologyInput
    from server.identity.app import namespace_ontology
    from server.memory.api.models_crud import MemorySetInput
    from server.memory.app import after_write
    from server.memory.app.write import handle_memory_set
    from server.memory.store import entities as entity_store
    from server.memory.workers import entity_extractor as ee

    org = unique_org("etypes")
    await namespace_ontology.handle_namespace_register_ontology(
        NamespaceRegisterOntologyInput(
            org=org, namespace="ns", kind="entity_type", name="service", status="accepted"
        )
    )
    for user_id in ("alice", "bob"):
        await handle_memory_set(
            MemorySetInput(
                org=org,
                namespace="ns",
                agent="a",
                user_id=user_id,
                memory_key=f"k-{user_id}",
                value=f"The billing svc of {user_id} runs on web-01.",
            )
        )
    await after_write.drain()
    read = await entity_store.find_unentitied_memories(
        batch_size=10, org_filter=org, exclude_orgs=frozenset()
    )
    updates = [ee._entity_update(r, ["billing svc"], {"billing svc": "service"}) for r in read]
    snapshots = {(org, "ns"): await namespace_ontology.load_snapshot(org, "ns")}
    type_rows = await ee._type_rows(updates, snapshots)
    written = await entity_store.apply_entities_batch(updates, type_rows=type_rows, ch=ch)
    assert written["entity_type_rows"] == 2

    async def held() -> list[tuple[str, str, str, datetime]]:
        rows = await ch.query_all(
            "SELECT user_id, entity, entity_type, typed_at FROM loom.entity_type_rows FINAL "
            "WHERE org = {org:String} ORDER BY user_id" + _SEQ,
            params={"org": org},
        )
        return [(r["user_id"], r["entity"], r["entity_type"], r["typed_at"]) for r in rows]

    epoch = datetime(1970, 1, 1)
    bobs = [("bob", "billing svc", "service", epoch)]
    assert await held() == [("alice", "billing svc", "service", epoch), *bobs]
    with erasure_mutations.step_scope("graph_links.delete"):
        await steps_graph.delete_graph_links_by_user(org, "alice", ch=ch)
    assert await held() == bobs
