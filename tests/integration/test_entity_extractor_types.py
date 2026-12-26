"""The entity extractor's types against the real tables: a row read as the worker reads it
carries its id and value digest, an answer's type that names an accepted type by an alias
is stored as a type row of that value at `typed_at` 1970-01-01 and served by the vote, a row
whose value changed since the read takes neither the entities nor the types, and a typing
already held is not written again."""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime
from typing import Any

import pytest

from server.identity.api.models_namespace_catalog import NamespaceRegisterOntologyInput
from server.identity.app import namespace_ontology
from server.memory.api.models_crud import MemorySetInput
from server.memory.app import after_write, facts
from server.memory.app.write import handle_memory_set
from server.memory.store import entities as entity_store
from server.memory.workers import entity_extractor as ee
from tests.integration._resources import unique_org


@pytest.fixture
async def ch() -> Any:
    from server.core.ch import get_client

    c = get_client()
    await c.connect()
    yield c
    await c.disconnect()


async def _write(org: str, ns: str, key: str, value: str) -> None:
    await handle_memory_set(
        MemorySetInput(
            org=org,
            namespace=ns,
            agent="bot",
            user_id="u1",
            session_id="s1",
            memory_key=key,
            value=value,
        )
    )
    await after_write.drain()


async def _type_rows(ch: Any, org: str, ns: str) -> list[dict[str, Any]]:
    return await ch.query_all(
        "SELECT org, namespace, toString(memory_id) AS memory_id, user_id,"
        " toString(content_sha256) AS content_sha256, agent, session_id, memory_key, entity,"
        " entity_type, typed_at FROM loom.entity_type_rows FINAL"
        " WHERE org = {org:String} AND namespace = {ns:String} ORDER BY memory_key, entity"
        " SETTINGS select_sequential_consistency = 1",
        params={"org": org, "ns": ns},
    )


async def test_the_extractors_types_land_on_the_value_read_and_are_served(ch: Any) -> None:
    org, ns = unique_org("extractor-types"), f"types-{uuid.uuid4().hex[:8]}"
    await namespace_ontology.handle_namespace_register_ontology(
        NamespaceRegisterOntologyInput(
            org=org,
            namespace=ns,
            kind="entity_type",
            name="service",
            status="accepted",
            aliases=["svc"],
        )
    )
    await _write(org, ns, "kept", "The billing svc runs on web-01.")
    await _write(org, ns, "moved", "The ledger svc runs on web-02.")
    read = await entity_store.find_unentitied_memories(
        batch_size=10, org_filter=org, exclude_orgs=frozenset()
    )
    rows = {r["memory_key"]: r for r in read}
    assert set(rows) == {"kept", "moved"}
    # The second row's value changes after the read.
    await _write(org, ns, "moved", "The ledger svc moved to web-03.")

    updates = [
        ee._entity_update(rows["kept"], ["billing svc", "web-01"], {"billing svc": "SVC"}),
        ee._entity_update(rows["moved"], ["ledger svc", "web-02"], {"ledger svc": "service"}),
    ]
    typing = {(org, ns): await namespace_ontology.load_snapshot(org, ns)}
    type_rows = await ee._type_rows(updates, typing)
    assert [(t["memory_key"], t["entity"]) for t in type_rows] == [
        ("kept", "billing svc"),
        ("moved", "ledger svc"),
    ]
    written = await entity_store.apply_entities_batch(updates, type_rows=type_rows, ch=ch)
    assert (written["memory"], written["entity_type_rows"]) == (1, 1)

    kept = rows["kept"]
    assert await _type_rows(ch, org, ns) == [
        {
            "org": org,
            "namespace": ns,
            "memory_id": kept["memory_id"],
            "user_id": "u1",
            "content_sha256": kept["content_sha256"],
            "agent": "bot",
            "session_id": "s1",
            "memory_key": "kept",
            "entity": "billing svc",
            "entity_type": "service",
            "typed_at": datetime(1970, 1, 1),
        }
    ]
    served = await facts.memory_entity_types(
        org, ns, ["billing svc", "ledger svc"], op="memory.get"
    )
    assert served == {"billing svc": "service"}
    # A typing the value already holds is not written again.
    for _ in range(25):
        if not await ee._type_rows(updates[:1], typing):
            break
        await asyncio.sleep(0.2)
    else:
        pytest.fail("the extractor's typing was not read back as held")
