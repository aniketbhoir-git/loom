"""Entity types: the extraction prompt offers a namespace's accepted types, a fact keeps
the types of its own entities, the write stores each accepted one as a row of
`loom.entity_type_rows`, a 'high' row gets no type, and the facts reads return the type
the most rows gave an entity."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from server.identity.domain import ontology_offer, relation_map, relations, type_tree
from server.identity.domain.ontology_offer import OfferedType
from server.identity.domain.relations import RelationDef
from server.identity.domain.type_tree import TypeEntry
from server.memory.api.models_bulk import (
    MemoryBulkSetInput,
    MemoryBulkSetOutput,
    _BulkSetEntry,
    _BulkSetResult,
)
from server.memory.api.models_crud import MemorySetInput
from server.memory.api.models_facts import FactsListInput, FactsRelatedInput
from server.memory.app import bulk_set, facts, pipeline, triple_projections, write_notes
from server.memory.app.bulk_rows import _BulkWriteState
from server.memory.app.bulk_verdicts import BulkVerdictPlan
from server.memory.app.extract.extract import _extraction_system_prompt
from server.memory.app.extract.parse import _parse_fact_list
from server.memory.app.extract.prompts import ENTITY_TYPES_HEADER, entity_types_block
from server.memory.app.extract.sweep import slim_sweep_system_prompt
from server.memory.app.identity import EntityIdentity
from server.memory.app.pipeline_state import WorkflowState
from server.memory.app.projections import value_sha256, write_entity_types
from server.memory.store import entity_type_rows
from server.memory.store.rows import MemoryRow
from tests.unit.ch_fake import RecordingCH
from tests.unit.llm_fake import ScriptedLLM

ROW = "00000000-0000-0000-0000-000000000001"
SCOPE = SimpleNamespace(org="o", namespace="n")


def _offered(types: Sequence[tuple[str, str]]) -> list[OfferedType]:
    """Offered types of these (name, description), with no alias or parent type."""
    return [OfferedType(name, description, (), "") for name, description in types]


def _prompt(types: Sequence[tuple[str, str]] = (), verbs: Sequence[str] = (), **kw: Any) -> str:
    return _extraction_system_prompt(
        False,
        existing_memories=None,
        namespace_categories=kw.pop("categories", None),
        custom_instructions=kw.pop("instructions", ""),
        types_block=entity_types_block(_offered(types), list(verbs)),
        **kw,
    )


def _accepts(
    monkeypatch: pytest.MonkeyPatch,
    *types: str,
    verbs: tuple[str, ...] = (),
    aliases: dict[str, tuple[str, ...]] | None = None,
) -> None:
    """The namespace accepts these types (with `aliases` by type) and verbs."""
    from server.identity.app import namespace_ontology

    defs = [RelationDef(v) for v in verbs]
    snapshot = namespace_ontology.OntologySnapshot(
        relations=relations.index(defs),
        relation_map=relation_map.build(defs),
        types=type_tree.build(TypeEntry(t, "accepted", (aliases or {}).get(t, ())) for t in types),
        offerable=ontology_offer.build(
            ((t, "", (aliases or {}).get(t, ()), "") for t in types), ((v, ()) for v in verbs)
        ),
    )

    async def load_snapshot(org: str, namespace: str) -> namespace_ontology.OntologySnapshot:
        return snapshot

    monkeypatch.setattr(namespace_ontology, "load_snapshot", load_snapshot)


@pytest.mark.asyncio
async def test_a_failed_ontology_read_extracts_without_types_and_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from server.identity.app import namespace_ontology

    async def down(org: str, namespace: str) -> Any:
        raise RuntimeError("TIMEOUT")

    monkeypatch.setattr(namespace_ontology, "load_snapshot", down)
    noted: list[tuple[str, str]] = []
    monkeypatch.setattr(
        pipeline.degradations, "partial", lambda op, reason, *_a: noted.append((op, reason))
    )
    state = WorkflowState(org="o", namespace="n", agent="a", user_id="u")
    await pipeline._read_ontology(state)
    assert state.ontology is None
    assert await pipeline._offer_blocks(state, [{"role": "user", "content": "x"}]) == ("", "")
    assert noted == [("memory.set_from_messages", "entity_types_unread")]


@pytest.mark.parametrize(("tags", "reads"), [([], 1), (["source:claude-code"], 0)])
@pytest.mark.asyncio
async def test_a_session_capture_reads_no_ontology(
    monkeypatch: pytest.MonkeyPatch, tags: list[str], reads: int
) -> None:
    import server.memory.app.extract as mx
    from server.identity.app import namespace_ontology
    from server.identity.domain import ontology_layers
    from server.llm.client import LLMResult

    asked: list[str] = []
    noted: list[str] = []

    async def load(org: str, namespace: str) -> namespace_ontology.OntologySnapshot:
        asked.append(namespace)
        return ontology_layers.derive(ontology_layers.build_base(), [])

    async def extract(*_a: Any, **_k: Any) -> Any:
        return mx.ExtractionResult(
            facts=[],
            llm_result=LLMResult(text="", tokens_in=1, tokens_out=1, provider="p", model="m"),
        )

    monkeypatch.setattr(namespace_ontology, "load_snapshot", load)
    monkeypatch.setattr(mx, "extract_from_messages", extract)
    monkeypatch.setattr(
        pipeline.degradations, "partial", lambda _op, reason, *_a: noted.append(reason)
    )
    state = WorkflowState(
        org="o", namespace="n", agent="a", messages=[{"role": "user", "content": "x"}]
    )
    state.extra_tags = tags
    await pipeline._step_llm_extract(state, {})
    assert asked == ["n"] * reads
    # the read succeeded: a failed one would note `entity_types_unread`
    assert noted == [] and (state.ontology is not None) == bool(reads)


def test_a_namespace_without_types_keeps_its_prompt() -> None:
    assert _prompt(verbs=["owns"]) == _prompt()


def test_the_types_block_follows_the_categories_and_precedes_the_caller() -> None:
    prompt = _prompt(
        categories=[{"name": "billing", "description": "money"}],
        instructions="be brief",
        types=[("service", "A deployed\nservice"), ("team", "")],
        verbs=["owns"],
    )
    categories = prompt.index("NAMESPACE CATEGORIES")
    types = prompt.index(ENTITY_TYPES_HEADER)
    assert categories < types < prompt.index("ADDITIONAL CALLER INSTRUCTIONS")
    block = prompt[types:]
    assert "  - service: A deployed service\n  - team\n" in block
    assert '"entity_types": {"<an entity of the fact>": "service"}' in block
    # A denied relation, an undated end and a reversed wording keep the text's own words;
    # a dated end keeps the listed word and its `valid_to`.
    assert (
        "\nPrefer these relation words when one names the relation the text states: owns\n"
        'Each reads subject first, as written ("a written_by b": b wrote a), so a wording '
        "that runs the other way swaps subject and object. A relation the text denies keeps "
        'words of its own ("does_not_use", not "uses"), and so does one it says has ended '
        "without saying when; one that ended on a date keeps the listed word, with that "
        "date as the fact's `valid_to`.\n"
    ) in block


def test_the_sweep_prompt_carries_the_types_block() -> None:
    types = [("service", "A deployed service")]
    block = entity_types_block(_offered(types), [])
    # The block last in the prompt, with no caller instructions after it.
    assert slim_sweep_system_prompt(_prompt(types, instructions="be brief"), block).endswith(block)
    # Caller instructions that quote the header stay out of the sweep's prompt.
    quoting = _prompt(instructions=f"{ENTITY_TYPES_HEADER}: service, team")
    assert ENTITY_TYPES_HEADER not in slim_sweep_system_prompt(quoting, "")


def _stored(*keys: str) -> Any:
    """A stand-in for memory.bulk_set, or for the batch write under it, whose result of
    each entry, by key, is a row that states its facts when its key is among `keys` (all
    when none are given), answered with its notes as a pass answers them."""

    async def write(bulk_input: Any, **_kw: Any) -> MemoryBulkSetOutput:
        state = _BulkWriteState()
        state.results = [
            _BulkSetResult(memory_key=e.memory_key, version=1) for e in bulk_input.entries
        ]
        for r in state.results:
            r._states_facts = not keys or r.memory_key in keys
        state.notes = await bulk_set._entry_notes(bulk_input, state)
        return bulk_set._bulk_output(bulk_input, state, BulkVerdictPlan(), {})

    return write


def test_a_fact_keeps_the_types_of_its_own_entities() -> None:
    reply = {
        "facts": [
            {
                "key": "billing_owner",
                "value": "The Billing API belongs to Maria.",
                "entities": ["Billing API", "Maria"],
                "entity_types": {"billing api": " Service ", "Maria": "Person", "x": "team"},
            },
            {"key": "k2", "value": "v", "entities": ["maria"], "entity_types": ["person"]},
        ]
    }
    first, second = _parse_fact_list(json.dumps(reply))
    assert first.entity_types == {"billing api": "service", "maria": "person"}
    assert second.entity_types == {}


@pytest.mark.asyncio
async def test_the_write_step_gives_each_entry_its_accepted_types(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    RecordingCH(strict=False).install(monkeypatch)
    entries: list[_BulkSetEntry] = []

    async def write(bulk_input: Any) -> MemoryBulkSetOutput:
        entries.extend(bulk_input.entries)
        return await _stored()(bulk_input)

    monkeypatch.setattr(bulk_set, "handle_memory_bulk_set", write)
    _accepts(monkeypatch, "Service", aliases={"Service": ("svc",)})
    state = WorkflowState(
        org="o",
        namespace="n",
        agent="a",
        user_id="u",
        extracted_facts=[
            {
                "key": "billing_owner",
                "value": "The billing API is owned by payments.",
                "entities": ["Billing API", "payments", "ledger"],
                "entity_types": {"billing api": "service", "payments": "team", "ledger": "SVC"},
            },
            {"key": "user_tea", "value": "User drinks green tea."},
        ],
    )
    await pipeline._step_bulk_write(state, {})
    # By the type's name or an alias, in any case; the entity as its triples store it.
    types = {"billing api": "Service", "ledger": "Service"}
    assert [(e.memory_key, e._types, e.entity_types) for e in entries] == [
        ("billing_owner", types, None),
        ("user_tea", None, None),
    ]
    assert [(n.name, n.reason, n.suggest) for n in state.ontology_notes] == [
        ("team", "type_unregistered", "")
    ]


@pytest.mark.asyncio
async def test_an_ingest_offers_the_accepted_types_and_writes_the_ones_the_model_gave(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    RecordingCH(strict=False).install(monkeypatch)
    _accepts(monkeypatch, "Service")
    fact = {
        "key": "billing_owner",
        "value": "The billing API is owned by payments.",
        "entities": ["billing api", "payments"],
        "entity_types": {"billing api": "service", "payments": "team"},
    }
    llm = ScriptedLLM([json.dumps({"facts": [fact]}), '{"facts": []}'], repeat_last=True)
    monkeypatch.setattr("server.memory.app.extract.extract._extractor_client", lambda **_: llm)
    entries: list[_BulkSetEntry] = []

    async def write(bulk_input: Any) -> MemoryBulkSetOutput:
        entries.extend(bulk_input.entries)
        return MemoryBulkSetOutput(
            written=[_BulkSetResult(memory_key=e.memory_key, version=1) for e in bulk_input.entries]
        )

    monkeypatch.setattr(bulk_set, "handle_memory_bulk_set", write)
    state = WorkflowState(
        org="o",
        namespace="n",
        agent="a",
        user_id="u",
        messages=[{"role": "user", "content": "The billing API is owned by payments."}],
        coverage_sweep=False,
        llm_cache=False,
    )
    await pipeline._step_llm_extract(state, {})
    assert ENTITY_TYPES_HEADER in llm.calls[0].system
    assert "  - Service\n" in llm.calls[0].system
    await pipeline._step_bulk_write(state, {})
    assert [e._types for e in entries] == [{"billing api": "Service"}]


@pytest.mark.asyncio
async def test_an_ingest_notes_each_term_once_and_warns_of_all_but_an_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    RecordingCH(strict=False).install(monkeypatch)
    monkeypatch.setattr(bulk_set, "_write_batch", _stored())
    _accepts(monkeypatch, "Service")
    from server.identity.app import namespace_ontology

    snapshot = await namespace_ontology.load_snapshot("o", "n")
    rel = RelationDef("customer_of", aliases=("client_of",))
    accepted = replace(snapshot, relation_map=relation_map.build([rel]))

    async def load_snapshot(org: str, namespace: str) -> namespace_ontology.OntologySnapshot:
        return accepted

    monkeypatch.setattr(namespace_ontology, "load_snapshot", load_snapshot)
    counted: list[tuple[str, int]] = []
    monkeypatch.setattr(
        write_notes.metrics, "record_ontology_notes", lambda r, n=1: counted.append((r, n))
    )
    fact = {"entities": ["acme", "bob"], "entity_types": {"bob": "gizmo"}}
    state = WorkflowState(
        org="o",
        namespace="n",
        agent="a",
        user_id="u",
        extracted_facts=[
            {**fact, "key": "k1", "value": "v1", "relations": [["acme", "client_of", "bob"]]},
            {**fact, "key": "k2", "value": "v2", "relations": [["acme", "renews_on", "may"]]},
        ],
    )
    await pipeline._step_bulk_write(state, {})
    notes = list(state.ontology_notes)
    assert [(n.name, n.reason) for n in notes] == [
        ("client_of", "alias"),
        ("gizmo", "type_unregistered"),
        ("renews_on", "unregistered"),
    ]
    assert write_notes.warning_texts(notes) == [
        "gizmo is not an entity type here; the memory was stored, the type was not. "
        "Accepted types include Service.",
        "renews_on is not a relation in this namespace's vocabulary; the fact was stored as "
        "written. Nothing to do.",
    ]
    # The bulk write answers and counts each fact's notes once it is stored.
    assert [[n["reason"] for n in r["ontology_notes"]] for r in state.written] == [
        ["alias", "type_unregistered"],
        ["unregistered", "type_unregistered"],
    ]
    assert counted == [
        ("alias", 1),
        ("type_unregistered", 1),
        ("unregistered", 1),
        ("type_unregistered", 1),
    ]


@pytest.mark.asyncio
async def test_an_ingest_notes_only_the_facts_whose_rows_state_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fact the bulk write refused, found unchanged or merged stored nothing a note
    could describe: neither its type nor its verb note is answered or counted."""
    RecordingCH(strict=False).install(monkeypatch)
    monkeypatch.setattr(bulk_set, "_write_batch", _stored("k1"))
    _accepts(monkeypatch, "Service", verbs=("owns",))
    counted: list[tuple[str, int]] = []
    monkeypatch.setattr(
        write_notes.metrics, "record_ontology_notes", lambda r, n=1: counted.append((r, n))
    )
    fact = {"entities": ["acme", "bob"]}
    state = WorkflowState(
        org="o",
        namespace="n",
        agent="a",
        user_id="u",
        extracted_facts=[
            {**fact, "key": "k1", "value": "v1", "entity_types": {"bob": "gizmo"}},
            {
                **fact,
                "key": "k2",
                "value": "v2",
                "entity_types": {"acme": "widget"},
                "relations": [["acme", "renews_on", "may"]],
            },
        ],
    )
    await pipeline._step_bulk_write(state, {})
    assert [(n.name, n.reason) for n in state.ontology_notes] == [("gizmo", "type_unregistered")]
    assert counted == [("type_unregistered", 1)]


def test_a_type_for_an_entity_its_fact_does_not_name_is_dropped_without_a_note() -> None:
    """The extractor, not the caller, gave the type: there is no `entity_types` to fix,
    so the `entity_not_named` note a direct write gets is left out, and the type too."""
    snapshot = SimpleNamespace(
        relation_map=relation_map.build([]),
        types=type_tree.build([TypeEntry("Service", "accepted", ())]),
        cold=False,
        relation_state=lambda _spelling, _stored: None,
    )
    fact = {"entities": ["billing api", "x"], "entity_types": {"x": "service"}}
    assert pipeline._fact_notes(snapshot, fact, [], {}) == ([], {})


@pytest.mark.asyncio
async def test_a_failed_ontology_read_drops_the_notes_and_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from server.identity.app import namespace_ontology
    from server.identity.store import ontology as ontology_store

    class Down:
        async def query_all(self, *_a: Any, **_k: Any) -> Any:
            raise RuntimeError("ontology read")

    noted: list[tuple[str, str]] = []
    monkeypatch.setattr(namespace_ontology._ontology_cache, "get", lambda _k: None)
    monkeypatch.setattr(ontology_store, "_default_client", lambda: Down())
    monkeypatch.setattr(
        namespace_ontology.degradations,
        "partial",
        lambda op, reason, *_a: noted.append((op, reason)),
    )
    state = WorkflowState(org="o", namespace="n", agent="a", user_id="u")
    facts_ = [{"relations": [["a", "owns", "b"]], "entity_types": {"a": "service"}}]
    assert await pipeline._write_snapshot(state, facts_) is None
    assert noted == [("identity", "ontology_unread")]
    assert pipeline._fact_notes(None, facts_[0], [("a", "owns", "b")], {}) == ([], {})


AT = datetime(2026, 1, 2, 3, 4, 5)
# A typing stored before AT, and one a replica whose clock runs ahead of this one stored.
BEFORE, AHEAD = datetime(2026, 1, 1), datetime(2026, 1, 2, 3, 9, 5, 250000)
_IDENTITY = {"org": "o", "namespace": "n", "user_id": "u", "agent": "a", "session_id": "-"}


def _entry(key: str, value: str, entities: list[str], **kw: Any) -> _BulkSetEntry:
    """A bulk entry whose canonical types (`_types`) are those it sent as `entity_types`,
    or `types` an extraction gave it."""
    types = kw.pop("types", None)
    entry = _BulkSetEntry(memory_key=key, value=value, entities=entities, **kw)
    entry._types = entry.entity_types if types is None else types
    return entry


def _bulk(*entries: _BulkSetEntry) -> MemoryBulkSetInput:
    return MemoryBulkSetInput(org="o", namespace="n", agent="a", user_id="u", entries=list(entries))


def _held(key: str, sha: str, entities: list[str], memory_id: str = ROW) -> MemoryRow:
    """The live row of `key` a bulk write read before it wrote."""
    return MemoryRow(
        **_IDENTITY,
        memory_id=memory_id,
        memory_key=key,
        memory_type="semantic",
        value="v",
        confidence=1.0,
        version=1,
        pinned=False,
        created_at=AT,
        expires_at=None,
        entities=entities,
        content_sha256=sha,
    )


def _typed(ch: RecordingCH) -> list[tuple[str, str]]:
    return [(r["entity"], r["entity_type"]) for r in ch.inserted("loom.entity_type_rows")]


def _typed_in(sha: str, *names: str, latest: datetime = BEFORE) -> RecordingCH:
    """A client whose read of the names typed in a row's values (`typed_names`) finds those
    of `names` it asks for in the value `sha` of the row `ROW`, and another name in another
    of its values, typed last at `latest`."""

    def read(_sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        asked = [n for n in names if n in params["names"]]
        found = {"id": ROW, "sha": sha, "named": asked, "latest": BEFORE}
        return [found, {"id": ROW, "sha": "e" * 64, "named": ["elsewhere"], "latest": latest}]

    return RecordingCH().on("groupUniqArrayIf(entity", read)


@pytest.mark.asyncio
async def test_the_write_stores_each_type_with_the_identity_of_the_row_it_types() -> None:
    ch = RecordingCH()  # strict: an extraction's types of new keys read nothing
    bulk = _bulk(
        _entry(
            "k", "v", ["Billing API", "maria"], types={"billing api": "service", "maria": "person"}
        ),
        _entry("k2", "w", ["payments"]),
    )
    sha = value_sha256(bulk.entries[0])
    typed = [(bulk.entries[0], ROW, sha), (bulk.entries[1], ROW, value_sha256(bulk.entries[1]))]
    await write_entity_types(bulk, typed, {}, typed_at=AT, ch=ch)
    row = {**_IDENTITY, "memory_id": ROW, "content_sha256": sha, "memory_key": "k", "typed_at": AT}
    assert ch.inserted("loom.entity_type_rows") == [
        {**row, "entity": "billing api", "entity_type": "service"},
        {**row, "entity": "maria", "entity_type": "person"},
    ]


@pytest.mark.parametrize("stored_sha", ["restated", "f" * 64])
@pytest.mark.asyncio
async def test_a_map_to_a_stored_key_clears_each_other_entity_its_value_types(
    stored_sha: str,
) -> None:
    """The row keeps its id, so the type rows an earlier write gave the value it now holds
    vote again, whether the entry restates the stored value or sends one the row held
    before: each entity the entry or the stored row names that a typing names in that
    value and the map leaves out gets a clear. The read asks for those names alone, by key
    range, so a typing of another name, or of another value of the row, is left."""
    entry = _entry("k", "Platform owns atlas.", ["platform"], entity_types={"platform": "team"})
    sha = value_sha256(entry)
    ch = _typed_in(sha, "atlas", "platform", "ivy")
    stored = {"k": _held("k", sha if stored_sha == "restated" else stored_sha, ["atlas"])}
    await write_entity_types(_bulk(entry), [(entry, ROW, sha)], stored, typed_at=AT, ch=ch)
    assert _typed(ch) == [("atlas", ""), ("platform", "team")]
    (read,) = ch.statements("FROM loom.entity_type_rows")
    assert (read.params["ids"], read.params["names"]) == ([ROW], ["atlas", "platform"])


@pytest.mark.asyncio
async def test_a_bulk_entry_clears_no_entity_only_another_entry_names() -> None:
    """One read asks every entry's names, so a value can come back with a typing of an
    entity only another entry names: an entry clears only what it or its stored row names,
    as a point write does, so neither entry here clears the other's entity."""
    other = "00000000-0000-0000-0000-000000000009"
    ours = _entry("k", "Platform shipped.", ["platform"], entity_types={"platform": "team"})
    theirs = _entry("k2", "Atlas shipped.", ["atlas"], entity_types={"atlas": "service"})
    values = {ROW: value_sha256(ours), other: value_sha256(theirs)}

    def read(_sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        # Each value holds an earlier typing of both entities.
        asked = [n for n in ("atlas", "platform") if n in params["names"]]
        return [
            {"id": i, "sha": sha, "named": asked, "latest": BEFORE} for i, sha in values.items()
        ]

    ch = RecordingCH().on("groupUniqArrayIf(entity", read)
    stored = {
        "k": _held("k", values[ROW], ["platform"]),
        "k2": _held("k2", values[other], ["atlas"], memory_id=other),
    }
    typed = [(ours, ROW, values[ROW]), (theirs, other, values[other])]
    await write_entity_types(_bulk(ours, theirs), typed, stored, typed_at=AT, ch=ch)
    assert [
        (r["memory_id"], r["entity"], r["entity_type"]) for r in ch.inserted("entity_type_rows")
    ] == [
        (ROW, "platform", "team"),
        (other, "atlas", "service"),
    ]


@pytest.mark.parametrize(
    ("latest", "typed_at"), [(BEFORE, AT), (AHEAD, datetime(2026, 1, 2, 3, 9, 5, 251000))]
)
@pytest.mark.asyncio
async def test_a_typing_of_a_stored_row_is_stamped_past_its_latest(
    latest: datetime, typed_at: datetime
) -> None:
    """A typing stored by a replica whose clock runs ahead of this one would outrank a later
    re-type in the vote: a write over the row stamps its own past it. An extraction's types
    add to the value's typing and clear nothing: the read asks for the names it types, for
    the stamp, and none its row names besides."""
    mapped = _entry("k", "v", ["maria"], entity_types={"maria": "person"})
    extracted = _entry("k2", "w", ["atlas"], types={"atlas": "team"})
    ch = _typed_in(value_sha256(mapped), "ledger", latest=latest)
    typed = [(mapped, ROW, value_sha256(mapped)), (extracted, ROW, value_sha256(extracted))]
    stored = {"k": _held("k", "f" * 64, ["ledger"]), "k2": _held("k2", "f" * 64, ["ivy"])}
    await write_entity_types(_bulk(mapped, extracted), typed, stored, typed_at=AT, ch=ch)
    (read,) = ch.statements("FROM loom.entity_type_rows")
    assert read.params["names"] == ["atlas", "ledger", "maria"]
    assert [
        (r["entity"], r["entity_type"], r["typed_at"]) for r in ch.inserted("entity_type_rows")
    ] == [
        ("ledger", "", typed_at),
        ("maria", "person", typed_at),
        ("atlas", "team", typed_at),
    ]


@pytest.mark.asyncio
async def test_a_batchs_typed_names_merge_across_the_statements_that_read_them() -> None:
    """Each statement of the read answers the names of its part: a value's names are the
    union of its parts', and a row's latest typing the latest of them."""
    names = [f"entity {n:04}".ljust(200, "x") for n in range(500)]
    value = (ROW, "c" * 64)

    def read(_sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        first = params["names"][0]
        at = AHEAD if first == names[0] else BEFORE
        return [{"id": ROW, "sha": "c" * 64, "named": [first], "latest": at}]

    ch = RecordingCH().on("groupUniqArrayIf(entity", read)
    got = await entity_type_rows.typed_names(
        ch, org="o", namespace="n", values={value}, names=names
    )
    reads = ch.statements("FROM loom.entity_type_rows")
    assert len(reads) > 1
    assert got.named == {value: {r.params["names"][0] for r in reads}}
    assert got.latest == {ROW: AHEAD}


@pytest.mark.asyncio
async def test_a_failed_read_of_the_stored_typings_still_writes_the_new_keys_types() -> None:
    """The types of a new key's row need no read: they land, and the failure is raised for
    the caller to note."""

    def refuse(_sql: str, _params: dict[str, Any]) -> list[dict[str, Any]]:
        raise RuntimeError("TOO_MANY_ROWS")

    ch = RecordingCH().on("groupUniqArrayIf(entity", refuse)
    held = _entry("k", "v", ["maria"], entity_types={"maria": "person"})
    new = _entry("k2", "w", ["atlas"], entity_types={"atlas": "team"})
    other = "00000000-0000-0000-0000-000000000009"
    typed = [(held, ROW, value_sha256(held)), (new, other, value_sha256(new))]
    with pytest.raises(RuntimeError, match="TOO_MANY_ROWS"):
        await write_entity_types(
            _bulk(held, new), typed, {"k": _held("k", "f" * 64, [])}, typed_at=AT, ch=ch
        )
    assert _typed(ch) == [("atlas", "team")]


@pytest.mark.asyncio
async def test_a_map_to_a_new_key_writes_its_types_alone() -> None:
    """A new key's row has an id no type row names: nothing to read or clear."""
    ch = RecordingCH()  # strict: any read fails the test
    entry = _entry("k", "v", ["maria"], entity_types={"maria": "person"})
    sha = value_sha256(entry)
    other = {"k": _held("k", sha, ["maria"], memory_id="00000000-0000-0000-0000-000000000009")}
    for stored in ({}, other):  # no stored row, or one this entry did not keep the id of
        await write_entity_types(_bulk(entry), [(entry, ROW, sha)], stored, typed_at=AT, ch=ch)
    assert _typed(ch) == [("maria", "person"), ("maria", "person")]


@pytest.mark.asyncio
async def test_an_empty_map_clears_each_entity_the_entry_or_its_stored_row_names() -> None:
    entry = _entry("k", "v", ["maria"], entity_types={})
    sha = value_sha256(entry)
    ch = _typed_in(sha, "atlas", "maria")
    stored = {"k": _held("k", sha, ["atlas", "_none_"])}
    await write_entity_types(_bulk(entry), [(entry, ROW, sha)], stored, typed_at=AT, ch=ch)
    assert _typed(ch) == [("atlas", ""), ("maria", "")]


@pytest.mark.asyncio
async def test_a_bulk_entry_types_an_entity_it_names_only_as_a_relation_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An entry's types are those of the entities it names in `entities` or as an end of
    a triple it keeps (`ontology_notes.named_set`); another draws `entity_not_named`."""
    _accepts(monkeypatch, "service", "team", verbs=("owns",))
    entry = _BulkSetEntry(
        memory_key="k",
        value="Platform owns the ledger.",
        entities=["platform"],
        relations=[("platform", "owns", "Ledger")],
        entity_types={"Ledger": "service", "platform": "team", "gone": "team"},
    )
    plain = _BulkSetEntry(memory_key="k2", value="w", entities=["atlas"])
    notes = await bulk_set._entry_notes(_bulk(entry, plain), _BulkWriteState())
    assert (entry._types, plain._types) == ({"ledger": "service", "platform": "team"}, None)
    assert [[(n.name, n.reason) for n in each] for each in notes] == [
        [("gone", "entity_not_named")],
        [],
    ]


@pytest.mark.parametrize(("restates", "stored"), [(True, {"acme": "account"}), (False, {})])
@pytest.mark.asyncio
async def test_an_entry_that_sends_no_entities_is_judged_against_the_row_whose_value_it_restates(
    monkeypatch: pytest.MonkeyPatch, restates: bool, stored: dict[str, str]
) -> None:
    """The stored row keeps its entities when the entry restates its value, so a type of
    one of them is stored; over another value the entry names none yet."""
    _accepts(monkeypatch, "account")
    entry = _BulkSetEntry(memory_key="k", value="Acme renewed.", entity_types={"Acme": "account"})
    state = _BulkWriteState()
    state.existing_rows = {"k": _held("k", "s", ["acme", "_none_"])}
    state.existing_sha = {"k": value_sha256(entry) if restates else "f" * 64}
    (notes,) = await bulk_set._entry_notes(_bulk(entry), state)
    assert entry._types == stored
    assert [n.reason for n in notes] == ([] if restates else ["entity_not_named"])


@pytest.mark.asyncio
async def test_a_pair_that_does_not_resolve_over_the_stored_value_keeps_its_entitys_type() -> None:
    """The pair drew a note and is not stored, so the entity it names keeps its typing:
    only an entity the map leaves out is cleared."""
    entry = _entry("k", "v", ["maria", "atlas"], entity_types={"maria": "person", "Atlas": "gizmo"})
    entry._types = {"maria": "person"}  # `gizmo` names no accepted type
    sha = value_sha256(entry)
    ch = _typed_in(sha, "maria", "atlas", "ledger")
    stored = {"k": _held("k", sha, ["maria", "atlas", "ledger"])}
    await write_entity_types(_bulk(entry), [(entry, ROW, sha)], stored, typed_at=AT, ch=ch)
    assert _typed(ch) == [("ledger", ""), ("maria", "person")]


@pytest.mark.asyncio
async def test_an_unchanged_entry_that_sent_types_types_its_stored_row() -> None:
    """The skip gate answers it unchanged with no `memory_id` on its result; it types the
    row `state.unchanged` names, and its result says it stated facts, so its notes are
    answered."""
    entry = _entry("k", "v", ["maria"], entity_types={"maria": "person"})
    plain = _entry("k2", "w", ["atlas"])  # sent no map: an unchanged entry writes nothing
    sha = value_sha256(entry)
    ch = _typed_in(sha, "atlas", "maria")
    state = _BulkWriteState()
    state.now_utc = AT.replace(tzinfo=UTC)  # the batch's clock is aware; stored typings naive
    state.results = [
        _BulkSetResult(memory_key="k", version=0),
        _BulkSetResult(memory_key="k2", version=0),
    ]
    state.unchanged = {"k": (ROW, sha), "k2": (ROW, value_sha256(plain))}
    state.existing_rows = {"k": _held("k", sha, ["maria", "atlas"]), "k2": _held("k2", "", [])}
    bulk_set._mark_stated_facts(_bulk(entry, plain), state)
    await bulk_set._write_types(ch, _bulk(entry, plain), state)
    assert _typed(ch) == [("atlas", ""), ("maria", "person")]
    assert {(r["content_sha256"], r["typed_at"]) for r in ch.inserted("loom.entity_type_rows")} == {
        (sha, AT)
    }
    assert (state.types_resolved, [r._states_facts for r in state.results]) == (1, [True, False])


@pytest.mark.asyncio
async def test_an_unchanged_high_row_gets_no_type() -> None:
    ch = RecordingCH()
    entry = _entry("k", "v", ["maria"], entity_types={"maria": "person"})
    state = _BulkWriteState()
    state.results = [_BulkSetResult(memory_key="k", version=0)]
    state.unchanged = {"k": (ROW, value_sha256(entry))}
    held = _held("k", value_sha256(entry), ["maria"]).model_copy(update={"sensitivity": "high"})
    state.existing_rows = {"k": held}
    bulk_set._mark_stated_facts(_bulk(entry), state)
    await bulk_set._write_types(ch, _bulk(entry), state)
    assert (ch.inserted("loom.entity_type_rows"), state.results[0]._states_facts) == ([], False)


@pytest.mark.asyncio
async def test_a_failed_type_write_leaves_the_batch_standing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    noted: list[tuple[str, str]] = []

    async def fails(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("insert refused")

    monkeypatch.setattr(bulk_set, "write_entity_types", fails)
    monkeypatch.setattr(
        bulk_set.degradations, "partial", lambda op, reason, *_a: noted.append((op, reason))
    )
    state = _BulkWriteState()
    state.results = [_BulkSetResult(memory_key="k", version=1, memory_id=ROW)]
    state.memory_rows = [{"memory_id": ROW, "memory_key": "k", "version": 1, "status": "active"}]
    entry = _entry("k", "v", ["maria"], entity_types={"maria": "person"})
    bulk_set._mark_stated_facts(_bulk(entry), state)
    await bulk_set._write_types(RecordingCH(), _bulk(entry), state)
    assert noted == [("memory.bulk_set", "entity_types_dropped")]
    # Counted before the insert: the pair resolved, and the degradation says it is unstored.
    assert state.types_resolved == 1


@pytest.mark.parametrize(
    "types",
    [
        {},
        {
            "plain": {"billing api": "service"},
            "secret": {"maria": "person"},
            "held": {"atlas": "team"},
        },
    ],
)
@pytest.mark.asyncio
async def test_a_typed_batch_types_each_row_whose_triples_it_writes_and_never_a_high_one(
    monkeypatch: pytest.MonkeyPatch, types: dict[str, dict[str, str]]
) -> None:
    """A row's types are written with its triples: a 'high' row gets neither, and a proposal
    its writer's review holds gets both, which count once it is accepted (it keeps its id
    and value), and answers its notes."""

    async def nothing(*_a: Any, **_k: Any) -> None:
        return None

    for name in (
        "_drop_undeclared_of_rows_made_high",
        "_bulk_settle_then_audit",
        "write_entity_vectors",
        "write_entity_edges",
        "write_derived_facts",
    ):
        monkeypatch.setattr(bulk_set, name, nothing)
    projected: dict[str, list[str]] = {}

    async def triples(input: Any, results: Any, **_k: Any) -> None:
        projected["triples"] = [r.memory_key for r in results]

    async def write(input: Any, rows: Any, stored: Any, **_k: Any) -> None:
        projected["types"] = [e.memory_key for e, _id, _sha in rows]

    monkeypatch.setattr(bulk_set, "write_entity_triples", triples)
    monkeypatch.setattr(bulk_set, "write_entity_types", write)
    keys = ("plain", "secret", "held")
    ids = {k: f"00000000-0000-0000-0000-00000000000{n}" for n, k in enumerate(keys, 1)}
    bulk = _bulk(
        _entry("plain", "v", ["Billing API"], types=types.get("plain")),
        _entry("secret", "v", ["maria"], types=types.get("secret")),
        _entry("held", "v", ["atlas"], types=types.get("held")),
    )
    state = _BulkWriteState()
    state.results = [_BulkSetResult(memory_key=k, version=1, memory_id=ids[k]) for k in keys]
    state.memory_rows = [
        {"memory_id": ids["plain"], "memory_key": "plain", "version": 1, "status": "active"},
        {
            "memory_id": ids["secret"],
            "memory_key": "secret",
            "version": 1,
            "status": "active",
            "sensitivity": "high",
        },
        {"memory_id": ids["held"], "memory_key": "held", "version": 1, "status": "proposed"},
    ]
    bulk_set._mark_stated_facts(bulk, state)
    await bulk_set._bulk_run_projections(RecordingCH(), bulk, state, None, None, {})  # type: ignore[arg-type]
    written = ["plain", "held"]
    assert projected == ({"triples": written, "types": written} if types else {"triples": written})
    assert [r._states_facts for r in state.results] == [True, False, True]


def _point_row(**kw: Any) -> dict[str, Any]:
    """The `loom.memory` row a point write stored, naming acme and bob."""
    return {
        **_IDENTITY,
        "memory_id": ROW,
        "memory_key": "k",
        "content_sha256": "c" * 64,
        "status": "active",
        "tombstoned_at": None,
        "sensitivity": "",
        "expires_at": None,
        "entities": ["acme", "bob", "_none_"],
        "updated_at": AT,
        **kw,
    }


async def _project(
    ch: Any,
    types: dict[str, str] | None,
    relations: Sequence[tuple[str, str, str]] = (),
    *,
    sent: Sequence[str] | None = None,
    keep_from: str | None = None,
    revised: bool = False,
    also_named: Sequence[str] = (),
    row: dict[str, Any] | None = None,
) -> None:
    """`project_stated_types` of `types`, which resolved from a map naming `sent` (by
    default the entities of `types`)."""
    await triple_projections.project_stated_types(
        row or _point_row(),
        types,
        relations,
        sent=list(types or ()) if sent is None else sent,
        revised=revised,
        also_named=also_named,
        keep_from=keep_from,
        op="memory.set",
        ch=ch,
    )


@pytest.mark.asyncio
async def test_a_point_write_types_its_row_at_its_write_time() -> None:
    """A new key's row has an id no type row names: nothing to read or clear."""
    ch = RecordingCH()  # strict: any read fails the test
    await _project(ch, {"acme": "account"})
    row = {**_IDENTITY, "memory_id": ROW, "memory_key": "k", "content_sha256": "c" * 64}
    assert ch.inserted("loom.entity_type_rows") == [
        {**row, "entity": "acme", "entity_type": "account", "typed_at": AT}
    ]


@pytest.mark.asyncio
async def test_a_point_map_over_a_key_that_held_a_row_clears_each_other_entity_its_value_types() -> (
    None
):
    """The row keeps its id, so the type rows an earlier write gave the value it now holds
    vote again, the value unchanged or held before: each entity the row, the write or the
    row it replaces names that a typing names in that value and the map leaves out gets a
    clear. The read asks for those names alone, by key range, so a typing of another name,
    or of another value of the row, is left."""
    ch = _typed_in("c" * 64, "acme", "bob", "ivy")
    # A restatement that names `acme corp` now, with `{}`, of a row that named acme and bob.
    row = _point_row(entities=["acme corp"])
    await _project(ch, {}, revised=True, also_named=["acme", "bob", "_none_"], row=row)
    assert _typed(ch) == [("acme", ""), ("bob", "")]
    (read,) = ch.statements("FROM loom.entity_type_rows")
    assert (read.params["ids"], read.params["names"]) == ([ROW], ["acme", "acme corp", "bob"])
    ch = _typed_in("c" * 64, "acme", "bob", "ivy")
    await _project(ch, {"acme": "account"}, revised=True)
    assert _typed(ch) == [("acme", "account"), ("bob", "")]


@pytest.mark.asyncio
async def test_a_point_pair_that_does_not_resolve_over_its_value_keeps_the_type() -> None:
    """`Bob` was sent with a type that did not resolve: it drew a note and is not stored,
    so bob's typing stands, and only the entity the map leaves out is cleared."""
    ch = _typed_in("c" * 64, "acme", "bob")
    await _project(ch, {"acme": "account"}, sent=["acme", "Bob"], revised=True)
    assert _typed(ch) == [("acme", "account")]
    ch = _typed_in("c" * 64, "acme", "bob")
    await _project(ch, {}, sent=["Bob"], revised=True)
    assert _typed(ch) == [("acme", "")]


@pytest.mark.parametrize("apart", [False, True])
@pytest.mark.asyncio
async def test_a_merge_types_the_writers_own_row_unless_the_write_is_stored_apart(
    monkeypatch: pytest.MonkeyPatch, apart: bool
) -> None:
    """A merge into the writer's own row types it over the value it holds, with the map as
    sent and the entities the write names, which a map may clear beside the row's; a
    labelled write stored in its target's derived shadow states no fact on a target row,
    so it types none and its answer says it stated nothing."""
    import server.memory.store as memory_repo
    from server.memory.app import conflicts, set_commit

    typed: list[tuple[str, Any, list[str], list[str]]] = []

    async def get_by_id(*_a: Any, **_k: Any) -> MemoryRow:
        return _held("k2", "s", ["acme", "bob"])

    async def project(
        row: Any, types: Any, _relations: Any, *, sent: Any, also_named: Any, **_k: Any
    ) -> None:
        typed.append((row["memory_id"], types, list(sent), list(also_named)))

    async def nothing(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(memory_repo, "get_by_id", get_by_id)
    monkeypatch.setattr(conflicts, "auto_reinforce_peer", nothing)
    monkeypatch.setattr(set_commit, "record_drop", lambda *_a, **_k: None)
    monkeypatch.setattr(set_commit, "project_stated_types", project)
    body = MemorySetInput(
        **_IDENTITY, memory_key="k", value="v", entity_types={"Acme": "account", "bob": "gizmo"}
    )
    w = SimpleNamespace(
        input=body,
        retyped_from="",
        version=1,
        new_sha="sha",
        stored_apart=apart,
        memory_row={"entities": ["acme corp"]},
        noted=write_notes.Noted([], {"acme": "account"}),
    )
    verdict = SimpleNamespace(existing_memory_id=ROW, merge_scope="", peers=[], refines=[])
    out = await set_commit._set_merge(w, None, None, verdict, [])  # type: ignore[arg-type]
    assert out._states_facts is not apart
    stated = (ROW, {"acme": "account"}, ["Acme", "bob"], ["acme corp"])
    assert typed == ([] if apart else [stated])


@pytest.mark.parametrize("held", [True, False])
@pytest.mark.asyncio
async def test_a_point_write_types_its_row_with_the_entities_of_the_row_it_replaces(
    monkeypatch: pytest.MonkeyPatch, held: bool
) -> None:
    """A map over a key that held a row may clear what that row named, beside what the new
    row names; a new key's write names no row it replaces."""
    from server.memory.app import set_commit

    stated: list[tuple[bool, list[str]]] = []

    async def nothing(*_a: Any, **_k: Any) -> None:
        return None

    async def project(*_a: Any, revised: bool, also_named: Any, **_k: Any) -> None:
        stated.append((revised, list(also_named)))

    monkeypatch.setattr(set_commit, "project_stated_relations", nothing)
    monkeypatch.setattr(set_commit, "project_stated_types", project)
    monkeypatch.setattr(set_commit, "follow_beside_response", lambda **_k: None)
    body = MemorySetInput(**_IDENTITY, memory_key="k", value="v", entity_types={})
    w = SimpleNamespace(
        input=body,
        stored_apart=False,
        memory_row={"entities": ["acme corp"]},
        noted=write_notes.Noted([], {}),
        had_existing_row=held,
        existing=_held("k", "s", ["acme", "bob"]) if held else None,
        stored_in="n",
        follows=[],
    )
    await set_commit._relations_and_follow(w, None)  # type: ignore[arg-type]
    assert stated == ([(True, ["acme", "bob"])] if held else [(False, [])])


@pytest.mark.asyncio
async def test_a_revision_that_sends_no_types_keeps_those_its_new_value_still_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _accepts(monkeypatch, "account")
    typed = [{"entity": "acme", "row_type": "account", "latest": BEFORE}]
    ch = RecordingCH().on("FROM loom.entity_type_rows", typed)
    await _project(ch, None, keep_from="0" * 64, row=_point_row(entities=["acme"]))
    (read,) = ch.statements("FROM loom.entity_type_rows")
    assert (read.params["id"], read.params["sha"], read.params["names"]) == (
        ROW,
        "0" * 64,
        ["acme"],
    )
    # Of the types the namespace accepts, as the vote counts them.
    assert read.params["acc"] == ["account"]
    # Copied under the new value, at the revision's time.
    assert [
        (r["entity_type"], r["content_sha256"], r["typed_at"])
        for r in ch.inserted("entity_type_rows")
    ] == [("account", "c" * 64, AT)]


@pytest.mark.asyncio
async def test_a_point_typing_is_stamped_past_its_rows_latest_from_a_clock_ahead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A re-type, a clear or a kept type outranks the typings the row holds in the vote,
    even those a replica whose clock runs ahead of this one stamped later than now."""
    past = datetime(2026, 1, 2, 3, 9, 5, 251000)
    ch = _typed_in("c" * 64, "acme", "bob", latest=AHEAD)
    await _project(ch, {"acme": "account"}, revised=True)
    assert [(r["entity"], r["typed_at"]) for r in ch.inserted("entity_type_rows")] == [
        ("acme", past),
        ("bob", past),
    ]
    _accepts(monkeypatch, "account")
    typed = [
        {"entity": "acme", "row_type": "account", "latest": BEFORE},
        {"entity": "bob", "row_type": "", "latest": AHEAD},  # typed only in another value
    ]
    ch = RecordingCH().on("FROM loom.entity_type_rows", typed)
    await _project(ch, None, keep_from="0" * 64)
    assert [(r["entity"], r["typed_at"]) for r in ch.inserted("entity_type_rows")] == [
        ("acme", past)
    ]


@pytest.mark.parametrize(
    ("new_sha", "sent", "keep_from"),
    [
        ("c" * 64, None, "f" * 64),  # a new value, no map: keep the old value's typing
        ("c" * 64, {"acme": "account"}, None),  # a map sets the types
        ("f" * 64, None, None),  # the same value: its own type rows vote on
    ],
)
@pytest.mark.asyncio
async def test_a_revision_keeps_the_old_values_types_only_when_it_changes_the_value_and_sends_none(
    monkeypatch: pytest.MonkeyPatch,
    new_sha: str,
    sent: dict[str, str] | None,
    keep_from: str | None,
) -> None:
    from server.memory.api.models_crud import MemoryUpdateInput
    from server.memory.app import update

    stated: list[tuple[Any, str | None, list[str]]] = []

    async def nothing(*_a: Any, **_k: Any) -> None:
        return None

    async def project(
        _row: Any, types: Any, *_a: Any, keep_from: str | None, also_named: Any, **_k: Any
    ) -> None:
        stated.append((types, keep_from, list(also_named)))

    monkeypatch.setattr(update, "project_stated_relations", nothing)
    monkeypatch.setattr(update, "project_stated_types", project)
    body = MemoryUpdateInput(**_IDENTITY, memory_key="k", value="v", entity_types=sent)
    body._types = sent
    existing = _held("k", "f" * 64, ["acme"])  # the row's value before the revision
    row = {"content_sha256": new_sha}
    await update._state_revision_facts(body, existing, row, "v", op="memory.update", ch=None)
    # A map may clear what the row named before the revision.
    assert stated == [(sent, keep_from, ["acme"])]


@pytest.mark.asyncio
async def test_a_revision_keeps_no_type_while_the_namespace_accepts_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _accepts(monkeypatch, verbs=("owns",))
    ch = RecordingCH()  # strict: any statement fails the test
    await _project(ch, None, keep_from="0" * 64)
    assert ch.calls == []


@pytest.mark.asyncio
async def test_a_revision_that_sends_no_types_keeps_none_while_the_vocabulary_is_unread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With nothing to carry over, the answer notes the unread vocabulary, not unwritten
    types."""
    from server.identity.app import namespace_ontology

    async def down(org: str, namespace: str) -> namespace_ontology.OntologySnapshot:
        raise RuntimeError("TIMEOUT")

    noted: list[tuple[str, str]] = []
    monkeypatch.setattr(namespace_ontology, "load_snapshot", down)
    monkeypatch.setattr(
        triple_projections.degradations,
        "partial",
        lambda op, reason, *_a: noted.append((op, reason)),
    )
    ch = RecordingCH()  # strict: any statement fails the test
    await _project(ch, None, keep_from="0" * 64)
    assert ch.calls == []
    assert noted == [("identity", "ontology_unread")]


@pytest.mark.parametrize(
    ("types", "row"),
    [
        (None, _point_row()),  # sends none, over an unchanged value or a new write
        ({"acme": "account"}, _point_row(sensitivity="high")),
        ({"acme": "account"}, _point_row(status="proposed")),
    ],
)
@pytest.mark.asyncio
async def test_no_type_row_without_types_or_for_a_row_that_states_no_graph_fact(
    types: dict[str, str] | None, row: dict[str, Any]
) -> None:
    ch = RecordingCH()
    await _project(ch, types, revised=True, row=row)
    assert ch.calls == []


@pytest.mark.asyncio
async def test_a_failed_type_write_leaves_the_point_write_standing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Refusing(RecordingCH):
        async def insert(self, *_a: Any, **_k: Any) -> None:
            raise RuntimeError("TOO_MANY_PARTS")

    noted: list[tuple[str, str]] = []
    monkeypatch.setattr(
        triple_projections.degradations,
        "partial",
        lambda op, reason, *_a: noted.append((op, reason)),
    )
    await _project(Refusing(), {"acme": "account"})
    assert noted == [("memory.set", "entity_types_unwritten")]


@pytest.mark.asyncio
async def test_an_entitys_type_is_the_one_the_most_rows_gave_it() -> None:
    ch = RecordingCH().on(
        "FROM loom.entity_type_rows",
        [
            {"entity": "billing api", "entity_type": "team", "rows": 2},
            {"entity": "billing api", "entity_type": "service", "rows": 2},
            {"entity": "maria", "entity_type": "person", "rows": 1},
            {"entity": "maria", "entity_type": "team", "rows": 3},
        ],
    )
    got = await entity_type_rows.entity_types(
        ch,
        org="o",
        namespace="n",
        entities=["maria", "billing api"],
        accepted={"team", "service", "person"},
    )
    assert got == {"billing api": "service", "maria": "team"}
    (read,) = ch.statements("FROM loom.entity_type_rows")
    # The vote counts the rows of the memory rows the request's label scope admits, of the
    # types the snapshot accepts.
    assert read.params == {
        "org": "o",
        "ns": "n",
        "acc": ["person", "service", "team"],
        "entities": ["billing api", "maria"],
        "ls_t0": "n",
    }


@pytest.mark.asyncio
async def test_no_type_is_read_without_an_accepted_type() -> None:
    ch = RecordingCH()
    assert (
        await entity_type_rows.entity_types(
            ch, org="o", namespace="n", entities=["maria"], accepted=()
        )
        == {}
    )
    assert ch.calls == []


@pytest.mark.asyncio
async def test_a_clusters_names_vote_together() -> None:
    """`billing api` and `billing service` are one entity: the type is the one the rows of
    both gave most, each name read once. A hidden name (an empty cluster) has no type.
    Fails when an entity's type counts its own stored name's rows only."""
    ch = RecordingCH().on(
        "FROM loom.entity_type_rows",
        [
            {"entity": "billing api", "entity_type": "team", "rows": 2},
            {"entity": "billing service", "entity_type": "service", "rows": 3},
            {"entity": "billing api", "entity_type": "service", "rows": 1},
        ],
    )
    clusters = {
        "billing api": ("billing api", "billing service"),
        "billing service": ("billing service", "billing api"),
        "todo": (),
    }
    got = await entity_type_rows.entity_types(
        ch,
        org="o",
        namespace="n",
        entities=list(clusters),
        accepted={"team", "service"},
        clusters=clusters,
    )
    assert got == {"billing api": "service", "billing service": "service"}
    (read,) = ch.statements("FROM loom.entity_type_rows")
    assert read.params["entities"] == ["billing api", "billing service"]


_TRIPLE = {
    "subject": "billing api",
    "relation": "owned_by",
    "object": "payments team",
    "co_occur": 2,
    "last_seen": datetime(2026, 1, 2, 3, 4, 5),
    "provenance_tier": "extracted",
}


@pytest.mark.asyncio
async def test_facts_list_returns_each_end_types(monkeypatch: pytest.MonkeyPatch) -> None:
    _accepts(monkeypatch, "service")
    ch = RecordingCH().on("FROM loom.entity_triples", [_TRIPLE])
    ch.on(
        "FROM loom.entity_type_rows",
        [{"entity": "billing api", "entity_type": "service", "rows": 3}],
    )
    monkeypatch.setattr(facts, "get_client", lambda: ch)
    out = await facts.handle_facts_list(FactsListInput(org="o", namespace="n"))
    assert [(r.subject_type, r.object_type) for r in out.rows] == [("service", "")]
    (read,) = ch.statements("FROM loom.entity_type_rows")
    assert read.params["entities"] == ["billing api", "payments team"]


@pytest.mark.asyncio
async def test_a_failed_type_read_leaves_the_facts_read_standing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _accepts(monkeypatch, "service")
    noted: list[tuple[str, str]] = []
    monkeypatch.setattr(
        facts.degradations, "partial", lambda op, reason, *_a: noted.append((op, reason))
    )

    class Refusing(RecordingCH):
        async def query_all(self, sql: str, *a: Any, **kw: Any) -> Any:
            if "FROM loom.entity_type_rows" in sql:
                raise RuntimeError("SCHEMA_PENDING")
            return await super().query_all(sql, *a, **kw)

    types = await facts.cluster_types(
        Refusing(), SCOPE, ["billing api"], EntityIdentity("o", "n"), op="facts.list"
    )
    assert (types, noted) == ({}, [("facts.list", "entity_types_unread")])


@pytest.mark.asyncio
async def test_a_memorys_types_read_no_identity_while_the_namespace_accepts_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The dashboard's Memory inspector asks on every open: in a namespace with no
    accepted type the vote reads nothing, so neither does the identity it would vote over."""
    _accepts(monkeypatch, verbs=("owns",))

    async def resolve_stored(*_a: Any, **_k: Any) -> EntityIdentity:
        raise AssertionError("the identity was read")

    monkeypatch.setattr(facts.identity_app, "resolve_stored", resolve_stored)
    assert await facts.memory_entity_types("o", "n", ["acme"], op="memory.get") == {}


@pytest.mark.asyncio
async def test_a_memorys_failed_type_read_answers_none_and_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _accepts(monkeypatch, "account")
    noted: list[tuple[str, str]] = []
    monkeypatch.setattr(
        facts.degradations, "partial", lambda op, reason, *_a: noted.append((op, reason))
    )

    async def resolve_stored(*_a: Any, **_k: Any) -> EntityIdentity:
        raise RuntimeError("TIMEOUT")

    monkeypatch.setattr(facts.identity_app, "resolve_stored", resolve_stored)
    assert await facts.memory_entity_types("o", "n", ["acme"], op="memory.get") is None
    assert noted == [("memory.get", "entity_types_unread")]


@pytest.mark.asyncio
async def test_a_failed_ontology_read_is_said_and_read_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A facts read cannot tell an unread ontology from one with no type, so it says so;
    and the failure is not cached, so the next read asks again."""
    from server.identity.app import namespace_ontology
    from server.identity.store import ontology as ontology_store

    noted: list[tuple[str, str]] = []
    monkeypatch.setattr(
        facts.degradations, "partial", lambda op, reason, *_a: noted.append((op, reason))
    )
    reads: list[str] = []

    class Down:
        async def query_all(self, sql: str, *a: Any, **kw: Any) -> Any:
            reads.append(sql)
            raise RuntimeError("TIMEOUT")

    monkeypatch.setattr(ontology_store, "_default_client", lambda: Down())
    namespace_ontology._ontology_cache.pop(("o", "n"), None)
    types = await facts.cluster_types(
        RecordingCH(), SCOPE, ["billing api"], EntityIdentity("o", "n"), op="facts.related"
    )
    assert (types, noted) == ({}, [("facts.related", "entity_types_unread")])
    with pytest.raises(RuntimeError):
        await namespace_ontology.load_snapshot("o", "n")
    assert len(reads) == 2


@pytest.mark.asyncio
async def test_no_type_is_read_while_the_namespace_accepts_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _accepts(monkeypatch, verbs=("own_by",))  # verbs only
    ch = RecordingCH().on("FROM loom.entity_triples", [_TRIPLE])
    monkeypatch.setattr(facts, "get_client", lambda: ch)
    out = await facts.handle_facts_list(FactsListInput(org="o", namespace="n"))
    assert [(r.subject_type, r.object_type) for r in out.rows] == [("", "")]
    assert ch.statements("entity_type_rows") == []


@pytest.mark.asyncio
async def test_facts_related_returns_the_seeds_type(monkeypatch: pytest.MonkeyPatch) -> None:
    _accepts(monkeypatch, "service")
    ch = RecordingCH().on(
        "FROM loom.entity_triples", [{"neighbor": "payments team", "role": "object", "co_occur": 2}]
    )
    ch.on(
        "FROM loom.entity_type_rows",
        [{"entity": "billing api", "entity_type": "service", "rows": 1}],
    )
    monkeypatch.setattr(facts, "get_client", lambda: ch)
    out = await facts.handle_facts_related(
        FactsRelatedInput(org="o", namespace="n", entity="Billing API")
    )
    assert (out.entity, out.entity_type) == ("billing api", "service")


@pytest.mark.asyncio
async def test_facts_related_takes_no_type_from_another_spelling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ "Mars" also reads the edges of a stored "mar", but "mar" can be another entity:
    its type is not the type of "mars"."""

    async def types_of(
        ch: Any, input: Any, entities: Any, identity: Any, *, op: str
    ) -> dict[str, str]:
        return {"mar": "defect"}

    monkeypatch.setattr(facts, "cluster_types", types_of)
    monkeypatch.setattr(facts, "get_client", lambda: RecordingCH(strict=False))
    out = await facts.handle_facts_related(FactsRelatedInput(org="o", namespace="n", entity="Mars"))
    assert (out.entity, out.entity_type) == ("mars", "")
