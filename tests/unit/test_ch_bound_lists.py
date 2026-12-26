"""The relation, entity and entity type lists the facts and type reads bind, at the caps
that grow them: each list goes into form fields of at most `ch_params.FIELD_BYTES`, as
ClickHouse refuses a longer field, and one a cap can grow past a field is bound in as many
parameters as it needs."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from clickhouse_connect.driver.binding import format_bind_value

from server.core.ch_params import FIELD_BYTES
from server.identity.domain import relation_map, relations
from server.identity.domain.relations import ALIASES_MAX, RelationDef
from server.memory.api.models_facts import FactsListInput, FactsRelatedInput, FactsTraverseInput
from server.memory.domain.graph_quality import MAX_ENTITY_CHARS
from server.settings.catalog import RELATIONS_CEILING
from tests.unit.ch_fake import identity_answers_nothing

# `relations.NAME_RE`: the longest name, inverse or alias
NAME_CHARS = 64
# The inverse forms a map can hold: one per verb with an inverse, the namespace's verbs at
# twice their ceiling and the seed's.
INVERSES_MAX = 2 * RELATIONS_CEILING + sum(
    1 for d in relations.seed() if d.inverse and d.inverse != d.name
)
# The relations one typed walk or path names (`FactsTraverseInput.relations`).
WALKED_MAX = 20
# The rows of one `facts.list` page (`FactsListInput.limit`).
LISTED_MAX = 500


def _spelling(prefix: str, i: int) -> str:
    """A spelling of `NAME_CHARS` characters that the triple writer stores as it is."""
    return f"{prefix}{i:05d}".ljust(NAME_CHARS, "x")


def _verb(i: int, *, transitive: bool = False, symmetric: bool = False) -> RelationDef:
    """Verb `i` with its inverse and every alias it may have, each at the name cap."""
    name = _spelling("r", i)
    return RelationDef(
        name,
        inverse=name if symmetric else _spelling("i", i),
        aliases=tuple(_spelling(f"a{n:02d}", i) for n in range(ALIASES_MAX)),
        transitive=transitive,
    )


def _field_bytes(value: object) -> int:
    return len(format_bind_value(value).encode())


class RecordingCH:
    """Records every statement. A windowed read (one with a `short` column) is short, so a
    read under the support test sends its second statement too; every other read answers
    none."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def query_all(self, sql: str, params: dict[str, Any] | None = None) -> list[Any]:
        self.calls.append((sql, dict(params or {})))
        return [{"short": 1}] if "short" in sql else []


@pytest.mark.asyncio
@pytest.mark.parametrize("supported", [False, True])
async def test_the_inverse_forms_a_related_read_binds_fit_their_fields_at_the_cap(
    monkeypatch: pytest.MonkeyPatch, supported: bool
) -> None:
    # Fails when `facts.related` binds the inverse forms as one parameter: at the cap they
    # render past one field, and ClickHouse refuses the statement.
    from server.identity.app import namespace_ontology
    from server.memory.app import facts as facts_handlers
    from server.memory.app import graph_write_marks

    rmap = relation_map.build(
        RelationDef(_spelling("r", i), inverse=_spelling("i", i)) for i in range(INVERSES_MAX)
    )
    inverses = sorted(rmap.inverse_stored())
    assert len(inverses) == INVERSES_MAX
    assert _field_bytes(inverses) > FIELD_BYTES  # the case this test is for

    async def snapshot(org: str, namespace: str) -> Any:
        return SimpleNamespace(relation_map=rmap)

    async def never_written(org: str, ns: str, *, wait_s: float) -> graph_write_marks.LastWrite:
        return graph_write_marks.LastWrite(written=None, started=datetime.now(UTC))

    async def needs_support(org: str, ns: str) -> bool:
        return supported

    monkeypatch.setattr(namespace_ontology, "load_snapshot", snapshot)
    monkeypatch.setattr(graph_write_marks, "last_write", never_written)
    monkeypatch.setattr(facts_handlers, "_needs_support", needs_support)
    identity_answers_nothing(monkeypatch)
    ch = RecordingCH()
    monkeypatch.setattr(facts_handlers, "get_client", lambda: ch)
    await facts_handlers.handle_facts_related(
        FactsRelatedInput(org="o", namespace="n", entity="acme")
    )
    reads = [(s, p) for s, p in ch.calls if "loom.entity_triples" in s]
    assert len(reads) == (2 if supported else 1)
    for sql, params in reads:
        bound = set(re.findall(r"\{(inv\w*):Array\(String\)\}", sql))
        assert bound == {name for name in params if name.startswith("inv")}
        assert sorted(f for name in bound for f in params[name]) == inverses
        assert all(_field_bytes(params[name]) <= FIELD_BYTES for name in bound)


def test_the_forms_a_walk_binds_whole_fit_one_field_at_the_cap() -> None:
    # Fails when the stored forms of the relations a typed walk or path names (`rels`), or
    # one verb's forms an oriented list binds (`fwd`, `bwd`), outgrow the one parameter
    # each is bound as.
    from server.memory.app.facts import walked_relations

    verbs = [_verb(i) for i in range(WALKED_MAX)]
    rmap = relation_map.build(verbs)
    _, rels = walked_relations(rmap, [_spelling("i", i) for i in range(WALKED_MAX)])
    assert len(rels) == WALKED_MAX * (ALIASES_MAX + 2)
    assert _field_bytes(rels) <= FIELD_BYTES
    forms = rmap.forms(_spelling("i", 0))
    assert forms is not None and len(forms.bwd) == ALIASES_MAX + 1
    assert max(_field_bytes(sorted(forms.fwd)), _field_bytes(sorted(forms.bwd))) <= FIELD_BYTES


@pytest.mark.asyncio
async def test_the_forms_a_closure_binds_whole_fit_one_field_at_the_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fails when a closure's `rels` or `irels` outgrow their one parameter: a verb that is
    # its own inverse reads every form of its name and aliases in both halves.
    from server.identity.app import namespace_ontology
    from server.memory.app.facts_closure import require_transitive

    verb = _verb(0, transitive=True, symmetric=True)
    snapshot = namespace_ontology.OntologySnapshot(
        relations=relations.index([verb]), relation_map=relation_map.build([verb])
    )

    async def load(org: str, ns: str) -> namespace_ontology.OntologySnapshot:
        return snapshot

    monkeypatch.setattr(namespace_ontology, "load_snapshot", load)
    follow = await require_transitive(
        FactsTraverseInput(
            org="o", namespace="n", seed_entity="a", relations=[verb.name], closure="out"
        )
    )
    assert len(follow.forms) == len(follow.inverse) == ALIASES_MAX + 1
    assert max(_field_bytes(list(follow.forms)), _field_bytes(list(follow.inverse))) <= FIELD_BYTES


@pytest.mark.asyncio
@pytest.mark.parametrize("oriented", [False, True])
async def test_the_ends_a_source_key_read_binds_fit_their_fields_at_the_cap(
    oriented: bool,
) -> None:
    # Fails when the read of a page's source keys binds its subjects or objects as one
    # parameter: a full page of distinct names at the entity cap renders past one field, and
    # ClickHouse refuses the statement. An oriented page binds every end of its pairs, twice.
    from server.memory.app import facts as facts_handlers

    verb = _spelling("r", 0)
    subjects = [f"s{i:05d}".ljust(MAX_ENTITY_CHARS, "x") for i in range(LISTED_MAX)]
    objects = [f"o{i:05d}".ljust(MAX_ENTITY_CHARS, "x") for i in range(LISTED_MAX)]
    page: list[dict[str, Any]] = [
        {"subject": s, "relation": verb, "object": o, "stored_relations": [verb]}
        for s, o in zip(subjects, objects, strict=True)
    ]
    if oriented:
        subjects = objects = sorted(subjects + objects)
    assert _field_bytes(subjects) > FIELD_BYTES  # the case this test is for
    ch = RecordingCH()
    ask = FactsListInput(org="o", namespace="n", relation=verb, include_sources=True)
    if oriented:
        forms = relation_map.build([_verb(0)]).forms(verb)
        assert forms is not None
        await facts_handlers._oriented_source_keys(ch, ask, page, forms)
    else:
        await facts_handlers._source_keys_for(ch, ask, page)
    ((sql, params),) = ch.calls
    for column, ends in (("subject", subjects), ("object", objects)):
        bound = re.findall(rf"\b{column} IN \{{({column}s\w*):Array\(String\)\}}", sql)
        assert len(bound) > 1
        assert set(bound) == {name for name in params if name.startswith(f"{column}s")}
        assert [end for name in bound for end in params[name]] == ends
        assert all(_field_bytes(params[name]) <= FIELD_BYTES for name in bound)
    assert params["relations"] == [verb]


# The longest entity type name `namespace.register_ontology` takes.
TYPE_NAME_CHARS = 200
# Accepted types, and names one typed memory row names: enough of either, each at its
# longest, to render past one form field.
MANY = 500


class _TypeReads:
    """Records each type-row statement; every read answers none."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def query_all(
        self, sql: str, params: dict[str, Any] | None = None, **_: Any
    ) -> list[Any]:
        self.calls.append((sql, dict(params or {})))
        return []


def _bound_in(sql: str, params: dict[str, Any], column: str, prefix: str) -> list[str]:
    """The parameters `sql` binds a `{column} IN` list to, each once and in order, which
    must all start with `prefix` and each fit one field."""
    found = re.findall(rf"\b{column} IN \{{({prefix}\w*):Array\(String\)\}}", sql)
    bound = list(dict.fromkeys(found))
    assert set(bound) == {name for name in params if name.startswith(prefix)}
    assert all(_field_bytes(params[name]) <= FIELD_BYTES for name in bound)
    return bound


@pytest.mark.asyncio
async def test_the_accepted_types_a_type_vote_binds_fit_their_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fails when the vote binds the namespace's accepted types as one parameter: many types
    # at the name cap render past one field, and ClickHouse refuses the statement.
    from server.core import label_scope
    from server.memory.store import entity_type_rows

    async def whole(params: dict[str, Any], **_: Any) -> str:
        return "1"

    monkeypatch.setattr(label_scope, "where", whole)
    accepted = [f"t{i:05d}".ljust(TYPE_NAME_CHARS, "x") for i in range(MANY)]
    assert _field_bytes(accepted) > FIELD_BYTES  # the case this test is for
    ch = _TypeReads()
    await entity_type_rows.entity_types(
        ch, org="o", namespace="n", entities=["acme"], accepted=accepted
    )
    ((sql, params),) = ch.calls
    bound = _bound_in(sql, params, "entity_type", "acc")
    assert len(bound) > 1
    assert [t for name in bound for t in params[name]] == accepted


@pytest.mark.asyncio
async def test_the_names_a_kept_typing_read_binds_fit_their_fields() -> None:
    # Fails when the read of the typing a revision keeps binds the row's names as one
    # parameter: a row naming many entities at the entity cap renders past one field.
    from server.memory.store import entity_type_rows

    names = [f"e{i:05d}".ljust(MAX_ENTITY_CHARS, "x") for i in range(MANY)]
    assert _field_bytes(names) > FIELD_BYTES  # the case this test is for
    ch = _TypeReads()
    await entity_type_rows.typing_of(
        ch,
        org="o",
        namespace="n",
        memory_id="00000000-0000-0000-0000-000000000001",
        content_sha256="0" * 64,
        names=names,
        accepted=("service",),
    )
    ((sql, params),) = ch.calls
    bound = _bound_in(sql, params, "entity", "names")
    assert len(bound) > 1
    assert [n for name in bound for n in params[name]] == names


@pytest.mark.asyncio
async def test_the_names_a_batchs_typed_names_read_binds_are_read_a_field_at_a_time() -> None:
    # Fails when the read of the names typed in a batch's rows binds them all in one
    # statement: past one field each further name adds a 128-row granule to one read,
    # which a batch's names can carry past the row cap.
    from server.memory.store import entity_type_rows

    names = [f"e{i:05d}".ljust(MAX_ENTITY_CHARS, "x") for i in range(MANY)]
    assert _field_bytes(names) > FIELD_BYTES  # the case this test is for
    ch = _TypeReads()
    values = {("00000000-0000-0000-0000-000000000001", "0" * 64)}
    await entity_type_rows.typed_names(ch, org="o", namespace="n", values=values, names=names)
    assert len(ch.calls) > 1
    for sql, params in ch.calls:
        assert "entity IN {names:Array(String)}" in sql
        assert _field_bytes(params["names"]) <= FIELD_BYTES
    assert [n for _sql, params in ch.calls for n in params["names"]] == sorted(names)
