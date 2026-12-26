"""A derived rule over namespace.register_ontology and namespace.list_ontology: stored
once every live replica runs its migration, kept by a status-only register, never turned
into a stored relation or back while live, refused with relation fields or a facet no
source declares, audited by its path, and listed with the path limit."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from server.auth import context as auth_ctx
from server.auth import machines
from server.core import instances
from server.core.errors import OverloadedError, ValidationError
from server.identity.api.models_namespace_catalog import (
    NamespaceListOntologyInput,
    NamespaceRegisterOntologyInput,
)
from server.identity.app import namespace_ontology as onto
from server.identity.app import ontology_lease
from server.identity.domain.relations import Refusal, normalise
from server.knowledge.app import facet_reads
from server.knowledge.domain.derived_rules import DERIVED_RULES_MIGRATION
from server.settings import settings
from tests.unit.claims_fake import memory_claims
from tests.unit.test_namespace_ontology import T0, Ontology, RefRows

PATH: dict[str, Any] = {
    "path": [
        {"relation": "fixed_by", "direction": "in"},
        {"relation": "member_of", "direction": "out", "optional": True},
    ],
    "project": "team",
}
STORED = (
    '{"path":[{"direction":"out","optional":false,"relation":"fixes"},'
    '{"direction":"out","optional":true,"relation":"member_of"}],"project":"team"}'
)


@pytest.fixture
def table(monkeypatch: pytest.MonkeyPatch) -> Ontology:
    onto._ontology_cache.clear()
    # The scope's claim, held in process memory: the fake has no lease table.
    memory_claims(monkeypatch)
    return Ontology(monkeypatch)


@pytest.fixture
def fleet(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The migrations the gates were asked about; every live replica runs this build."""
    asked: list[int] = []

    async def fleet_at(_ch: Any, migration: int) -> bool:
        asked.append(migration)
        return True

    async def fleet_at_cached(migration: int) -> bool:
        return await fleet_at(None, migration)

    monkeypatch.setattr(machines, "fleet_at", fleet_at)
    monkeypatch.setattr(instances, "fleet_at_cached", fleet_at_cached)
    return asked


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> list[datetime]:
    now = [T0]
    monkeypatch.setattr(onto, "naive_utc_now_seconds", lambda: now[0])
    return now


@pytest.fixture(autouse=True)
def ref_rows(monkeypatch: pytest.MonkeyPatch) -> RefRows:
    return RefRows(monkeypatch)


@pytest.fixture(autouse=True)
def admin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        auth_ctx, "current_auth", lambda: SimpleNamespace(subject="admin@example.com")
    )


@pytest.fixture(autouse=True)
def declared(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The facet fields the namespace's sources declare, as the project check reads them."""
    fields: dict[str, Any] = {"team": object(), "owner": object()}

    async def read(org: str, namespaces: list[str]) -> dict[str, Any]:
        assert (org, namespaces) == ("acme", ["eng"])
        return fields

    monkeypatch.setattr(facet_reads, "declared", read)
    return fields


def _register(**fields: Any) -> Any:
    body = {"org": "acme", "namespace": "eng", "kind": "relation_verb", **fields}
    return onto.handle_namespace_register_ontology(NamespaceRegisterOntologyInput(**body))


async def _list(**fields: Any) -> Any:
    body = {"org": "acme", "namespace": "eng", "kind": "relation_verb", **fields}
    return await onto.handle_namespace_list_ontology(NamespaceListOntologyInput(**body))


def _reason(refused: pytest.ExceptionInfo[ValidationError]) -> tuple[str, str]:
    return refused.value.extra["reason"], refused.value.extra.get("field", "")


async def test_a_rule_is_stored_by_relation_name_and_served_as_its_path(
    table: Ontology, fleet: list[int]
) -> None:
    out = await _register(name="affects", description="Issues a change reaches.", derived=PATH)
    assert fleet == [DERIVED_RULES_MIGRATION]
    [row] = table.ch.inserted("namespace_ontology")
    assert row["derived_json"] == STORED
    assert (row["inverse"], row["direction"], row["aliases"]) == ("", "", [])
    assert out.entry.derived.model_dump() == {
        "path": [
            {"relation": "fixes", "direction": "out", "optional": False},
            {"relation": "member_of", "direction": "out", "optional": True},
        ],
        "project": "team",
    }
    ix = await onto.load_relations("acme", "eng")
    assert ix.relations["affects"].derived == STORED
    assert normalise(ix, "affects", "item", "item", "a", "b") == Refusal(
        "derived_relation", "relation", "affects"
    )


async def test_a_status_only_register_keeps_the_rule(
    table: Ontology, fleet: list[int], clock: list[datetime]
) -> None:
    await _register(name="affects", derived=PATH)
    clock[0] = T0 + timedelta(minutes=1)
    out = await _register(name="affects", status="tombstoned")
    assert table.final()[0]["derived_json"] == STORED
    assert out.entry.status == "tombstoned" and out.entry.derived is not None
    assert fleet == [DERIVED_RULES_MIGRATION]


async def test_an_edit_of_an_accepted_rule_stores_its_new_path(
    table: Ontology, fleet: list[int], clock: list[datetime]
) -> None:
    await _register(name="affects", derived=PATH)
    clock[0] = T0 + timedelta(minutes=1)
    out = await _register(name="affects", derived={"path": [{"relation": "fixes"}]})
    assert out.written and table.final()[0]["derived_json"] == (
        '{"path":[{"direction":"out","optional":false,"relation":"fixes"}],"project":""}'
    )
    assert out.previous.derived.project == "team" and out.entry.derived.project == ""


async def test_a_tombstone_sent_with_the_listed_digest_keeps_the_rule(
    table: Ontology, fleet: list[int], clock: list[datetime]
) -> None:
    """Fails when the register digests its stored row without the rule, which the list's
    digest covers: every save sent with it would be refused as moved."""
    await _register(name="affects", derived=PATH)
    [listed] = (await _list(origin="namespace")).entries
    clock[0] = T0 + timedelta(minutes=1)
    out = await _register(name="affects", status="tombstoned", if_match_sha256=listed.sha256)
    assert out.written and out.previous.sha256 == listed.sha256
    assert table.final()[0]["status"] == "tombstoned"
    assert table.final()[0]["derived_json"] == STORED


async def test_a_rule_is_no_memory_verb(table: Ontology, fleet: list[int]) -> None:
    # Its name computes links at read: the extraction prompt never offers it, and a memory
    # fact under it is not one of the namespace's verbs.
    await _register(name="closes", inverse="closed_by")
    await _register(name="affects", derived=PATH)
    # Nor does a pending rule make a fact's verb pending.
    await _register(name="reaches", derived=PATH, status="pending")
    snap = await onto.load_snapshot("acme", "eng")
    assert snap.offerable.verbs == ("closes",)
    assert list(snap.relation_map.defs) == ["closes"]
    assert snap.relations.relations["affects"].derived == STORED
    assert snap.states_by_key == {}


async def test_before_the_fleet_runs_the_migration_a_rule_waits_and_nothing_is_written(
    table: Ontology, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def behind(_ch: Any, migration: int) -> bool:
        return migration != DERIVED_RULES_MIGRATION

    monkeypatch.setattr(machines, "fleet_at", behind)
    with pytest.raises(OverloadedError) as waiting:
        await _register(name="affects", derived=PATH)
    assert (waiting.value.status_code, waiting.value.extra["reason"]) == (
        503,
        "rollout_incomplete",
    )
    assert table.ch.inserted("namespace_ontology") == []


async def test_a_live_relation_and_a_live_rule_never_change_kind(
    table: Ontology, fleet: list[int], clock: list[datetime]
) -> None:
    await _register(name="closes", inverse="closed_by")
    with pytest.raises(ValidationError) as refused:
        await _register(name="closes", derived=PATH)
    assert _reason(refused) == ("relation_kind_change", "derived")
    assert refused.value.message == (
        "Not registered: closes is a stored relation and cannot become a derived rule; "
        "tombstone it first."
    )
    # A seed relation is a stored relation too, which a hide never frees.
    with pytest.raises(ValidationError) as refused:
        await _register(name="blocks", derived=PATH)
    assert _reason(refused) == ("relation_kind_change", "derived")
    assert refused.value.message == (
        "Not registered: blocks is a seed relation and cannot become a derived rule; "
        "choose another name."
    )
    await _register(name="affects", derived=PATH)
    with pytest.raises(ValidationError) as refused:
        await _register(name="affects", inverse="affected_by")
    assert _reason(refused) == ("relation_kind_change", "inverse")
    assert refused.value.message == (
        "Not registered: affects is a derived rule and cannot become a stored relation; "
        "tombstone it first."
    )
    # Retired first, each one may take the other kind.
    clock[0] = T0 + timedelta(minutes=1)
    await _register(name="closes", status="tombstoned")
    await _register(name="affects", status="tombstoned")
    clock[0] = T0 + timedelta(minutes=2)
    await _register(name="closes", derived=PATH)
    await _register(name="affects", inverse="affected_by")
    rows = {r["name"]: r for r in table.final()}
    assert (rows["closes"]["derived_json"], rows["closes"]["inverse"]) == (STORED, "")
    assert (rows["affects"]["derived_json"], rows["affects"]["inverse"]) == ("", "affected_by")


async def test_a_rule_with_relation_fields_or_on_another_kind_is_refused_before_any_read(
    table: Ontology, fleet: list[int]
) -> None:
    with pytest.raises(ValidationError) as refused:
        await _register(name="affects", derived=PATH, aliases=["touches"])
    assert refused.value.extra["reason"] == "derived_relation_fields"
    with pytest.raises(ValidationError) as refused:
        await _register(name="affects", kind="entity_type", derived=PATH)
    assert refused.value.extra["reason"] == "relation_fields_on_kind"
    assert table.ch.calls == [] and fleet == []


async def test_a_bad_path_is_refused_with_its_field(table: Ontology, fleet: list[int]) -> None:
    cases = [
        ({"path": [{"relation": "fixes", "optional": True}]}, "first_step_optional"),
        (
            {
                "path": [
                    {"relation": "fixes"},
                    {"relation": "fixes", "optional": True},
                    {"relation": "fixes"},
                ]
            },
            "optional_before_required",
        ),
        ({"path": [{"relation": "frobs"}]}, "unknown_relation"),
        ({"path": [{"relation": "fixes"}] * 4}, "derived_path_too_long"),
    ]
    for path, reason in cases:
        with pytest.raises(ValidationError) as refused:
            await _register(name="affects", derived=path)
        assert refused.value.extra["reason"] == reason
    await _register(name="affects", derived=PATH)
    with pytest.raises(ValidationError) as refused:
        await _register(name="reaches", derived={"path": [{"relation": "Affects"}]})
    assert _reason(refused) == ("derived_of_derived", "derived.path[0].relation")
    assert len(table.final()) == 1


async def test_a_relation_may_not_take_a_rules_name_as_its_spelling(
    table: Ontology, fleet: list[int]
) -> None:
    await _register(name="affects", derived=PATH)
    with pytest.raises(ValidationError) as refused:
        await _register(name="closes", aliases=["affects"])
    assert _reason(refused) == ("relation_alias_conflict", "aliases[0]")
    with pytest.raises(ValidationError) as refused:
        await _register(name="related_to", derived=PATH)
    assert _reason(refused) == ("relation_alias_conflict", "name")


async def test_a_facet_no_source_declares_is_refused_naming_the_declared_ones(
    table: Ontology, fleet: list[int], declared: dict[str, Any]
) -> None:
    with pytest.raises(ValidationError) as refused:
        await _register(name="affects", derived=PATH | {"project": "teams"})
    assert _reason(refused) == ("unknown_facet", "derived.project")
    assert refused.value.message == (
        "Not registered: derived.project names no facet field a source of this namespace "
        "declares: teams. Declared: owner, team."
    )
    # The detail a search's refusal of the same reason carries.
    detail = refused.value.extra
    assert (detail["declared"], detail["declared_more"]) == (["owner", "team"], 0)
    declared.clear()
    with pytest.raises(ValidationError) as refused:
        await _register(name="affects", derived=PATH)
    assert refused.value.message.endswith("declares: team. Declared: none.")
    assert (refused.value.extra["declared"], refused.value.extra["declared_more"]) == ([], 0)
    # A rule that projects nothing reads no facet.
    await _register(name="affects", derived=PATH | {"project": ""})
    assert json.loads(table.final()[0]["derived_json"])["project"] == ""


async def test_the_audit_subject_carries_the_path_without_free_text(
    table: Ontology, fleet: list[int]
) -> None:
    input = NamespaceRegisterOntologyInput(
        org="acme",
        namespace="eng",
        kind="relation_verb",
        name="affects",
        description="Private note.",
        derived=PATH,
    )
    out = await onto.handle_namespace_register_ontology(input)
    subject = onto.register_audit_subject(input, out.model_dump())
    assert subject["before"] is None
    assert json.loads(subject["after"]["derived"]) == json.loads(STORED)
    assert "Private note." not in repr(subject)


async def test_the_list_names_the_path_limit_and_keeps_a_rule_longer_than_it(
    table: Ontology, fleet: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    await _register(name="affects", derived=PATH)
    monkeypatch.setattr(settings, "knowledge_derived_rule_max_path", 1)
    listed = await _list(origin="namespace")
    assert listed.derived_max_path == 1
    [entry] = listed.entries
    assert entry.name == "affects" and len(entry.derived.path) == 2


async def test_a_rule_this_build_cannot_read_lists_as_a_rule_with_no_path(
    table: Ontology, fleet: list[int]
) -> None:
    """Fails when the rule lists as a plain relation, which a client then offers as a
    step that the register refuses as `derived_of_derived`."""
    await _register(name="affects", derived=PATH)
    table.ch.inserted("namespace_ontology")[0]["derived_json"] = '{"path":[],"next":1}'
    [entry] = (await _list(origin="namespace")).entries
    assert entry.name == "affects" and entry.derived is not None
    assert (entry.derived.path, entry.derived.project) == ([], "")


async def test_the_facets_a_rule_projects_are_read_before_the_vocabulary_claim(
    table: Ontology, fleet: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when the facet read runs under the scope's claim, which holds every other
    register of the namespace behind it."""
    claims = memory_claims(monkeypatch)
    held: list[bool] = []

    async def read(org: str, namespaces: list[str]) -> dict[str, Any]:
        held.append(ontology_lease.lease_name(org, namespaces[0]) in claims.held)
        return {"team": object()}

    monkeypatch.setattr(facet_reads, "declared", read)
    await _register(name="affects", derived=PATH)
    # A rule that projects nothing reads no facet.
    await _register(name="reaches", derived=PATH | {"project": ""})
    assert held == [False] and len(table.final()) == 2
