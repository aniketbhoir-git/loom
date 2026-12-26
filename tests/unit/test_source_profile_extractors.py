"""A source profile's reference extractors: their rows, their class digest, the checks a
profile's extractors pass, their compiled form, the highest known numbers a range reads,
the preview of their matches, the links a derive writes with them and their counts in
the sync state and the source list. A defect these fail on: a default stored with its
rule text, an extractor refused with no field or extractor named, an extractor version
given to another rule, whose links and audit labels it would take on, a rule recompiled on
every derive, compiled rules that dry runs keep past the compile cache's bound, a stored
rule this build cannot load failing the derive, a known number read once per item, a
preview that writes or hides its matches, reads the highest number of items its caller
cannot read or scans past its budget, extractors that hold the event loop, an extractor
link that a later derive with the extractor removed keeps, and counts that carry over from
a version that no longer runs."""

from __future__ import annotations

import asyncio
import gc
import json
import threading
import time
from collections import Counter
from dataclasses import replace
from typing import Any

import pytest
from pydantic import ValidationError as PydanticValidationError

from server.core.errors import ValidationError
from server.core.ttl_cache import TtlCache
from server.identity.domain import relations
from server.identity.domain.relations import RelationDef
from server.knowledge.api.models_sources import (
    KnowledgeSourceEntry,
    KnowledgeSourceUpdateInput,
    ProfileAnswer,
    ProfilePreview,
)
from server.knowledge.app import (
    item_links_write,
    key_outputs,
    source_profile,
    source_sync,
    sources,
)
from server.knowledge.domain import extraction, hidden_text, reference_rules
from server.knowledge.domain import source_profile as profiles
from server.knowledge.domain.item_links import Contributor, DeriveInput, ExtractorCount, LinkTally
from server.knowledge.domain.source_profile import ProfileUnreadable, SourceProfile, StoredProfile
from server.knowledge.domain.sources import KnowledgeSource
from server.knowledge.store.documents import DocumentRow
from server.memory.app import read_receipts
from server.memory.app.log_once import LogOnce
from server.observability import degradations
from server.settings import settings
from tests.fixtures.links.relation_seed_world import world as relation_world
from tests.unit.source_profile_world import SOURCE, ProfileWorld
from tests.unit.source_profile_world import profile_world as profile_world  # the fixture
from tests.unit.test_item_links_write import NS, Store, doc, stored
from tests.unit.test_item_links_write import heads as heads  # the fixture
from tests.unit.test_item_links_write import links as links  # the fixture
from tests.unit.test_source_profile import _sampling, _ticket

TICKET: dict[str, Any] = {
    "id": "ticket_refs",
    "pattern": r"\b(?P<project>[A-Z]{2,5})-(?P<number>[0-9]{1,6})\b",
    "address": {"template": "https://tracker.example.com/{project}/{number}", "context": "none"},
    "output": [{"type": "link", "relation": "references"}],
}
BARE: dict[str, Any] = {
    "id": "bare_refs",
    "pattern": r"(?:(?P<project>[A-Z]{2,5})/)?#(?P<number>[0-9]{1,6})\b",
    "address": {
        "template": "https://tracker.example.com/{project}/{number}",
        "context": "container",
    },
    "validators": [{"type": "range", "capture": "number", "margin": 10}],
    "output": [{"type": "link", "relation": "references"}],
}
CONTAINER = {
    "pattern": r"^https://tracker\.example\.com/(?P<project>[A-Z]+)/(?P<number>[0-9]+)$",
    "prefix": "https://tracker.example.com/{project}/",
}
FIXED_BY = {"id": "fixed_by", "field": "fixed_by", "relation": "fixed_by"}
KEY_OUTPUT = {"type": "key", "kind": "ticket", "capture": "number"}
MENTION_OUTPUT = {"type": "mention", "entity_kind": "ticket", "capture": "number"}
DOCS = KnowledgeSource("acme", NS, "docs", "gdrive", "id-docs")
# The source a compiled profile is logged under.
WHERE = {"org": "acme", "namespace": "eng", "name": "tickets"}


def _profile(**keys: Any) -> SourceProfile:
    return SourceProfile.model_validate(keys)


def _rows(p: SourceProfile, version: int = 1) -> list[dict[str, Any]]:
    return [
        {"kind": kind, "rule_id": rule_id, "value": json.dumps(value), "version": version}
        for kind, rule_id, value in profiles.encode(p, version, extra={})
    ]


# ---- the rows and the class digest ----


def test_extractors_are_stored_one_row_each_in_profile_order() -> None:
    p = _profile(extractors=[TICKET, {"default": "url_references"}], container=CONTAINER)
    rows = _rows(p, 2)
    values = {r["rule_id"]: json.loads(r["value"]) for r in rows}
    assert values["p_reference_ticket_refs"] == {
        "rule": reference_rules.canonical_json(p.extractors[0]),  # type: ignore[arg-type]
        "position": 0,
    }
    # A default is stored by its id alone: a new shipped version runs without a write.
    assert values["p_reference_url_references"] == {
        "rule": '{"default":"url_references"}',
        "position": 1,
    }
    assert values["p_profile"]["container"] == CONTAINER
    back = profiles.decode(rows[::-1])
    assert back.profile == p and back.version == 2


def test_the_profile_row_holds_the_key_kinds_its_extractors_declare() -> None:
    """A search's source filter reads them from the row. Fails when a key kind is left
    out, repeated or out of order, a link or mention output is listed, or a decode keeps
    them as a later build's key, which an apply would write back stale."""
    keys = {**TICKET, "id": "ticket_keys", "output": [MENTION_OUTPUT, KEY_OUTPUT]}
    codes = {**keys, "id": "codes", "output": [{**KEY_OUTPUT, "kind": "error_code"}]}
    again = {**keys, "id": "ticket_keys_again"}
    p = _profile(extractors=[TICKET, keys, codes, again])
    rows = _rows(p)
    profile_row = json.loads(next(r["value"] for r in rows if r["rule_id"] == "p_profile"))
    assert profile_row["key_kinds"] == ["error_code", "ticket"] == profiles.key_kinds(p)
    assert profiles.decode(rows).extra == {}
    assert profiles.key_kinds(_profile(extractors=[TICKET])) == []


def test_a_reference_row_that_does_not_decode_names_its_kind() -> None:
    rows = _rows(_profile(extractors=[TICKET]))
    for value in ("{}", '{"rule": "not json"}', '{"rule": "{\\"id\\": \\"x\\"}"}'):
        bad = [*rows[:1], {**rows[1], "value": value}]
        with pytest.raises(ProfileUnreadable) as e:
            profiles.decode(bad)
        assert e.value.row in ("p_reference_ticket_refs", "reference")


def test_the_extractors_class_follows_the_rules_the_container_and_trust() -> None:
    def digest(**keys: Any) -> str:
        return profiles.class_digests(_profile(**keys), [profiles.EXTRACTORS_CLASS])[
            profiles.EXTRACTORS_CLASS
        ]

    assert digest() == "" and digest(container=CONTAINER) == ""
    assert digest(extractors=[{"default": "no_such_rule"}]) == ""
    base = digest(extractors=[TICKET])
    assert len(base) == 16
    assert digest(extractors=[TICKET], links=[FIXED_BY]) == base
    assert digest(extractors=[{**TICKET, "version": 2}]) != base
    assert digest(extractors=[TICKET], container=CONTAINER) != base
    assert digest(extractors=[TICKET], trust=[{"id": "own", "rule": "ticket_refs"}]) != base


def test_the_extractors_class_leaves_out_an_extractor_of_keys_alone() -> None:
    """The derive does not run it, so a change to it derives no stored copy again; one
    with a mention beside its key output runs there and counts."""

    def digest(*extractors: dict[str, Any]) -> str:
        p = _profile(extractors=list(extractors))
        return profiles.class_digests(p, [profiles.EXTRACTORS_CLASS])[profiles.EXTRACTORS_CLASS]

    keys = {**TICKET, "id": "ticket_keys", "output": [KEY_OUTPUT]}
    assert digest(keys) == "" and digest(TICKET, keys) == digest(TICKET)
    assert digest(TICKET, {**keys, "case_sensitive": False}) == digest(TICKET)
    both = {**keys, "output": [MENTION_OUTPUT, KEY_OUTPUT]}
    assert digest(TICKET, both) != digest(TICKET)


# ---- the checks a profile's extractors pass ----


async def _refusal(
    monkeypatch: pytest.MonkeyPatch, index: Any = None, **keys: Any
) -> ValidationError:
    async def registry(org: str, namespace: str) -> Any:
        return index or relation_world(retired=("blocks",))

    monkeypatch.setattr(source_profile, "load_relations", registry)
    with pytest.raises(ValidationError) as e:
        await source_profile.validate_all("acme", NS, _profile(**keys), kind="web")
    return e.value


@pytest.mark.parametrize(
    ("keys", "reason", "field", "extractor"),
    [
        (
            {"extractors": [TICKET, {**TICKET, "version": 2}]},
            "extractor_duplicate",
            "profile.extractors[1]",
            "ticket_refs",
        ),
        (
            {"extractors": [{"default": "url_references"}, {**TICKET, "id": "url_references"}]},
            "extractor_duplicate",
            "profile.extractors[1]",
            "url_references",
        ),
        (
            {"extractors": [{"default": "no_such_rule"}]},
            "extractor_default_unknown",
            "profile.extractors[0].default",
            "no_such_rule",
        ),
        (
            {"links": [FIXED_BY], "extractors": [{**TICKET, "id": "fixed_by"}]},
            "rule_id_shared",
            "profile.extractors[0]",
            "fixed_by",
        ),
        (
            {"extractors": [{**TICKET, "id": "text"}]},
            "rule_id_reserved",
            "profile.extractors[0]",
            "text",
        ),
        (
            {"extractors": [TICKET, {**TICKET, "id": "two", "pattern": "(?P<number>[0-9]+"}]},
            "pattern_invalid",
            "profile.extractors[1].pattern",
            "two",
        ),
        (
            {"extractors": [{**TICKET, "address": {"template": "https://x.example.com/{owner}"}}]},
            "template_field",
            "profile.extractors[0].address.template",
            "ticket_refs",
        ),
        (
            {
                "extractors": [
                    {**TICKET, "output": [{"type": "key", "kind": "k" * 33, "capture": "number"}]}
                ]
            },
            "profile_key_kind",
            "profile.extractors[0].output[0].kind",
            "ticket_refs",
        ),
        (
            {
                "extractors": [
                    {
                        **TICKET,
                        "output": [{"type": "key", "kind": "recording", "capture": "number"}],
                    }
                ]
            },
            "profile_key_kind_reserved",
            "profile.extractors[0].output[0].kind",
            "ticket_refs",
        ),
        # The kind a worker's source carries, which a search's `kinds` selects it by.
        (
            {
                "extractors": [
                    {
                        **TICKET,
                        "output": [{"type": "key", "kind": "mcp", "capture": "number"}],
                    }
                ]
            },
            "profile_key_kind_reserved",
            "profile.extractors[0].output[0].kind",
            "ticket_refs",
        ),
        (
            {
                "extractors": [
                    {
                        **TICKET,
                        "output": [
                            {"type": "mention", "entity_kind": "person", "capture": "project"}
                        ],
                    }
                ]
            },
            "person_edges_off",
            "profile.extractors[0].output[0]",
            "ticket_refs",
        ),
        (
            {
                "extractors": [
                    {
                        **TICKET,
                        "address": {"template": "entity:person/{project}", "context": "none"},
                    }
                ]
            },
            "person_edges_off",
            "profile.extractors[0].output[0]",
            "ticket_refs",
        ),
        (
            {"extractors": [{**TICKET, "output": [{"type": "link", "relation": "fixxes"}]}]},
            "relation_unknown",
            "profile.extractors[0].output[0].relation",
            "ticket_refs",
        ),
        (
            {"extractors": [{**TICKET, "output": [{"type": "link", "relation": "blocks"}]}]},
            "relation_retired",
            "profile.extractors[0].output[0].relation",
            "ticket_refs",
        ),
        (
            {"extractors": [{**TICKET, "output": [{"type": "link", "relation": "supersedes"}]}]},
            "relation_reserved",
            "profile.extractors[0].output[0].relation",
            "ticket_refs",
        ),
    ],
)
async def test_each_extractor_refusal_names_its_field_and_extractor(
    monkeypatch: pytest.MonkeyPatch,
    keys: dict[str, Any],
    reason: str,
    field: str,
    extractor: str,
) -> None:
    e = await _refusal(monkeypatch, **keys)
    assert (e.code, e.extra["reason"], e.extra["field"]) == ("VALIDATION_FAILED", reason, field)
    assert e.extra["extractor"] == extractor


async def test_a_key_output_with_a_key_kind_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    """A kind of 32 characters is a key kind; one the schema refuses never reaches the
    check."""
    for kind in ("ticket", "k" * 32):
        key = {"type": "key", "kind": kind, "capture": "number"}
        await _refusal_free(monkeypatch, extractors=[{**TICKET, "output": [key]}])
    for kind in ("Error", "1code", "err-code", ""):
        with pytest.raises(PydanticValidationError):
            _profile(extractors=[{**TICKET, "output": [{**KEY_OUTPUT, "kind": kind}]}])


async def test_a_bare_reference_needs_the_container_field_it_fills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    e = await _refusal(monkeypatch, extractors=[{**BARE, "pattern": "#(?P<number>[0-9]+)"}])
    assert (e.extra["reason"], e.extra["field"]) == (
        "template_field",
        "profile.extractors[0].address.template",
    )
    await _refusal_free(monkeypatch, extractors=[BARE], container=CONTAINER)


async def _refusal_free(monkeypatch: pytest.MonkeyPatch, index: Any = None, **keys: Any) -> None:
    async def registry(org: str, namespace: str) -> Any:
        return index or relation_world()

    monkeypatch.setattr(source_profile, "load_relations", registry)
    await source_profile.validate_all("acme", NS, _profile(**keys), kind="web")


async def test_a_mention_whose_relation_takes_no_entity_end_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items_only = relations.index(
        [RelationDef("mentions", inverse="mentioned_by", from_types=("item",), to_types=("item",))]
    )
    rule = {**TICKET, "output": [{"type": "mention", "entity_kind": "team", "capture": "project"}]}
    e = await _refusal(monkeypatch, items_only, extractors=[rule])
    # a mention names no relation: its entity kind decides the end
    assert (e.extra["reason"], e.extra["field"], e.extra["relation"]) == (
        "profile_endpoint_type",
        "profile.extractors[0].output[0].entity_kind",
        "mentions",
    )


async def test_a_link_to_an_entity_address_is_checked_against_that_entity_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The derive types a link's end by its address, so the check does: a template that
    is an entity address is an `entity:<kind>` end, never an item."""

    def registry(*to: str) -> Any:
        return relations.index(
            [RelationDef("references", inverse="referenced_by", from_types=("item",), to_types=to)]
        )

    team = {**TICKET, "address": {"template": "entity:team/{project}", "context": "none"}}
    await _refusal_free(monkeypatch, registry("entity:team"), extractors=[team])
    e = await _refusal(monkeypatch, registry("item"), extractors=[team])
    assert (e.extra["reason"], e.extra["field"]) == (
        "profile_endpoint_type",
        "profile.extractors[0].output[0].relation",
    )
    await _refusal_free(monkeypatch, registry("item"), extractors=[TICKET])


async def test_more_extractors_than_the_deployment_runs_are_refused_with_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "knowledge_extractors_per_source_max", 1)
    e = await _refusal(monkeypatch, extractors=[TICKET, {"default": "url_references"}])
    assert (e.extra["reason"], e.extra["field"], e.extra["limit"]) == (
        "extractors_max",
        "profile.extractors",
        1,
    )


async def test_a_change_leaving_the_extractors_is_checked_only_where_its_keys_reach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stored extractor passed when it was stored: a change that sends neither
    `extractors` nor `container` is not refused for a rule a later build admits or a
    count past a lowered limit, and still is for a field rule taking an extractor's id or
    a person output while person edges are off."""

    async def registry(org: str, namespace: str) -> Any:
        return relation_world()

    monkeypatch.setattr(source_profile, "load_relations", registry)
    monkeypatch.setattr(settings, "knowledge_extractors_per_source_max", 1)
    later = {**TICKET, "id": "later", "pattern": "(?P<number>[0-9]+"}
    stored = _profile(extractors=[TICKET, later])
    await source_profile.validate_all(
        "acme", NS, stored, {"links", "trust", "person_edges"}, kind="web"
    )
    for sent, reason in (({"container"}, "extractors_max"), (None, "extractors_max")):
        with pytest.raises(ValidationError) as e:
            await source_profile.validate_all("acme", NS, stored, sent, kind="web")
        assert e.value.extra["reason"] == reason
    shared = _profile(extractors=[TICKET], links=[{**FIXED_BY, "id": "ticket_refs"}])
    with pytest.raises(ValidationError) as e:
        await source_profile.validate_all("acme", NS, shared, {"links"}, kind="web")
    assert e.value.extra["reason"] == "rule_id_shared"
    person = [{"type": "mention", "entity_kind": "person", "capture": "project"}]
    people = _profile(extractors=[{**TICKET, "output": person}])
    with pytest.raises(ValidationError) as e:
        await source_profile.validate_all("acme", NS, people, {"person_edges"}, kind="web")
    assert (e.value.extra["reason"], e.value.extra["field"]) == (
        "person_edges_off",
        "profile.extractors[0].output[0]",
    )


async def test_a_container_rule_with_no_field_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    e = await _refusal(monkeypatch, container={"pattern": "#([0-9]+)", "prefix": "x"})
    assert (e.extra["reason"], e.extra["field"]) == (
        "container_invalid",
        "profile.container.pattern",
    )


# A narrower pattern for the ticket extractor: another rule at whatever version it names.
NARROWED = {**TICKET, "pattern": r"\b(?P<project>OPS)-(?P<number>[0-9]{1,6})\b"}


async def test_a_rule_changed_at_its_version_is_refused(profile_world: ProfileWorld) -> None:
    """A version's links and audit labels are kept by its id and version alone, so a dry
    run and an apply that change a rule and keep its version are refused and write
    nothing; the change applies at a new version."""
    profile_world.store(_profile(extractors=[TICKET]), 1)
    for call in (source_profile.preview, source_profile.apply):
        with pytest.raises(ValidationError) as e:
            await call(SOURCE, _profile(extractors=[NARROWED]))
        assert (e.value.extra["reason"], e.value.extra["field"]) == (
            "extractor_version_reused",
            "profile.extractors[0].version",
        )
        assert e.value.extra["extractor"] == "ticket_refs" and "above 1" in e.value.message
    assert profile_world.inserts == [] and profile_world.audits == []
    assert profile_world.retired == []
    answer = await source_profile.apply(SOURCE, _profile(extractors=[{**NARROWED, "version": 2}]))
    assert answer.changed
    # The version it stopped running goes before the profile rows that stop it, and again
    # after them, with any label written in between.
    assert profile_world.retired == [("ticket_refs", 1)] * 2
    assert profile_world.order[-4:] == ["audit", "retire", "rows", "retire"]


async def test_an_inline_rule_s_audits_go_with_the_apply_that_stops_it(
    profile_world: ProfileWorld,
) -> None:
    """An apply that stops running an inline version retires its samples and labels, so
    the shipped rule of its id and version, this release's or a later one's, reads none
    of them; a shipped rule dropped keeps its own. The shipped rule put in the inline
    one's place at that version is refused, with a fix that leaves its version alone."""
    url = reference_rules.default_rule("url_references")
    inline = {
        **url.model_dump(mode="json"),
        "pattern": r"https?://example\.com/(?P<owner>\w+)/(?P<repo>\w+)/issues/(?P<number>\d+)",
    }
    profile_world.store(_profile(extractors=[inline]), 1)
    profile_world.audited = {("url_references", url.version)}
    shipped = _profile(extractors=[{"default": "url_references"}])
    with pytest.raises(ValidationError) as e:
        await source_profile.apply(SOURCE, shipped)
    assert (e.value.extra["reason"], e.value.extra["field"]) == (
        "extractor_version_reused",
        "profile.extractors[0]",
    )
    assert "without the inline rule first" in e.value.message
    assert profile_world.retired == [] and profile_world.inserts == []

    assert (await source_profile.apply(SOURCE, _profile(extractors=[]))).changed
    assert profile_world.retired == [("url_references", url.version)] * 2
    assert profile_world.audited == set()
    assert (await source_profile.apply(SOURCE, shipped)).changed
    profile_world.audited = {("url_references", url.version)}  # the shipped rule's own
    assert (await source_profile.apply(SOURCE, _profile(extractors=[]))).changed
    assert profile_world.retired == [("url_references", url.version)] * 2
    assert profile_world.audited == {("url_references", url.version)}


async def test_an_inline_rule_at_a_version_that_holds_audits_is_refused(
    profile_world: ProfileWorld,
) -> None:
    """Samples and labels outlive a rule the profile dropped when it was a shipped rule,
    or an inline one a build before their retirement dropped: an inline rule added at a
    version that holds them is refused, above them it applies, and a shipped rule, which
    names one text at each version, is not asked."""
    profile_world.store(_profile(extractors=[{"default": "url_references"}]), 1)
    profile_world.audited = {("ticket_refs", 1), ("ticket_refs", 3), ("url_references", 1)}
    with pytest.raises(ValidationError) as e:
        await source_profile.apply(SOURCE, _profile(extractors=[NARROWED]))
    assert e.value.extra["reason"] == "extractor_version_reused"
    assert "above 3" in e.value.message
    assert profile_world.inserts == []
    back = _profile(extractors=[{"default": "url_references"}, {**NARROWED, "version": 4}])
    assert (await source_profile.apply(SOURCE, back)).changed


# ---- compiled once, and a rule this build cannot load ----


def _digest(p: SourceProfile) -> str:
    return profiles.class_digests(p, [profiles.EXTRACTORS_CLASS])[profiles.EXTRACTORS_CLASS]


def _loaded(p: SourceProfile) -> source_profile.Loaded:
    return source_profile.compiled_extractors(p)


@pytest.fixture
def unloadable(monkeypatch: pytest.MonkeyPatch) -> list[dict[tuple[str, str], int]]:
    """Each count of extractors a derive does not run, with no source logged yet."""
    counted: list[dict[tuple[str, str], int]] = []
    monkeypatch.setattr(source_profile, "record_extractor_matches", counted.append)
    monkeypatch.setattr(source_profile, "_UNLOADABLE_LOGGED", LogOnce())
    return counted


def _compiled_on(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The thread of each RE2 program a rule or container rule compiles, from now."""
    threads: list[int] = []
    real = reference_rules.compile_pattern

    def compile_pattern(*args: Any, **kwargs: Any) -> Any:
        threads.append(threading.get_ident())
        return real(*args, **kwargs)

    monkeypatch.setattr(reference_rules, "compile_pattern", compile_pattern)
    return threads


async def test_a_check_and_a_dry_run_compile_their_rules_off_the_loop(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rule and a container rule the compile caches do not hold compile in a worker
    thread when a change is checked and when it is previewed, as in a derive: the event
    loop never pays for a compile."""
    loop_thread = threading.get_ident()
    compiled_on = _compiled_on(monkeypatch)
    _sampling(monkeypatch, [_ticket("https://tracker.example.com/acme/41", "ENG-12")])
    p = _profile(extractors=[BARE, TICKET], container=CONTAINER)

    async def unchecked(*_: Any, **__: Any) -> None:
        return None

    for step in ("check", "dry run"):
        reference_rules.compiled_json.cache_clear()
        extraction.container_of.cache_clear()
        compiled_on.clear()
        if step == "check":
            await source_profile.validate_all("acme", NS, p, kind="web")
        else:
            # the dry run's own compile, with no check before it to fill the caches
            monkeypatch.setattr(source_profile, "validate_all", unchecked)
            await source_profile.preview(SOURCE, p)
        assert compiled_on and loop_thread not in compiled_on, step


def test_compiled_extractors_take_each_rule_from_the_one_compile_cache() -> None:
    """Each rule is compiled once, by its JSON: a profile read again, or another trust
    policy over the same rules, compiles nothing more."""
    reference_rules.compiled_json.cache_clear()
    p = _profile(extractors=[TICKET, {"default": "url_references"}])
    first = _loaded(p)
    assert [c.spec.label for c in first.compiled] == [
        "deployment/ticket_refs@1",
        "default/url_references@1",
    ]
    assert first.unloaded == ()
    trusted = _loaded(_profile(extractors=p.extractors, trust=[{"id": "t", "rule": "ticket_refs"}]))
    assert [a.compiled for a in trusted.compiled] == [a.compiled for a in first.compiled]
    assert reference_rules.compiled_json.cache_info().misses == 2
    assert _loaded(SourceProfile()) is source_profile.NOT_LOADED
    # An extractor of keys alone is in the `keys` class only, and is compiled all the same.
    keys = {**TICKET, "id": "ticket_keys", "output": [KEY_OUTPUT]}
    assert [c.id for c in _loaded(_profile(extractors=[keys])).compiled] == ["ticket_keys"]
    mixed = _profile(extractors=[TICKET, {"default": "url_references"}, keys])
    beside = _loaded(mixed)
    assert [c.id for c in beside.compiled] == ["ticket_refs", "url_references", "ticket_keys"]
    # A write compiles the extractors with a key output alone.
    keying = source_profile.compiled_extractors(mixed, keys=True)
    assert [c.id for c in keying.compiled] == ["ticket_keys"]


async def test_dry_runs_keep_no_compiled_rule_past_the_compile_caches_bound(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer's dry runs of ever new rules keep no more compiled rules alive than
    `compiled_json` holds: nothing else keeps one past the preview that compiled it."""
    _sampling(monkeypatch, [_ticket("https://tracker.example.com/acme/41", "ENG-12")])
    bound = reference_rules.compiled_json.cache_info().maxsize or 0
    reference_rules.compiled_json.cache_clear()

    def alive() -> int:
        gc.collect()
        return sum(isinstance(o, reference_rules.Compiled) for o in gc.get_objects())

    before = alive()
    for n in range(bound + 8):
        await source_profile.preview(SOURCE, _profile(extractors=[{**TICKET, "id": f"rule_{n}"}]))
    assert alive() - before <= bound


async def test_a_stored_rule_this_build_cannot_load_is_counted_each_derive_and_logged_once(
    unloadable: list[dict[tuple[str, str], int]], caplog: pytest.LogCaptureFixture
) -> None:
    # A rule an older check let through: its template names a field no group fills.
    broken = SourceProfile.model_construct(
        extractors=[
            reference_rules.ReferenceRule.model_validate(TICKET),
            reference_rules.ReferenceRule.model_validate(
                {**TICKET, "id": "later", "address": {"template": "https://x.example.com/{q}"}}
            ),
            profiles.DefaultExtractor(default="shipped_later"),
        ]
    )
    digest = _digest(broken)
    got = await source_profile.source_extractors(broken, digest, **WHERE)
    assert [c.id for c in got.compiled] == ["ticket_refs"]
    assert got.unloaded_ids == ("shipped_later", "later")
    each = {("deployment", "extractor_unloadable"): 1, ("default", "extractor_unloadable"): 1}
    assert unloadable == [each]
    assert "later" in caplog.text and "shipped_later" in caplog.text
    assert "org=acme source=eng/tickets" in caplog.text
    assert "x.example.com" not in caplog.text
    await source_profile.source_extractors(broken, digest, **WHERE)
    assert unloadable == [each, each]
    assert caplog.text.count("not loaded") == 1
    # Another source of the same profile is logged under its own name.
    await source_profile.source_extractors(broken, digest, **{**WHERE, "name": "issues"})
    assert caplog.text.count("not loaded") == 2 and "source=eng/issues" in caplog.text


async def test_a_profile_naming_only_defaults_this_build_does_not_ship_counts_them(
    unloadable: list[dict[tuple[str, str], int]], caplog: pytest.LogCaptureFixture
) -> None:
    later = SourceProfile.model_construct(
        extractors=[profiles.DefaultExtractor(default="shipped_later")]
    )
    for _ in range(2):
        got = await source_profile.source_extractors(later, _digest(later), **WHERE)
        assert got.compiled == () and got.unloaded_ids == ("shipped_later",)
    assert unloadable == [{("default", "extractor_unloadable"): 1}] * 2
    assert caplog.text.count("shipped_later") == 1


# ---- the highest known numbers ----


async def test_known_numbers_are_read_once_per_prefix_and_cached(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    reads: list[tuple[str, int]] = []

    async def highest(org: str, ns: str, prefix: str, pattern: str, group: int, **_: Any) -> Any:
        reads.append((prefix, group))
        if "DOWN" in prefix:
            raise ConnectionError("store unavailable")
        return {"https://tracker.example.com/OPS/": 90}.get(prefix)

    monkeypatch.setattr(source_profile.documents_store, "highest_number", highest)
    p = _profile(extractors=[BARE], container=CONTAINER)
    owners = [
        "https://tracker.example.com/OPS/1",
        "https://tracker.example.com/OPS/2",
        "https://tracker.example.com/ENG/3",
        "https://tracker.example.com/DOWN/4",
        "kb://notes/a.md",
    ]
    got = await source_profile.known_numbers("acme", NS, p, _loaded(p), owners)
    assert got == {"https://tracker.example.com/OPS/": 90}
    assert "unread for 1 prefixes: ConnectionError" in caplog.text
    assert sorted(reads) == [
        ("https://tracker.example.com/DOWN/", 2),
        ("https://tracker.example.com/ENG/", 2),
        ("https://tracker.example.com/OPS/", 2),
    ]
    await source_profile.known_numbers("acme", NS, p, _loaded(p), owners)
    assert len(reads) == 4  # only the failed prefix is read again
    unranged = _profile(extractors=[TICKET], container=CONTAINER)
    assert await source_profile.known_numbers("acme", NS, unranged, _loaded(unranged), owners) == {}
    assert await source_profile.known_numbers("acme", NS, _profile(), _loaded(p), owners) == {}
    # a ranged extractor the caller does not run reads nothing, its cached prefix included
    none_run = replace(_loaded(p), compiled=())
    assert await source_profile.known_numbers("acme", NS, p, none_run, owners) == {}
    assert len(reads) == 4


async def test_a_derive_reads_no_number_for_a_range_only_a_key_output_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The derive runs no extractor of keys alone, so its range check reads nothing; the
    write path's key extractors read the number. A defect: every derive of a source
    whose key extractor checks a range reads the container's highest number."""
    reads: list[str] = []

    async def highest(org: str, ns: str, prefix: str, *_: Any, **__: Any) -> int:
        reads.append(prefix)
        return 90

    monkeypatch.setattr(source_profile.documents_store, "highest_number", highest)
    keyed = {**BARE, "output": [KEY_OUTPUT]}
    stored_ = StoredProfile(_profile(extractors=[TICKET, keyed], container=CONTAINER), 1)
    owners = ["https://tracker.example.com/OPS/1"]
    derive = await item_links_write._extracting(
        "acme", NS, (NS, "tickets"), stored_, _digest(stored_.profile), owners
    )
    assert [c.id for c in derive.loaded.compiled] == ["ticket_refs"]
    assert derive.known == {} and reads == []
    keys = source_profile.compiled_extractors(stored_.profile, keys=True)
    known = await source_profile.known_numbers("acme", NS, stored_.profile, keys, owners)
    assert known == {"https://tracker.example.com/OPS/": 90}
    assert reads == ["https://tracker.example.com/OPS/"]


# ---- the preview ----


async def test_a_preview_lists_each_items_matches_and_writes_nothing(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    uri = "https://tracker.example.com/acme/41"
    plain = "https://tracker.example.com/acme/42"
    rows = [_ticket(uri, "Blocked by ENG-12 and OPS-7, see NOPE-0x"), _ticket(plain, "nothing")]
    _sampling(monkeypatch, rows)
    got = await source_profile.preview(SOURCE, _profile(extractors=[TICKET]))
    (item,) = got.items
    assert item.source_uri == uri and item.matches_total == 2
    assert [(m.text, m.address, m.outcome) for m in item.matches or ()] == [
        ("ENG-12", "https://tracker.example.com/ENG/12", "accepted"),
        ("OPS-7", "https://tracker.example.com/OPS/7", "accepted"),
    ]
    first = (item.matches or [])[0]
    assert (first.extractor, first.field, first.before, first.after) == (
        "deployment/ticket_refs@1",
        "body",
        "Blocked by ",
        " and OPS-7, see NOPE-0x",
    )
    assert sorted(a.asserter for a in item.added) == ["extractor:tickets/ticket_refs@1"] * 2
    assert got.totals["matched"] == 2 and got.totals["added"] == 2
    assert links.calls == [] and profile_world.rows == []


async def test_a_preview_without_extractors_answers_no_matches(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    uri = "https://tracker.example.com/acme/41"
    _sampling(monkeypatch, [_ticket(uri, f"see {uri}/fix")])
    got = await source_profile.preview(SOURCE, _profile(link_edges=True))
    (item,) = got.items
    assert item.matches is None and item.matches_total is None
    assert "matched" not in got.totals


def _no_store_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    async def highest(*_: Any, **__: Any) -> int:
        raise AssertionError("a preview reads no highest number from the store")

    monkeypatch.setattr(source_profile.documents_store, "highest_number", highest)


async def test_a_preview_counts_each_drop_reason_apart_from_the_link_counts(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_store_numbers(monkeypatch)
    container = {
        "pattern": r"^https://tracker\.example\.com/(?P<project>[a-z]+)/(?P<number>[0-9]+)$",
        "prefix": "https://tracker.example.com/{project}/",
    }
    bare = {**BARE, "pattern": r"#(?P<number>[0-9]{1,6})\b"}
    _sampling(monkeypatch, [_ticket("https://tracker.example.com/acme/41", "#45 and #9999")])
    got = await source_profile.preview(SOURCE, _profile(extractors=[bare], container=container))
    assert got.totals["match_out_of_range"] == 1 and got.totals["matched"] == 1
    (item,) = got.items
    assert item.matches_total == 2
    assert [(m.text, m.outcome) for m in item.matches or ()] == [
        ("#45", "accepted"),
        ("#9999", "out_of_range"),
    ]
    assert item.dropped.get("out_of_range") == 1 and "invalid" not in item.dropped


async def test_a_previews_range_check_reads_only_the_items_its_caller_may_read(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An item the caller may not read moves no match's outcome: the highest number is
    the readable items', so a range margin cannot measure the hidden ones."""
    _no_store_numbers(monkeypatch)
    container = {
        "pattern": r"^https://tracker\.example\.com/(?P<project>[a-z]+)/(?P<number>[0-9]+)$",
        "prefix": "https://tracker.example.com/{project}/",
    }
    bare = {**BARE, "pattern": r"#(?P<number>[0-9]{1,6})\b"}
    hidden = "https://tracker.example.com/acme/900"
    rows = [
        _ticket("https://tracker.example.com/acme/41", "#45 and #455"),
        _ticket("https://tracker.example.com/acme/50", "nothing"),
        _ticket(hidden, "secret"),
    ]
    _sampling(monkeypatch, rows, frozenset({hidden}))
    got = await source_profile.preview(SOURCE, _profile(extractors=[bare], container=container))
    (item,) = got.items
    assert [(m.text, m.outcome) for m in item.matches or ()] == [
        ("#45", "accepted"),
        ("#455", "out_of_range"),
    ]
    assert got.sampled == 2 and hidden not in got.model_dump_json()


async def test_a_preview_reads_every_sampled_item_and_notes_each_it_lists(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No total of text cuts a preview short, whatever its extractors: a deployment's
    rules read each item within their bound. Each listed item is noted at the revision
    read, for the dry run's receipts, and an item the answer does not list is not."""
    noted: list[tuple[str, str, int, int]] = []

    def note(namespace: str, uri: str, *, revision: int, doc_version: int = 0) -> None:
        noted.append((namespace, uri, revision, doc_version))

    monkeypatch.setattr(source_profile, "note_document", note)
    filler = ("plain words with no reference " * 40_000)[: 2**20]
    rows = [
        _ticket(f"https://tracker.example.com/acme/{n}", f"ENG-{n} {filler}").model_copy(
            update={"revision": 3, "version": 7}
        )
        for n in range(1, 6)
    ]
    plain = _ticket("https://tracker.example.com/acme/9", "nothing")
    _sampling(monkeypatch, [*rows, plain])
    got = await source_profile.preview(SOURCE, _profile(extractors=[TICKET]))
    assert got.sampled == 6 and not got.truncated
    assert [i.source_uri for i in got.items] == [r.source_uri for r in rows]
    assert [[m.address for m in i.matches or ()] for i in got.items] == [
        [f"https://tracker.example.com/ENG/{n}"] for n in range(1, 6)
    ]
    # each long item read in part, counted as an item and not as a drop
    assert got.totals["read_in_part"] == 5 and "match_read_in_part" not in got.totals
    assert noted == [("eng", r.source_uri, 3, 7) for r in rows]


async def test_a_preview_with_link_edges_off_runs_no_extractor(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    def compiled(*_: Any) -> Any:
        raise AssertionError("no extractor is compiled while link_edges is off")

    monkeypatch.setattr(source_profile, "compiled_extractors", compiled)
    uri = "https://tracker.example.com/acme/41"
    _sampling(monkeypatch, [_ticket(uri, "ENG-12")])
    got = await source_profile.preview(SOURCE, _profile(extractors=[TICKET], link_edges=False))
    assert got.sampled == 1 and "matched" not in got.totals
    assert all(i.matches is None and i.matches_total is None for i in got.items)


async def test_a_preview_of_other_keys_holds_the_links_of_a_rule_this_build_cannot_load(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trust change over a stored rule a later build admits and this one cannot
    compile: the preview is not refused, and keeps that rule's links as stored, as the
    derive does, instead of listing them removed."""
    monkeypatch.setattr(source_profile.source_rules, "profile_rows", links.profile_rows)
    uri = "https://tracker.example.com/acme/41"
    row = _ticket(uri, "Blocked by ENG-12")
    later = {**TICKET, "id": "later"}
    ns = SOURCE.namespace

    def store(p: SourceProfile, version: int) -> None:
        links.profiles = [
            {"namespace": ns, "source_name": "tickets", "source_id": SOURCE.source_id, **r}
            for r in _rows(p, version)
        ]

    links.registered[(ns, "tickets")] = SOURCE.source_id
    store(_profile(extractors=[TICKET, later]), 1)
    await item_links_write.on_wave([stored(row)])
    kept = ("extractor:tickets/later@1", "references", "https://tracker.example.com/ENG/12")
    assert kept in links.live(uri, ns)
    # this build's check refuses the later build's rule: its template names a field no
    # group of the pattern fills
    broken = reference_rules.ReferenceRule.model_validate(
        {**later, "address": {"template": "https://x.example.com/{q}", "context": "none"}}
    )
    ticket = reference_rules.ReferenceRule.model_validate(TICKET)
    store(SourceProfile.model_construct(extractors=[ticket, broken]), 2)
    _sampling(monkeypatch, [row])
    got = await source_profile.preview(
        SOURCE, _profile(trust=[{"id": "own", "rule": "ticket_refs"}])
    )
    (item,) = got.items
    assert [a.asserter for a in item.changed] == ["extractor:tickets/ticket_refs@1"]
    assert item.removed == [] and got.totals["removed"] == 0


async def test_a_dry_run_records_a_receipt_of_each_item_its_preview_noted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The update op's dry-run branch runs under the receipts wrapper: what the preview
    noted is written; an apply writes none."""
    recorded: list[list[tuple[str, str, str, int]]] = []

    def record(name: str, input: Any, out: Any, items_of: Any, bag: Any, **_: Any) -> None:
        notes = bag.paired()
        recorded.append([(*key, n.version) for key, held in notes.items() for n in held.values()])

    async def preview(src: KnowledgeSource, sent: SourceProfile) -> ProfilePreview:
        read_receipts.note_document("eng", "https://tracker.example.com/acme/41", revision=3)
        return ProfilePreview(sampled=1)

    async def apply(src: KnowledgeSource, sent: SourceProfile) -> Any:
        read_receipts.note_document("eng", "https://tracker.example.com/acme/41", revision=3)
        return ProfileAnswer(profile_version=2, digest="d", changed=True)

    async def registration(src: KnowledgeSource) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(settings, "read_receipts_enabled", True)
    monkeypatch.setattr(read_receipts, "_record", record)
    monkeypatch.setattr(source_profile, "preview", preview)
    monkeypatch.setattr(source_profile, "apply", apply)
    monkeypatch.setattr(sources, "card_update_registration", registration)
    sent = _profile(extractors=[TICKET])
    body = KnowledgeSourceUpdateInput(
        org="acme", namespace=NS, name="tickets", profile=sent, dry_run=True
    )
    out = await sources._set_profile(SOURCE, body, sent)
    assert out.preview is not None
    assert recorded == [[("document", "eng", "https://tracker.example.com/acme/41", 3)]]
    await sources._set_profile(SOURCE, body.model_copy(update={"dry_run": False}), sent)
    assert len(recorded) == 1


# ---- off the event loop ----


def _many(n: int) -> list[dict[str, Any]]:
    """`n` inline extractors of one shape, each its own rule."""
    return [{**TICKET, "id": f"refs_{i}"} for i in range(n)]


@pytest.mark.parametrize(
    ("items", "chars"),
    [(1, 2**20), (20, 200)],
    ids=["one item of 1 MiB", "a wave of short items"],
)
async def test_extractors_run_off_the_loop_and_keep_it_responsive(
    links: Store, monkeypatch: pytest.MonkeyPatch, items: int, chars: int
) -> None:
    """64 extractors compile and run in worker threads, over one long item and over a
    wave whose text is under the inline bound alike: with the compile cache cold, no rule
    compiles on the loop; while they run, a heartbeat on the loop ticking every 10 ms is
    never late by 50 ms; and no TtlCache is read off the loop. The heartbeat beats only
    while `contribute` runs: the store work around it is the loop's own."""
    profile = _profile(extractors=_many(64))
    _store_profile(links, profile)
    loop_thread = threading.get_ident()
    ran_on: list[int] = []
    compiled_on = _compiled_on(monkeypatch)
    cache_reads_off_loop: list[str] = []
    real_get = TtlCache.get

    def get(self: TtlCache[Any, Any], *args: Any, **kwargs: Any) -> Any:
        if threading.get_ident() != loop_thread:
            cache_reads_off_loop.append(str(args[:1]))
        return real_get(self, *args, **kwargs)

    def watched(c: Contributor) -> Contributor:
        def run(inp: DeriveInput) -> Any:
            ran_on.append(threading.get_ident())
            return c.run(inp)

        return Contributor(c.digest_class, c.asserters, run)

    monkeypatch.setattr(TtlCache, "get", get)
    monkeypatch.setattr(
        item_links_write, "_CONTRIBUTORS", tuple(map(watched, item_links_write._CONTRIBUTORS))
    )
    # each of the 64 rules compiles in this wave
    reference_rules.compiled_json.cache_clear()
    filler = ("plain words with no reference " * (chars // 30 + 1))[: chars - 8]
    rows = [
        doc(f"https://tracker.example.com/acme/{n}", content=f"ENG-{n} {filler}")
        for n in range(1, items + 1)
    ]
    lags: list[float] = []
    real_contribute = item_links_write.contribute

    async def beating(inputs: Any, quoted: Any = ()) -> Any:
        running = True

        async def heartbeat() -> None:
            while running:
                started = time.perf_counter()
                await asyncio.sleep(0.01)
                lags.append(time.perf_counter() - started - 0.01)

        beat = asyncio.create_task(heartbeat())
        try:
            return await real_contribute(inputs, quoted)
        finally:
            running = False
            await beat

    monkeypatch.setattr(item_links_write, "contribute", beating)
    await item_links_write.on_wave([stored(r) for r in rows])
    assert len(ran_on) == len(item_links_write._CONTRIBUTORS) * items
    assert loop_thread not in ran_on
    assert compiled_on and loop_thread not in compiled_on
    assert cache_reads_off_loop == []
    assert lags and max(lags) < 0.05
    for r in rows:
        assert any(k[0].startswith("extractor:docs/refs_") for k in links.live(r.source_uri))


ERROR_KEYS: dict[str, Any] = {
    "id": "error_codes",
    "pattern": r"\berror (?P<code>[0-9]{1,4})\b",
    "address": {"template": "https://errors.example.com/{code}", "context": "none"},
    "output": [{"type": "key", "kind": "error_code", "capture": "code"}],
}


def _hiding(
    row: DocumentRow, *passages: str | tuple[str, str], reason: str = "markup_comment"
) -> DocumentRow:
    """`row` with the first of each of `passages` in its text stored as hidden, for
    `reason` or the reason a (passage, reason) pair names."""
    spans = []
    for passage in passages:
        text, why = passage if isinstance(passage, tuple) else (passage, reason)
        start = row.content.index(text)
        sha = hidden_text.passage_sha256(text)
        spans.append(hidden_text.HiddenSpan(sha, why, "", start, start + len(text)))
    spans.sort(key=lambda s: s.start)
    return row.model_copy(
        update={"hidden_json": hidden_text.spans_json(spans, checked=True), "hidden_checked": 1}
    )


async def test_a_preview_lists_each_items_keys_with_their_spans(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    uri = "https://tracker.example.com/acme/41"
    _sampling(monkeypatch, [_ticket(uri, "Failed with error 62.")])
    got = await source_profile.preview(SOURCE, _profile(extractors=[ERROR_KEYS]))
    (item,) = got.items
    assert [(k.kind, k.value, k.span) for k in item.keys or ()] == [("error_code", "62", (12, 20))]
    assert item.keys_total == 1 and item.added == []
    unkeyed = ("key_hidden", "key_too_long", "key_capped", "key_read_in_part")
    assert [got.totals[k] for k in ("keys", *unkeyed)] == [1, 0, 0, 0, 0]
    # an extractor of keys alone does not run in the derive, so it lists no matches
    assert item.matches is None and item.matches_total is None and "matched" not in got.totals
    assert links.calls == [] and profile_world.rows == []


async def test_a_preview_shows_twenty_keys_of_an_item_and_counts_them_all(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = " ".join(f"error {n}" for n in range(25))
    _sampling(monkeypatch, [_ticket("https://tracker.example.com/acme/41", text)])
    got = await source_profile.preview(SOURCE, _profile(extractors=[ERROR_KEYS]))
    (item,) = got.items
    assert [k.value for k in item.keys or ()] == [str(n) for n in range(20)]
    assert item.keys_total == 25 and got.totals["keys"] == 25 and got.truncated


async def test_a_preview_counts_the_key_matches_past_the_items_limit(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "knowledge_extractor_matches_per_item_max", 10)
    text = " ".join(f"error {n}" for n in range(25))
    _sampling(monkeypatch, [_ticket("https://tracker.example.com/acme/41", text)])
    got = await source_profile.preview(SOURCE, _profile(extractors=[ERROR_KEYS]))
    (item,) = got.items
    assert item.keys_total == 10 and (got.totals["keys"], got.totals["key_capped"]) == (10, 15)


def _shown(row: DocumentRow, shown: bool) -> DocumentRow:
    """`row`, its hidden passages shown to agents by a person when `shown`."""
    if not shown:
        return row
    visible = [s.passage_sha256 for s in hidden_text.spans_of(row.hidden_json)]
    return row.model_copy(update={"hidden_visible": visible})


@pytest.mark.parametrize(
    ("reason", "shown", "counted"),
    [("markup_comment", False, 0), ("markup_comment", True, 0), ("hidden_slide", False, 1)],
)
async def test_a_preview_lists_no_key_in_a_hidden_passage_and_counts_one_it_reads(
    profile_world: ProfileWorld,
    links: Store,
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
    shown: bool,
    counted: int,
) -> None:
    """No hidden passage gives a key, as a write gives none. The key step reads the text
    a read serves with no passage shown, as a write keys it: a hidden slide stays in it
    and is counted `key_hidden`; any other passage, shown to agents or not, is not read,
    so no count tells the caller what it holds."""
    row = _ticket("https://tracker.example.com/acme/41", "Failed with error 62, then error 7.")
    _sampling(monkeypatch, [_shown(_hiding(row, "error 7", reason=reason), shown)])
    got = await source_profile.preview(SOURCE, _profile(extractors=[ERROR_KEYS]))
    (item,) = got.items
    assert [k.value for k in item.keys or ()] == ["62"] and item.keys_total == 1
    assert (got.totals["keys"], got.totals["key_hidden"]) == (1, counted)


@pytest.mark.parametrize("shown", [True, False])
async def test_a_preview_lists_a_value_hidden_first_where_it_shows(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch, shown: bool
) -> None:
    """A defect: the hidden occurrence wins the value's one match and the item lists no
    key, though its visible text names the value. The span is an offset into the text a
    read serves, which leaves out a passage no person showed to agents."""
    text = "Note: error 62. The deploy failed with error 62."
    row = _ticket("https://tracker.example.com/acme/41", text)
    _sampling(monkeypatch, [_shown(_hiding(row, "error 62"), shown)])
    got = await source_profile.preview(SOURCE, _profile(extractors=[ERROR_KEYS]))
    (item,) = got.items
    at = text.rindex("error 62") - (0 if shown else len("error 62"))
    assert [(k.value, k.span) for k in item.keys or ()] == [("62", (at, at + len("error 62")))]
    assert (got.totals["keys"], got.totals["key_hidden"]) == (1, 0)


SMALL_PRINT = "[small print: also OPS-7]"


async def test_a_preview_shows_no_match_link_or_count_from_a_passage_a_read_leaves_out(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A defect: a writer's dry run lists the match in a passage the original hid, its
    link, its count and the context of the matches beside it, though `knowledge.get`
    leaves the passage out for that caller. The preview plans the text a read serves:
    its spans are offsets into that text."""
    text = f"Blocked by ENG-12 {SMALL_PRINT} and QA-3 later"
    served = "Blocked by ENG-12  and QA-3 later"
    row = _ticket("https://tracker.example.com/acme/41", text)
    _sampling(monkeypatch, [_hiding(row, SMALL_PRINT)])
    got = await source_profile.preview(SOURCE, _profile(extractors=[TICKET]))
    (item,) = got.items
    at = served.index("QA-3")
    assert [(m.text, m.span, m.before, m.after) for m in item.matches or ()] == [
        ("ENG-12", (11, 17), "Blocked by ", "  and QA-3 later"),
        ("QA-3", (at, at + 4), "Blocked by ENG-12  and ", " later"),
    ]
    assert sorted(a.to for a in item.added) == [
        "https://tracker.example.com/ENG/12",
        "https://tracker.example.com/QA/3",
    ]
    assert item.matches_total == 2
    assert (got.totals["matched"], got.totals["added"], got.totals["items_changed"]) == (2, 2, 1)
    answer = got.model_dump_json()
    assert "OPS" not in answer and "small print" not in answer


async def test_a_preview_reads_a_match_crossing_a_hidden_passage_as_a_read_serves_it(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _ticket("https://tracker.example.com/acme/41", "Fixed in ENG-12345 today")
    _sampling(monkeypatch, [_hiding(row, "345 today")])
    got = await source_profile.preview(SOURCE, _profile(extractors=[TICKET]))
    (item,) = got.items
    assert [(m.text, m.after) for m in item.matches or ()] == [("ENG-12", "")]
    assert [a.to for a in item.added] == ["https://tracker.example.com/ENG/12"]
    assert "345" not in got.model_dump_json()


# A mention whose capture runs on past the word that starts it.
PROBE: dict[str, Any] = {
    "id": "probe",
    "pattern": r"(?P<w>\w+)(?P<x>.{1,200})",
    "address": {"template": "https://x.example/{w}", "context": "none"},
    "output": [{"type": "mention", "entity_kind": "ticket", "capture": "x"}],
}


async def test_a_preview_mention_captures_no_text_of_a_hidden_passage(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A defect: a mention's capture runs into the passage, and its end names the
    passage's words."""
    passage = "[small print: secret words]"
    row = _ticket("https://tracker.example.com/acme/41", f"Note one {passage} two")
    _sampling(monkeypatch, [_hiding(row, passage)])
    got = await source_profile.preview(SOURCE, _profile(extractors=[PROBE]))
    (item,) = got.items
    assert item.added and item.matches
    answer = got.model_dump_json()
    assert "secret" not in answer and "small print" not in answer


async def test_a_preview_shows_a_match_in_a_passage_a_person_showed_to_agents(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _ticket("https://tracker.example.com/acme/41", f"See {SMALL_PRINT}")
    _sampling(monkeypatch, [_shown(_hiding(row, SMALL_PRINT), True)])
    got = await source_profile.preview(SOURCE, _profile(extractors=[TICKET]))
    (item,) = got.items
    assert [(m.text, m.before) for m in item.matches or ()] == [
        ("OPS-7", "See [small print: also ")
    ]
    assert [a.to for a in item.added] == ["https://tracker.example.com/OPS/7"]


async def test_a_preview_shifts_every_span_by_the_passages_a_read_leaves_out_alone(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A passage a read leaves out, then a hidden slide it keeps: each span after the
    first is shifted by that passage alone, a match in the slide shows where the served
    text holds it, and the slide gives no key and is counted `key_hidden`."""
    gone, slide = "[small print: QA-3]", "[slide: OPS-7 error 9]"
    text = f"See {gone} then ENG-12 {slide} and error 62 here"
    served = text.replace(gone, "")
    row = _ticket("https://tracker.example.com/acme/41", text)
    _sampling(monkeypatch, [_hiding(row, gone, (slide, "hidden_slide"))])
    got = await source_profile.preview(SOURCE, _profile(extractors=[TICKET, ERROR_KEYS]))
    (item,) = got.items

    def at(s: str) -> tuple[int, int]:
        return served.index(s), served.index(s) + len(s)

    assert [(m.text, m.span) for m in item.matches or ()] == [
        ("ENG-12", at("ENG-12")),
        ("OPS-7", at("OPS-7")),
    ]
    assert [(k.value, k.span) for k in item.keys or ()] == [("62", at("error 62"))]
    assert (got.totals["keys"], got.totals["key_hidden"]) == (1, 1)
    assert "QA" not in got.model_dump_json()


async def test_a_previews_key_span_maps_from_the_key_text_to_the_text_the_derive_reads(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The key text leaves out a passage a person shows to agents, and the text the derive
    reads keeps it: two cut sets. A key after both is reported where the derive's text
    holds it, and the shown passage gives a link and no key. A defect: the key's span is
    an offset into the key text, short by the shown passage."""
    shown, gone = "[aside: OPS-7 error 5]", "[small print: QA-3]"
    text = f"See {shown} then {gone} and error 62 here"
    served = text.replace(gone, "")
    row = _hiding(_ticket("https://tracker.example.com/acme/41", text), shown, gone)
    row = row.model_copy(update={"hidden_visible": [hidden_text.passage_sha256(shown)]})
    _sampling(monkeypatch, [row])
    got = await source_profile.preview(SOURCE, _profile(extractors=[TICKET, ERROR_KEYS]))
    (item,) = got.items
    at = served.index("error 62")
    assert [(k.value, k.span) for k in item.keys or ()] == [("62", (at, at + len("error 62")))]
    ops = served.index("OPS-7")
    assert [(m.text, m.span) for m in item.matches or ()] == [("OPS-7", (ops, ops + 5))]
    assert (got.totals["keys"], got.totals["key_hidden"]) == (1, 0)


async def test_a_preview_lists_no_key_of_an_ingested_file(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its chunks follow its blocks, which no key output keys, whatever its text
    matches."""
    row = _ticket("https://tracker.example.com/acme/41", "Failed with error 62.")
    _sampling(monkeypatch, [row.model_copy(update={"format": "pdf"})])
    got = await source_profile.preview(SOURCE, _profile(extractors=[ERROR_KEYS]))
    assert got.items == [] and got.totals["keys"] == 0


async def test_a_preview_matches_no_key_of_an_item_the_caller_may_not_read(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    readable, secret = "https://tracker.example.com/acme/41", "https://tracker.example.com/acme/9"
    rows = [_ticket(readable, "error 62"), _ticket(secret, "error 7")]
    _sampling(monkeypatch, rows, frozenset({secret}))
    got = await source_profile.preview(SOURCE, _profile(extractors=[ERROR_KEYS]))
    assert [(i.source_uri, [k.value for k in i.keys or ()]) for i in got.items] == [
        (readable, ["62"])
    ]
    assert got.sampled == 1 and got.totals["keys"] == 1


async def test_a_preview_without_key_outputs_answers_no_keys(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    _sampling(monkeypatch, [_ticket("https://tracker.example.com/acme/41", "error 62 in ENG-12")])
    got = await source_profile.preview(SOURCE, _profile(extractors=[TICKET]))
    (item,) = got.items
    assert item.keys is None and item.keys_total is None and "keys" not in got.totals


async def test_a_preview_with_link_edges_off_lists_keys_and_no_matches(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write keys its chunks whether or not `link_edges` is on, so the dry run lists
    the keys while it runs no link or mention extractor. A defect: a profile that turns
    links off previews no key its writes store."""
    _sampling(monkeypatch, [_ticket("https://tracker.example.com/acme/41", "error 62 in ENG-12")])
    p = _profile(extractors=[TICKET, ERROR_KEYS], link_edges=False)
    got = await source_profile.preview(SOURCE, p)
    (item,) = got.items
    assert [(k.kind, k.value) for k in item.keys or ()] == [("error_code", "62")]
    assert item.matches is None and "matched" not in got.totals and got.totals["keys"] == 1


async def test_a_preview_runs_its_key_step_in_the_contributors_worker_thread(
    profile_world: ProfileWorld, links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The key step runs beside the contributors in their one worker thread, never on
    the loop."""
    loop_thread = threading.get_ident()
    ran_on: list[tuple[str, int]] = []
    real_spans = key_outputs.key_spans

    def spans(*a: Any) -> Any:
        ran_on.append(("keys", threading.get_ident()))
        return real_spans(*a)

    def watched(c: Contributor) -> Contributor:
        def run(inp: DeriveInput) -> Any:
            ran_on.append((c.digest_class, threading.get_ident()))
            return c.run(inp)

        return Contributor(c.digest_class, c.asserters, run)

    monkeypatch.setattr(key_outputs, "key_spans", spans)
    monkeypatch.setattr(
        item_links_write, "_CONTRIBUTORS", tuple(map(watched, item_links_write._CONTRIBUTORS))
    )
    _sampling(monkeypatch, [_ticket("https://tracker.example.com/acme/41", "error 62")])
    got = await source_profile.preview(SOURCE, _profile(extractors=[TICKET, ERROR_KEYS]))
    assert got.totals["keys"] == 1 and ran_on[-1][0] == "keys"
    assert len({t for _, t in ran_on}) == 1 and ran_on[0][1] != loop_thread


# ---- the derive ----


def _store_profile(store: Store, p: SourceProfile, version: int = 1) -> None:
    store.registered[(NS, "docs")] = DOCS.source_id
    store.profiles = [
        {"namespace": NS, "source_name": "docs", "source_id": DOCS.source_id, **r}
        for r in _rows(p, version)
    ]


async def test_a_derive_writes_extractor_links_and_retracts_them_once_removed(
    links: Store,
) -> None:
    owner = "https://tracker.example.com/acme/41"
    row = doc(owner, content="Blocked by ENG-12.")
    _store_profile(links, _profile(extractors=[TICKET]))
    tally = LinkTally()
    with item_links_write.tally_into(tally):
        await item_links_write.on_wave([stored(row)])
    live = links.live(owner)
    assert ("extractor:docs/ticket_refs@1", "references", "https://tracker.example.com/ENG/12") in (
        live
    )
    record = links.record(owner)
    assert record is not None and "extractors=" in record["profile_digest"]
    assert tally.running == {"deployment/ticket_refs@1"}
    assert tally.extractors["deployment/ticket_refs@1"].stored_form() == {
        "matched": 1,
        "linked": 1,
        "dropped": {},
        "read_in_part": 0,
    }
    _store_profile(links, _profile(), version=2)
    await item_links_write.on_wave([stored(row)])
    assert not [k for k in links.live(owner) if k[0].startswith("extractor:")]


async def test_a_derive_writes_no_link_or_mention_from_a_passage_a_read_leaves_out(
    links: Store,
) -> None:
    """A defect: the write links the reference and the URL a passage the original hid
    states, and a mention's capture runs into it, so `knowledge.get` with `links` serves
    the passage's words to agents, though it leaves the passage out. The derive reads
    the text a read serves, as the dry run does; once a person shows the passage to
    agents, the next derive reads it too."""
    owner = "https://tracker.example.com/acme/41"
    passage = "[small print: OPS-7 https://hidden.example.com/page secret words]"
    text = f"Blocked by ENG-12 {passage} and QA-3, see https://docs.example.com/a"
    row = _hiding(doc(owner, content=text), passage)
    _store_profile(links, _profile(extractors=[TICKET, PROBE]))
    await item_links_write.on_wave([stored(row)])
    live = sorted((asserter, to) for asserter, _, to in links.live(owner))
    assert [x for x in live if not x[0].startswith("extractor:docs/probe")] == [
        ("extractor:docs/ticket_refs@1", "https://tracker.example.com/ENG/12"),
        ("extractor:docs/ticket_refs@1", "https://tracker.example.com/QA/3"),
        ("stated:text", "https://docs.example.com/a"),
    ]
    assert not [to for _, to in live if "OPS" in to or "hidden" in to or "secret" in to]
    shown = row.model_copy(update={"hidden_visible": [hidden_text.passage_sha256(passage)]})
    await item_links_write.on_wave([stored(shown.model_copy(update={"revision": 2}))])
    tos = {to for _, _, to in links.live(owner)}
    assert {"https://tracker.example.com/OPS/7", "https://hidden.example.com/page"} <= tos


async def test_a_derive_reads_a_match_across_a_cut_passage_as_a_read_serves_it(
    links: Store,
) -> None:
    """The served text joins the text either side of a passage it leaves out, and the
    derive links what an agent reads there, as the dry run lists it; dropping the match
    would show where the passage was cut. A defect: the write links the reference the
    stored text holds before the passage."""
    owner = "https://tracker.example.com/acme/41"
    row = _hiding(doc(owner, content="Fixed in ENG-12[x: note]345 today."), "[x: note]")
    _store_profile(links, _profile(extractors=[TICKET]))
    await item_links_write.on_wave([stored(row)])
    assert {to for _, _, to in links.live(owner)} == {"https://tracker.example.com/ENG/12345"}


async def test_an_item_an_earlier_build_derived_is_derived_again_once_the_gate_opens(
    links: Store, heads: dict[str, DocumentRow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A defect: the extractor link and the URL an earlier build took from a passage stay
    live until the item is written again, so `knowledge.get` with `links` serves the
    passage's words. That build's record holds no `text` part, which every derive of this
    build stamps, whatever the gate reads: before every replica derives from the text a
    read serves it reads current, and once the gate opens the sync marks the copy behind
    and its catch-up derives it again, which retracts them."""
    owner = "https://tracker.example.com/acme/41"
    passage = "[small print: OPS-7 https://hidden.example.com/page]"
    row = _hiding(doc(owner, content=f"Blocked by ENG-12 {passage}"), passage)
    _store_profile(links, _profile(extractors=[TICKET]))
    # The earlier build's derive: the stored text, the passage in, no `text` part.
    await item_links_write.on_wave([stored(row.model_copy(update={"hidden_json": ""}))])
    assert {"https://tracker.example.com/OPS/7", "https://hidden.example.com/page"} <= {
        to for _, _, to in links.live(owner)
    }
    record = links.record(owner)
    assert record is not None
    parts = profiles.digest_parts(record["profile_digest"])
    assert parts.pop(profiles.TEXT_CLASS) == profiles.SERVED_TEXT  # the gate reads closed
    record["profile_digest"] = profiles.digest_text(parts)  # as the earlier build writes it
    copies = [{"source_uri": owner, "revision": "1"}]
    await item_links_write.behind(DOCS, copies)
    assert "links_behind" not in copies[0]  # the gate reads closed: it reads current

    async def opened() -> bool:
        return True

    monkeypatch.setattr(item_links_write, "served_open", opened)
    await item_links_write.behind(DOCS, copies)
    assert copies[0].get("links_behind") == "1"
    heads[owner] = row
    assert (await item_links_write.catch_up(DOCS, [owner], lambda: False)).derived == 1
    assert {to for _, _, to in links.live(owner)} == {"https://tracker.example.com/ENG/12"}
    record = links.record(owner)
    assert record is not None and record["state"] == "current"
    assert profiles.digest_parts(record["profile_digest"])[profiles.TEXT_CLASS] == (
        profiles.SERVED_TEXT
    )
    again = [{"source_uri": owner, "revision": "1"}]
    await item_links_write.behind(DOCS, again)
    assert "links_behind" not in again[0]


async def test_a_turn_keeps_no_counts_of_an_extractor_of_keys_alone(links: Store) -> None:
    """The derive does not run it, so the counts a build before key outputs stored for
    it during a roll are dropped; a defect: they stay in `knowledge.source.list`."""
    owner = "https://tracker.example.com/acme/41"
    _store_profile(links, _profile(extractors=[TICKET, ERROR_KEYS]))
    tally = LinkTally()
    with item_links_write.tally_into(tally):
        await item_links_write.on_wave([stored(doc(owner, content="ENG-12 hit error 62."))])
    assert tally.running == {"deployment/ticket_refs@1"}
    earlier = {"deployment/error_codes@1": {"matched": 3, "linked": 0, "dropped": {}}}
    assert "deployment/error_codes@1" not in tally.extractor_counts(earlier)


async def test_a_scan_stopped_at_the_item_budget_keeps_the_links_it_held(links: Store) -> None:
    owner = "https://tracker.example.com/acme/41"
    _store_profile(links, _profile(extractors=[TICKET]))
    await item_links_write.on_wave([stored(doc(owner, content="See OPS-9999."))])
    late = ("extractor:docs/ticket_refs@1", "references", "https://tracker.example.com/OPS/9999")
    assert late in links.live(owner)
    many = "ENG-1 " * (reference_rules.SCAN_FLOOR + 10) + "See OPS-9999."
    await item_links_write.on_wave([stored(doc(owner, content=many, revision=2))])
    live = links.live(owner)
    assert late in live
    assert ("extractor:docs/ticket_refs@1", "references", "https://tracker.example.com/ENG/1") in (
        live
    )


async def test_bad_mention_capture_never_defers_the_wave(
    links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A capture no entity address takes drops that mention alone, counted on its item:
    the wave's other items derive, and no record is left pending."""
    deferred: list[int] = []
    monkeypatch.setattr(item_links_write, "record_links_deferred", deferred.append)
    paths = {
        "id": "paths",
        "pattern": r"path (?P<path>\S+)",
        "address": {"template": "https://files.example.com/{path}", "context": "none"},
        "output": [{"type": "mention", "entity_kind": "path", "capture": "path"}],
    }
    _store_profile(links, _profile(extractors=[paths]))
    a, b = "https://tracker.example.com/acme/1", "https://tracker.example.com/acme/2"
    await item_links_write.on_wave(
        [stored(doc(a, content="failed at path /var/log/app")), stored(doc(b, content="path disk"))]
    )
    assert list(links.live(b)) == [("extractor:docs/paths@1", "mentions", "entity:path/disk")]
    assert not [k for k in links.live(a) if k[0].startswith("extractor:")]
    first, second = links.record(a), links.record(b)
    assert first is not None and second is not None
    assert (first["state"], second["state"]) == ("current", "current")
    assert first["counts"]["address_invalid"] == 1
    assert deferred == []


async def test_extractors_write_nothing_while_link_edges_are_off(
    links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    def compiled(*_: Any, **__: Any) -> Any:
        raise AssertionError("no extractor is compiled while link_edges is off")

    monkeypatch.setattr(source_profile, "compiled_extractors", compiled)
    owner = "https://tracker.example.com/acme/41"
    _store_profile(links, _profile(extractors=[TICKET], link_edges=False))
    await item_links_write.on_wave([stored(doc(owner, content="ENG-12"))])
    assert not [k for k in links.live(owner) if k[0].startswith("extractor:")]


async def test_links_of_an_extractor_this_build_cannot_load_stay_as_stored(
    links: Store, unloadable: list[dict[tuple[str, str], int]]
) -> None:
    """A rule a later build runs and this one cannot compile: this build's derive holds
    every version of its links, and counts it."""
    owner = "https://tracker.example.com/acme/41"
    later = {**TICKET, "id": "later"}
    _store_profile(links, _profile(extractors=[TICKET, later]))
    await item_links_write.on_wave([stored(doc(owner, content="ENG-12"))])
    kept = ("extractor:docs/later@1", "references", "https://tracker.example.com/ENG/12")
    assert kept in links.live(owner)
    # A later build's rule this build's check refuses: its template names a field no
    # group of this build's pattern fills.
    broken = reference_rules.ReferenceRule.model_validate(
        {**later, "address": {"template": "https://x.example.com/{q}", "context": "none"}}
    )
    ticket = reference_rules.ReferenceRule.model_validate(TICKET)
    _store_profile(links, SourceProfile.model_construct(extractors=[ticket, broken]), version=2)
    await item_links_write.on_wave([stored(doc(owner, content="OPS-3", revision=2))])
    live = links.live(owner)
    assert kept in live
    assert ("extractor:docs/ticket_refs@1", "references", "https://tracker.example.com/OPS/3") in (
        live
    )
    assert not [k for k in live if k[0] == "extractor:docs/ticket_refs@1" and k[2].endswith("/12")]
    assert unloadable == [{("deployment", "extractor_unloadable"): 1}]


async def test_key_output_is_skipped_by_the_derive(links: Store) -> None:
    """A profile a later build applied with a key output: the wave writes the mention
    beside it and defers nothing."""
    codes = reference_rules.ReferenceRule.model_validate(
        {
            "id": "error_codes",
            "pattern": r"error (?P<code>[0-9]+)",
            "address": {"template": "https://errors.example.com/{code}", "context": "none"},
            "output": [
                {"type": "mention", "entity_kind": "error_code", "capture": "code"},
                {"type": "key", "kind": "error_code", "capture": "code"},
            ],
        }
    )
    _store_profile(links, SourceProfile.model_construct(extractors=[codes]))
    owner = "https://tracker.example.com/acme/41"
    tally = LinkTally()
    with item_links_write.tally_into(tally):
        await item_links_write.on_wave([stored(doc(owner, content="failed with error 62"))])
    assert list(links.live(owner)) == [
        ("extractor:docs/error_codes@1", "mentions", "entity:error_code/62")
    ]
    record = links.record(owner)
    assert record is not None and record["state"] == "current"
    assert tally.extractors["deployment/error_codes@1"].linked == 1


async def test_the_metric_counts_matches_by_origin_and_outcome(
    links: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    counted: list[dict[tuple[str, str], int]] = []
    monkeypatch.setattr(item_links_write, "record_extractor_matches", counted.append)
    _store_profile(links, _profile(extractors=[TICKET, BARE]))
    row = doc("https://tracker.example.com/acme/41", content="ENG-12 and #3")
    await item_links_write.on_wave([stored(row)])
    assert counted == [{("deployment", "matched"): 1, ("deployment", "unknown_container"): 1}]


# ---- the counts a sync state keeps ----


def test_a_turn_adds_to_each_versions_counts_and_drops_the_versions_no_longer_run() -> None:
    stored_counts = {
        "deployment/ticket_refs@1": {
            "matched": 4,
            "linked": 3,
            "dropped": {"capped": 1},
            "read_in_part": 1,
        },
        "deployment/old@1": {"matched": 9, "linked": 9, "dropped": {}, "read_in_part": 0},
    }
    tally = LinkTally()
    tally.ran(["deployment/ticket_refs@1", "deployment/ticket_refs@2"])
    tally.add_extractors(
        {
            "deployment/ticket_refs@1": ExtractorCount(2, 2, Counter({"capped": 1}), 2),
            "deployment/ticket_refs@2": ExtractorCount(1, 0, Counter({"invalid": 1})),
        }
    )
    assert tally.extractor_counts(stored_counts) == {
        "deployment/ticket_refs@1": {
            "matched": 6,
            "linked": 5,
            "dropped": {"capped": 2},
            "read_in_part": 3,
        },
        "deployment/ticket_refs@2": {
            "matched": 1,
            "linked": 0,
            "dropped": {"invalid": 1},
            "read_in_part": 0,
        },
    }
    # A turn whose derives read no profile keeps every stored count.
    assert LinkTally().extractor_counts(stored_counts) == stored_counts
    assert LinkTally().extractor_counts("not a mapping") == {}


def test_the_sync_state_keeps_extractor_counts_only_while_there_are_some() -> None:
    turn = source_sync.TurnResult()
    turn.links.ran(["deployment/ticket_refs@1"])
    turn.links.add_extractors({"deployment/ticket_refs@1": ExtractorCount(1, 1)})
    detail: dict[str, Any] = {}
    source_sync._record_turn(detail, turn, "2026-12-01T09:00:00Z", transcribing=False)
    assert detail["extractor_counts"] == {
        "deployment/ticket_refs@1": {"matched": 1, "linked": 1, "dropped": {}, "read_in_part": 0}
    }
    none = source_sync.TurnResult()
    none.links.ran([])
    source_sync._record_turn(detail, none, "2026-12-01T10:00:00Z", transcribing=False)
    assert "extractor_counts" not in detail


# ---- the source list ----


async def _not_admin() -> bool:
    return False


async def test_the_list_names_each_sources_extractors_with_their_counts(
    profile_world: ProfileWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile_world.store(_profile(extractors=[TICKET, {"default": "url_references"}]), 1)
    # The sync detail as the list decoded it from the source's sync state.
    detail = {
        "extractor_counts": {
            "deployment/ticket_refs@1": {
                "matched": 5,
                "linked": 4,
                "dropped": {"x": 1},
                "read_in_part": 2,
            }
        }
    }
    entries = [KnowledgeSourceEntry(name="tickets", kind="linear", credential_mode="shared")]
    await sources._fill_listed_profiles(
        "acme", "eng", [SOURCE], entries, {"tickets": detail}, {"tickets"}, admin=_not_admin
    )
    shipped = reference_rules.default_rule("url_references")
    # The audit's fields, which a list fills for an admin alone (`link_audits.fill_serving`).
    unaudited = {"serving": None, "labels": None, "lower_bound": None, "labels_to_promote": None}
    assert [e.model_dump() for e in entries[0].extractors] == [
        {
            "id": "ticket_refs",
            "version": 1,
            "origin": "deployment",
            "matched": 5,
            "linked": 4,
            "dropped": {"x": 1},
            "read_in_part": 2,
            **unaudited,
        },
        {
            "id": "url_references",
            "version": shipped.version,
            "origin": "default",
            "matched": 0,
            "linked": 0,
            "dropped": {},
            "read_in_part": 0,
            **unaudited,
        },
    ]
    hidden = [KnowledgeSourceEntry(name="tickets", kind="linear", credential_mode="shared")]
    await sources._fill_listed_profiles(
        "acme", "eng", [SOURCE], hidden, {"tickets": detail}, set(), admin=_not_admin
    )
    assert [e.matched for e in hidden[0].extractors] == [0, 0]


async def test_a_list_whose_profile_does_not_decode_notes_it_and_names_none(
    profile_world: ProfileWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    noted: list[tuple[str, str]] = []
    monkeypatch.setattr(
        degradations, "partial", lambda op, reason, e=None: noted.append((op, reason))
    )
    profile_world.store(_profile(extractors=[TICKET]), 1)
    profile_world.rows[0]["value"] = "[]"
    entries = [KnowledgeSourceEntry(name="tickets", kind="linear", credential_mode="shared")]
    await sources._fill_listed_profiles(
        "acme", "eng", [SOURCE], entries, {"tickets": {}}, {"tickets"}, admin=_not_admin
    )
    assert entries[0].extractors == []
    assert noted == [("knowledge.source.list", "profile_unread")]
