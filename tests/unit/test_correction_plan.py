"""The rules of a correction's change plan: what supports an item, the bounds, the
hash, the repeated close, and the passage a found citation is served with."""

from __future__ import annotations

import asyncio
import copy
import json
from types import SimpleNamespace
from typing import Any

import pydantic
import pytest

from server.core.errors import ValidationError
from server.knowledge.api.models_corrections import (
    CorrectionPlanItem,
    CorrectionPlanItemServed,
    CorrectionPlanTarget,
)
from server.knowledge.app import correction_plan as plans
from server.knowledge.domain import citation_pointer
from server.knowledge.domain import correction_plan as rules
from server.knowledge.domain.citations import PASSAGE_AROUND, compared_text, locate_each, passage
from server.knowledge.domain.corrections import MAX_REPORT_ID_CHARS, CorrectionRefused
from server.operations.registry import ALL_OPERATIONS

MEMORY_ID = "11111111-1111-4111-8111-111111111111"
SHA = "a" * 64
TOKEN = f"0:32:{'b' * 64}"


def _reference(**changed: Any) -> dict[str, Any]:
    kept = {"kind": "document", "namespace": "kb", "key": "handbook", "version": 3}
    return {**kept, "sha256": SHA, "doc_sha256": SHA, "recheck": [TOKEN], "missed": 0, **changed}


def _item(name: str = "price", **changed: Any) -> dict[str, Any]:
    target = {"memory_id": MEMORY_ID, "version": 7, "content_sha256": SHA}
    target |= {"memory_key": "", "memory_type": "semantic"}
    target |= {"agent": "-", "user_id": "-", "session_id": "-"}
    item = {"item": name, "action": "revise", "target": target, "value": "The plan is $12."}
    return {**item, "citations": [], "conflicting": [], "supports": [], "resolves": [], **changed}


def _row(**changed: Any) -> dict[str, Any]:
    """A read of the row `_item` names, as the recheck takes it: served, holding the
    item's content."""
    read = {"memory_id": MEMORY_ID, "memory_type": "semantic", "content_sha256": SHA}
    return {**read, "status": "active", "sensitivity": "", **changed}


def _add(name: str, key: str, **target: Any) -> dict[str, Any]:
    item = _item(name, action="add")
    item["target"] = {**item["target"], "memory_id": "", "version": 0, "content_sha256": ""}
    item["target"] |= {"memory_key": key, **target}
    return item


DIGEST = "0123456789abcdef"


def _graph(*steps: str) -> dict[str, Any]:
    """A linear procedure graph of `steps`."""
    nodes = [{"id": f"n{n}", "kind": "step", "text": text} for n, text in enumerate(steps)]
    edges = [{"src": f"n{n}", "dst": f"n{n + 1}"} for n in range(len(steps) - 1)]
    return {"nodes": nodes, "edges": edges}


def _procedure(name: str, **changed: Any) -> dict[str, Any]:
    """A `procedure` item on `procedure_refund` as its request states it."""
    value = changed.pop("value", _graph("Check", "Refund"))
    target = {"memory_id": "", "version": 0, "content_sha256": "", "memory_type": "semantic"}
    target |= {"memory_key": "procedure_refund", "agent": "cli", "user_id": "-"}
    target |= {"session_id": "-", "graph_digest": DIGEST, **changed}
    return _item(name, action="procedure", target=target, value=value)


def _stored(item: dict[str, Any], *references: dict[str, Any]) -> dict[str, Any]:
    target = {**item["target"], "memory_key": item["target"]["memory_key"] or "pricing/plan"}
    return rules.stored_item(item, target, list(references))


@pytest.mark.parametrize("kind", ["run", "reflection", "gap", "memory", "document"])
def test_a_hypothesis_alone_is_refused(kind: str) -> None:
    """Fails when an item supported only by a run, a reflection, a gap, a memory or a
    document passes: none of them is evidence."""
    ident = MEMORY_ID if kind == "memory" else "x1"
    missed = _reference(recheck=[], missed=2, sha256="", doc_sha256="")
    assert not rules.supported([missed], [f"{kind}:{ident}"])
    with pytest.raises(CorrectionRefused) as refused:
        rules.check_supported("price", [missed], [f"{kind}:{ident}"])
    assert refused.value.reason == "unsupported" and "'price'" in str(refused.value)


def test_a_report_or_a_found_citation_supports_an_item() -> None:
    assert rules.supported([], ["run:r1", "report:rep-1"])
    assert rules.supported([_reference()], [])
    # A plan whose every citation was missed rests on its report.
    assert rules.supported([_reference(recheck=[], missed=1)], ["report:rep-1"])
    assert not rules.supported([], [])
    rules.check_supported("price", [_reference()], [])


def test_the_plan_hash_changes_with_any_item_field_and_not_with_key_order() -> None:
    """Fails when a changed value, target, reference or item order keeps the hash, or
    a reordered JSON key changes it."""
    first = _stored(_item("a", supports=["report:r1"], resolves=["r1"]), _reference())
    second = _stored(_add("b", "pricing/new"))
    base = rules.plan_sha256(rules.canonical([first, second]))
    assert len(base) == 64

    def changed(path: list[Any], value: Any) -> str:
        items = copy.deepcopy([first, second])
        at: Any = items
        for step in path[:-1]:
            at = at[step]
        at[path[-1]] = value
        return rules.plan_sha256(rules.canonical(items))

    for path, value in (
        ([0, "value"], "The plan is $13."),
        ([0, "item"], "a2"),
        ([0, "target", "version"], 8),
        ([0, "target", "content_sha256"], "c" * 64),
        ([0, "citations", 0, "version"], 4),
        ([0, "citations", 0, "recheck"], []),
        ([0, "supports"], ["report:r2"]),
        ([0, "conflicting"], ["run:r9"]),
        ([0, "resolves"], []),
        ([1, "target", "memory_key"], "pricing/other"),
        ([1, "action"], "revise"),
    ):
        assert changed(path, value) != base, path
    assert rules.plan_sha256(rules.canonical([second, first])) != base
    reordered = [dict(reversed(list(item.items()))) for item in (first, second)]
    reordered[0]["target"] = dict(reversed(list(first["target"].items())))
    assert rules.plan_sha256(rules.canonical(reordered)) == base
    # The hash is over the stored text: the UTF-8 bytes of the canonical JSON.
    text = json.dumps([first, second], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert rules.canonical([first, second]) == text
    assert rules.stored_items(text) == [first, second] and rules.stored_items("") == []


def test_a_value_that_is_not_utf8_and_references_past_the_row_bound_are_refused() -> None:
    with pytest.raises(CorrectionRefused):
        rules.canonical([_stored(_item(value="\ud800"))])
    wide = [_reference(key="k" * 1000, version=n) for n in range(20)]
    with pytest.raises(CorrectionRefused) as refused:
        rules.canonical([_stored(_item(), *wide)])
    assert refused.value.reason == "references_too_large"
    with pytest.raises(CorrectionRefused) as early:
        rules.check_keys(["k" * (citation_pointer.MAX_STORED_BYTES + 1)])
    assert early.value.reason == "references_too_large"


def test_a_plan_past_fifty_citations_or_four_namespaces_is_refused() -> None:
    cited = [object()] * 25
    rules.check_items([_item("a", citations=cited), {**_add("b", "k"), "citations": cited}], 50)
    over = {**_add("b", "k"), "citations": [*cited, object()]}
    with pytest.raises(CorrectionRefused) as many:
        rules.check_items([_item("a", citations=cited), over], 50)
    assert many.value.reason == "too_many_citations"
    rules.check_namespaces("home", [["home", "a"], ["b", "c"]], 4)
    with pytest.raises(CorrectionRefused) as wide:
        # The correction's own namespace counts, also when no citation names it.
        rules.check_namespaces("home", [["a", "b"], ["c", "d"]], 4)
    assert wide.value.reason == "too_many_namespaces"
    for size in (0, rules.MAX_ITEMS + 1):
        with pytest.raises(CorrectionRefused):
            rules.check_items([_add(f"i{n}", f"k{n}") for n in range(size)], 50)


def test_two_items_on_one_target_are_refused() -> None:
    for pair in (
        [_item("a"), _item("b")],
        [_add("a", "pricing/new"), _add("b", "pricing/new")],
    ):
        with pytest.raises(CorrectionRefused) as refused:
            rules.check_items(pair, 50)
        assert refused.value.reason == "duplicate_target" and "'b'" in str(refused.value)
        assert refused.value.item == "b"
    # The same key for another user is another row.
    rules.check_items([_add("a", "pricing/new"), _add("b", "pricing/new", user_id="u1")], 50)
    # A procedure key and a definition key named twice are refused as any target is.
    definition = {"memory_type": "definition"}
    for pair in (
        [_procedure("a"), _procedure("b", value=_graph("Charge", "Send"))],
        [_add("a", "definition/arr", **definition), _add("b", "definition/arr", **definition)],
    ):
        with pytest.raises(CorrectionRefused) as refused:
            rules.check_items(pair, 50)
        assert (refused.value.reason, refused.value.item) == ("duplicate_target", "b")
    rules.check_items([_procedure("a"), _procedure("b", agent="other")], 50)


@pytest.mark.parametrize("name", ["", "-a", ".a", "a b", "a/b", "é", "a" * 65, "a\n"])
def test_an_item_name_outside_the_pattern_is_refused(name: str) -> None:
    with pytest.raises(CorrectionRefused):
        rules.check_items([_item(name)], 50)
    rules.check_items([_item("A1_b.c-d"), _add("9", "k")], 50)
    with pytest.raises(CorrectionRefused):
        rules.check_items([_item("a"), _add("a", "k")], 50)


def test_a_target_of_another_form_or_type_is_refused() -> None:
    bad = [
        _item(target={**_item()["target"], "memory_id": "not-an-id"}),
        _item(target={**_item()["target"], "content_sha256": "abc"}),
        _item(target={**_item()["target"], "version": 0}),
        _add("a", ""),
        _add("a", "k", agent="*"),
        _add("a", "k", memory_id=MEMORY_ID),
        _item(supports=["nonsense"]),
        _item(conflicting=[f"run:r{n}" for n in range(rules.MAX_ITEM_REFS + 1)]),
    ]
    for item in bad:
        with pytest.raises(CorrectionRefused) as refused:
            rules.check_items([item], 50)
        assert refused.value.item == item["item"]
    with pytest.raises(CorrectionRefused) as refused:
        rules.check_items([_add("a", "k", memory_type="procedural")], 50)
    assert refused.value.reason == "type_not_supported" and refused.value.item == "a"
    # The 422 names the item, as every refusal of a check does.
    assert plans._refused(refused.value).extra == {"reason": "type_not_supported", "item": "a"}


def _asked(*items: dict[str, Any]) -> list[dict[str, Any]]:
    """The items of a plan as `knowledge.corrections.close` reads them off its request."""
    fields = ("item", "action", "target", "value")
    plan = [CorrectionPlanItem(**{name: item[name] for name in fields}) for item in items]
    return plans.asked("o", "ns", plan).items


def test_a_target_sent_an_empty_user_or_session_names_the_namespace_wide_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when a plan's target keeps the empty string its request sent. An `add`
    item is then judged as one user's row, so the rule on what an item for the whole
    namespace may cite is skipped, where its write stores the row under `-`; a
    `procedure` item reads under `-` and holds the row it finds to the empty string; and
    two items that spell one row `""` and `-` pass as two targets. Fails too when a
    stored `add` item that holds the empty string is not stale at its accept."""
    empty = {"user_id": "", "session_id": ""}
    scope = {"org": "o", "namespace": "ns"}
    (added,) = _asked(_add("a", "pricing/new", **empty))
    write = plans.item_write(scope, added, None, dry_run=True)
    assert rules.readers(added["target"]) == "namespace"
    assert (write.agent, write.user_id, write.session_id) == ("-", "-", "-")
    assert [added["target"][part] for part in ("agent", "user_id", "session_id")] == ["-"] * 3
    for part in ("user_id", "session_id"):
        kept = {**added, "target": {**added["target"], part: ""}}
        assert rules.stale_reason(kept, None, []) == "target_changed"

    with pytest.raises(ValidationError) as refused:
        _asked(_add("a", "pricing/new", **empty), _add("b", "pricing/new"))
    assert (refused.value.extra["reason"], refused.value.extra["item"]) == ("duplicate_target", "b")

    async def served(key: Any) -> SimpleNamespace:
        # The row `procedure.add` stored for a request that sent the same empty values.
        held = (key.agent, key.user_id, key.session_id) == ("cli", "-", "-")
        return SimpleNamespace(found=held, agent="cli", user_id="-", session_id="-")

    monkeypatch.setattr("server.memory.app.handlers.handle_memory_get", served)
    (revised,) = _asked(_procedure("steps", **empty))
    found = asyncio.run(plans.exact_row(scope, revised["target"]))
    assert found is not None and (found.user_id, found.session_id) == ("-", "-")


def test_the_plan_model_admits_a_definition_and_a_procedure_item() -> None:
    """Fails when the namespace-wide definition row or a `procedure` item is refused, or
    a definition outside the scope the shared layer governs is admitted or refused with
    another reason than `definition_scope`."""
    definition = {"term": "ARR", "aliases": [], "body": "Yearly revenue."}
    governed = _add("term", "definition/arr", memory_type="definition")
    governed["value"] = definition
    asked = [
        CorrectionPlanItem(**{k: governed[k] for k in ("item", "action", "target", "value")}),
        CorrectionPlanItem(
            item="steps",
            action="procedure",
            target={"memory_key": "procedure_refund", "agent": "cli", "graph_digest": DIGEST},
            value=_graph("Check", "Refund"),
        ),
    ]
    items = [item.model_dump(mode="json") for item in asked]
    rules.check_items(items, 50)
    assert rules.is_definition(items[0]["target"]) and not rules.is_definition(items[1]["target"])
    assert items[1]["target"]["graph_digest"] == DIGEST
    outside = (
        _add("a", "definition/arr", memory_type="definition", agent="cli"),
        _add("a", "definition/arr", memory_type="definition", user_id="u1"),
        _add("a", "definition/arr", memory_type="definition", session_id="s1"),
        _add("a", "terms/arr", memory_type="definition"),
        _add("a", "definition/", memory_type="definition"),
        _add("a", "definition/arr"),
    )
    for item in outside:
        with pytest.raises(CorrectionRefused) as refused:
            rules.check_items([item], 50)
        assert (refused.value.reason, refused.value.item) == ("definition_scope", "a")
        assert "a definition" in str(refused.value) or "type definition" in str(refused.value)
    # The row a `revise` names is held to the same scope once it is read.
    row = {"memory_key": "definition/arr", "memory_type": "definition"}
    rules.check_type("a", {**row, "agent": "-", "user_id": "-", "session_id": "-"})
    with pytest.raises(CorrectionRefused) as refused:
        rules.check_type("a", {**row, "agent": "cli", "user_id": "-", "session_id": "-"})
    assert refused.value.reason == "definition_scope"


def test_a_procedure_target_names_a_digest() -> None:
    """Fails when a `procedure` item passes without the 16 hex characters of the graph
    it was written against, with a memory id, without a key, for every agent or with a
    value that is no object, or when a moved digest does not make the item stale."""
    rules.check_items([_procedure("a")], 50)
    bad = [
        _procedure("a", graph_digest=""),
        _procedure("a", graph_digest="0" * 15),
        _procedure("a", graph_digest="G" * 16),
        _procedure("a", graph_digest=SHA),
        _procedure("a", memory_id=MEMORY_ID),
        _procedure("a", memory_key=""),
        _procedure("a", agent="*"),
        _procedure("a", value="Check, then refund."),
    ]
    for item in bad:
        with pytest.raises(CorrectionRefused) as refused:
            rules.check_items([item], 50)
        assert refused.value.item == "a"
    stored = rules.stored_item(_procedure("a"), _procedure("a")["target"], [])
    assert rules.stale_reason(stored, {"graph_digest": DIGEST}, []) == ""
    assert rules.stale_reason(stored, {"graph_digest": "f" * 16}, []) == "target_changed"
    assert rules.stale_reason(stored, None, []) == "target_not_found"
    assert rules.stale_reason({**stored, "value": None}, {"graph_digest": DIGEST}, []) == (
        "target_changed"
    )
    # A repeated close is the stored plan only while it names the same digest.
    asked = [_procedure("a")]
    assert rules.same_plan([stored], asked, [[]])
    assert not rules.same_plan([stored], [_procedure("a", graph_digest="f" * 16)], [[]])
    # The outcome of an applied procedure item states the revision and whether it is
    # under test; a definition's states its promotion.
    revised = rules.outcome("a", rules.ITEM_APPLIED, version=9, revision=3, under_test=True)
    assert (revised["revision"], revised["under_test"], revised["memory_id"]) == (3, True, "")
    promoted = rules.outcome("d", rules.ITEM_APPLIED, promoted=True, promotion_event="e1")
    assert (promoted["promoted"], promoted["promotion_event"]) == (True, "e1")


def test_the_proposed_steps_are_the_steps_the_revision_serves() -> None:
    """Fails when a step the proposed graph flags `dead_end` is left out of the item's
    `proposed_steps` or of the dry run's `steps`: a revision clears the flag and serves
    the step."""
    graph = _graph("Check", "Skip the check", "Refund")
    graph["nodes"][1]["dead_end"] = True
    steps = ["Check", "Skip the check", "Refund"]
    stored = rules.stored_item(_procedure("a", value=graph), _procedure("a")["target"], [])
    assert plans._proposed_steps(stored) == steps
    assert plans._proposed_steps({**stored, "value": None}) == []
    held = {"name": "refund", "steps": ["Check", "Refund"], "graph": _graph("Check", "Refund")}
    row = SimpleNamespace(value=held, agent="cli", user_id="-", session_id="-", content_sha256=SHA)
    write = plans._revision_write({"org": "o", "namespace": "kb"}, stored, row)  # type: ignore[arg-type]
    assert write.value["steps"] == steps  # type: ignore[index]
    # The graph is judged as the author wrote it: the flag is cleared only by the write.
    assert write.value["graph"]["nodes"][1]["dead_end"] is True  # type: ignore[index]


def _report(report_id: str = "r1", **changed: Any) -> dict[str, Any]:
    """A stored report on the memory row `pricing/plan` of agent `cli`."""
    report = {"report_id": report_id, "target_kind": "memory", "target_key": "pricing/plan"}
    return {**report, "agent": "cli", "user_id": "-", "session_id": "-", **changed}


def _revises(name: str = "price", **changed: Any) -> dict[str, Any]:
    """A stored `revise` item of the row `_report` is about."""
    item = _item(name, **changed)
    item["target"] = {**item["target"], "agent": "cli", "memory_key": "pricing/plan"}
    return item


def test_a_report_is_resolved_only_by_a_revise_of_its_row() -> None:
    report, item = _report(), _revises()
    assert rules.publishing_item(report, [_add("other", "pricing/new"), item]) is item
    assert rules.publishing_item({**report, "target_kind": "document"}, [item]) is None
    assert rules.publishing_item({**report, "target_key": "pricing/other"}, [item]) is None
    assert rules.publishing_item({**report, "agent": "other"}, [item]) is None
    assert rules.publishing_item({**report, "target_kind": "", "target_key": ""}, [item]) is None
    assert rules.publishing_item(report, []) is None
    # An `add` under the reported key in the same scope revises nothing.
    assert rules.publishing_item(report, [_add("a", "pricing/plan", agent="cli")]) is None
    assert rules.refuse_unresolved("a").reason == "report_not_resolved_by_plan"


def test_a_report_without_a_target_is_admitted_only_on_a_namespace_wide_add_item() -> None:
    """Fails when an `add` item in a user's scope, or a plan with no `add` item that
    lists the report, publishes a report with no target, or the publishing item is not
    the first namespace-wide `add` that lists it."""
    report = _report(target_kind="", target_key="", agent="-")
    wide = _add("wide", "pricing/refund", agent="cli")
    wide["resolves"] = ["r1"]
    late = _add("late", "pricing/late", agent="cli")
    late["resolves"] = ["r1"]
    assert rules.publishing_item(report, [_revises(resolves=["r1"]), wide, late]) is wide
    for scope in ({"user_id": "u1"}, {"session_id": "s1"}):
        own = _add("own", "pricing/refund", agent="cli", **scope)
        own["resolves"] = ["r1"]
        assert rules.publishing_item(report, [own]) is None
        assert rules.publishing_item(report, [own, late]) is late
    # A revise that lists it publishes no row the report can name, and neither does an
    # `add` that does not list it.
    assert rules.publishing_item(report, [_revises(resolves=["r1"])]) is None
    assert rules.publishing_item(report, [_add("silent", "pricing/refund", agent="cli")]) is None


def test_a_report_on_a_procedure_is_admitted_on_its_procedure_item() -> None:
    """Fails when the `procedure` item that revises the reported procedure does not
    publish its report, or one on another agent's procedure does."""
    report = _report(target_key="procedure_refund")
    steps = _procedure("steps")
    assert rules.publishing_item(report, [_revises(), steps]) is steps
    assert rules.publishing_item(report, [_procedure("steps", agent="other")]) is None
    assert rules.publishing_item(report, [_procedure("steps", user_id="u1")]) is None


def test_a_plan_naming_eleven_reports_is_refused() -> None:
    """Fails when a plan whose items name more than ten distinct reports passes, or one
    that names ten, some of them twice, is refused."""
    ids = [f"r{n}" for n in range(11)]
    ten = [_item("a", resolves=ids[:6]), {**_add("b", "k"), "resolves": ids[4:10]}]
    rules.check_items(ten, 50)
    assert rules.named_reports(ten) == ids[:10]
    eleven = [ten[0], {**ten[1], "resolves": ids[5:11]}]
    with pytest.raises(CorrectionRefused, match="at most 10 reports") as refused:
        rules.check_items(eleven, 50)
    assert refused.value.reason == "too_many_reports"


def test_applied_needs_every_report_line_settled() -> None:
    """Fails when a plan whose report line is `open`, or whose report has no line yet,
    reads `applied`, when a `dismissed` or `resolved` line keeps the plan open, or when
    an item's new outcome drops a line that names it."""
    order = ["a", "b"]
    done = [rules.outcome(n, rules.ITEM_APPLIED, memory_id=MEMORY_ID, version=9) for n in order]
    assert rules.plan_state_after(2, done, []) == ("applied", 2)
    assert rules.plan_state_after(2, done, ["r1", "r2"]) == ("partly_applied", 2)
    resolved = rules.report_line("r1", rules.REPORT_RESOLVED, resolution_revision="9")
    stays = rules.report_line("r2", rules.REPORT_OPEN, reason="item_refused", item="b")
    held = rules.with_lines(done, [resolved, stays])
    assert rules.item_outcomes(held) == done and rules.report_lines(held) == [resolved, stays]
    assert rules.plan_state_after(2, held, ["r1", "r2"]) == ("partly_applied", 2)
    assert resolved == {
        "report_id": "r1",
        "state": "resolved",
        "resolution_revision": "9",
        "reason": "",
        "item": "",
    }
    dismissed = rules.report_line("r2", rules.REPORT_DISMISSED)
    settled = rules.with_lines(held, [resolved, dismissed])
    assert rules.plan_state_after(2, settled, ["r1", "r2"]) == ("applied", 2)
    assert rules.report_lines(settled) == [resolved, dismissed]
    # An item's outcome replaces that item's outcome and keeps every line, also one
    # that names the item.
    again = rules.with_outcome(held, rules.outcome("b", rules.ITEM_REFUSED, code="X"), order)
    assert rules.report_lines(again) == [resolved, stays]
    assert [o["state"] for o in rules.item_outcomes(again)] == ["applied", "refused"]
    assert rules.applied_names(again) == {"a"}
    assert rules.plan_state_after(2, again, ["r1", "r2"]) == ("partly_applied", 1)
    # With no item applied the plan awaits review, whatever its lines say.
    none = rules.with_lines([], [stays])
    assert rules.plan_state_after(2, none, ["r2"]) == ("awaiting_review", 0)


def test_a_report_line_follows_the_items_and_the_revision_under_test() -> None:
    """Fails when a report whose listing item is not applied is not held open on the
    first such item, when a revision under test or a replaced graph does not hold its
    report open, or when a refusal without a reason code keeps its words."""
    items = [_item("a", resolves=["r1"]), {**_add("b", "k"), "resolves": ["r1", "r2"]}]
    applied = [rules.outcome("a", rules.ITEM_APPLIED, memory_id=MEMORY_ID, version=9)]
    assert rules.named_reports(items) == ["r1", "r2"]
    assert rules.unapplied(["a", "b"], applied) == "b"
    assert rules.unapplied(["a"], applied) == ""
    assert rules.listing(items, "r2") == ["b"] and rules.listing(items, "r1") == ["a", "b"]
    assert rules.revision_reason("d1", "d1", under_test=True) == "under_test"
    assert rules.revision_reason("d1", "d1", under_test=False) == ""
    assert rules.revision_reason("d2", "d1", under_test=False) == "revision_replaced"
    assert rules.revision_reason(None, "d1", under_test=False) == "revision_replaced"
    assert rules.resolve_refusal(422, "VALIDATION_FAILED", "awaits_promotion") == (
        "awaits_promotion"
    )
    for status, code, reason in (
        (422, "VALIDATION_FAILED", ""),
        (409, "PRECONDITION_FAILED", "state"),
        (503, "OVERLOADED", ""),
        (422, "BLACKLISTED", "consent"),
    ):
        assert rules.resolve_refusal(status, code, reason) == "resolve_failed"


def test_a_repeated_plan_is_the_stored_one_only_when_nothing_differs() -> None:
    asked = [_item("a", supports=["report:r1"]), _add("b", "pricing/new")]
    stored = [_stored(asked[0], _reference()), _stored(asked[1])]
    cited = [[("kb", "handbook", 3), ("kb", "handbook", 3)], []]
    assert rules.same_plan(stored, asked, cited)
    assert not rules.same_plan(stored, asked, [[("kb", "handbook", 4)], []])
    assert not rules.same_plan(stored, asked, [[], []])
    assert not rules.same_plan(stored, asked[:1], cited[:1])
    for field, value in (("value", "other"), ("supports", []), ("item", "a2")):
        assert not rules.same_plan(stored, [{**asked[0], field: value}, asked[1]], cited)
    # The plan stores the version the server read: a repeat that names a later copy of
    # the same content is the same plan, and one that names other content is not.
    copied = {**asked[0], "target": {**asked[0]["target"], "version": 8}}
    assert rules.same_plan(stored, [copied, asked[1]], cited)
    moved = {**asked[0], "target": {**asked[0]["target"], "content_sha256": "c" * 64}}
    assert not rules.same_plan(stored, [moved, asked[1]], cited)


def test_readers_and_named_references() -> None:
    assert rules.readers({"user_id": "-", "session_id": "-"}) == "namespace"
    assert rules.readers({"user_id": "u1", "session_id": "-"}) == "user"
    assert rules.readers({"user_id": "-", "session_id": "s1"}) == "user"
    item = _item(supports=["document:docs/a.md@3", "report:r1"], conflicting=["run:r2"])
    assert rules.named_refs([item]) == ["document:docs/a.md", "report:r1", "run:r2"]
    assert rules.report_ids(item["supports"]) == ["r1"]


def test_stored_references_are_read_as_untrusted_text() -> None:
    """Fails when a stored item of another shape yields a reference the quote check
    would be sent."""
    assert rules.references({"citations": [_reference()]}, "kb") == [_reference()]
    for held in (None, [], "x", [{"kind": "document"}], [_reference(recheck=["1:2:zz"])]):
        assert rules.references({"citations": held}, "kb") == []
    assert rules.references({}, "kb") == []


def test_references_at_the_row_bound_with_addresses_outside_ascii_are_read_whole() -> None:
    """Fails when an item whose references the plan stored is read with none: the
    bound is held on the stored text, never on another encoding of it."""
    held = [_reference(key="\u6587" * 120 + str(n), version=n + 1) for n in range(24)]
    item = _stored(_item(), *held)
    stored = json.dumps(held, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    # Within 5% of the bound as stored, and past it with spaces and ASCII escapes.
    assert (
        0.95 * citation_pointer.MAX_STORED_BYTES
        < len(stored.encode())
        <= (citation_pointer.MAX_STORED_BYTES)
    )
    assert len(json.dumps(held)) > citation_pointer.MAX_STORED_BYTES
    (kept,) = rules.stored_items(rules.canonical([item]))
    assert rules.references(kept, "kb") == held


def test_a_refused_read_stops_the_others() -> None:
    """Fails when a read that raised leaves another one running after `each` answered."""
    stopped: list[str] = []

    async def refused() -> None:
        raise ValueError("refused")

    async def slow() -> None:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            stopped.append("slow")
            raise

    async def scenario() -> None:
        with pytest.raises(ValueError, match="refused"):
            await plans.each([slow, refused, slow])
        # Before the loop closes, which would cancel what is left.
        assert stopped == ["slow", "slow"]

    asyncio.run(scenario())


def test_a_target_version_is_a_number_or_its_decimal_text() -> None:
    """Fails when a caller whose numbers round above 2^53 cannot name the version as
    text, or when the served target's version is anything but an integer."""
    version = 1765190000123456789
    assert CorrectionPlanTarget(version=str(version)).version == version
    assert CorrectionPlanTarget(version=version).version == version
    for bad in ("1.5", "-1", "\u0661", str(2**64), -1):
        with pytest.raises(pydantic.ValidationError):
            CorrectionPlanTarget(version=bad)
    sent = CorrectionPlanTarget.model_json_schema()["properties"]["version"]
    assert {kind["type"] for kind in sent["anyOf"]} == {"integer", "string"}
    served = CorrectionPlanItemServed.model_json_schema()["$defs"]["CorrectionPlanTargetServed"]
    assert served["properties"]["version"]["type"] == "integer"
    assert "version_text" in served["properties"]


def test_a_resolves_entry_is_held_to_a_report_ids_length() -> None:
    item = {"item": "a", "action": "add", "target": {"memory_key": "k"}, "value": "v"}
    CorrectionPlanItem(**item, resolves=["r" * MAX_REPORT_ID_CHARS])
    with pytest.raises(pydantic.ValidationError):
        CorrectionPlanItem(**item, resolves=["r" * (MAX_REPORT_ID_CHARS + 1)])


def test_every_op_that_answers_a_correction_prices_the_plan_it_serves() -> None:
    """Fails when an op whose answer holds a correction, which is served with its plan
    and that plan's quote check, declares no budget for the shape that check notes."""
    serving = [op for op in ALL_OPERATIONS if "correction" in op.output_model.model_fields]
    assert sorted(op.name.rsplit(".", 1)[1] for op in serving) == [
        "apply",
        "cancel",
        "checkpoint",
        "close",
        "get",
        "open",
    ]
    for op in serving:
        assert set(op.shape_budgets_p99_ms) == {plans.PLAN_SHAPE}, op.name
        assert op.shape_budgets_p99_ms[plans.PLAN_SHAPE] > op.budget_p99_ms, op.name


def test_a_passage_is_cut_at_word_boundaries_and_its_span_selects_the_quote() -> None:
    """Fails when a span does not select the quoted words, the passage starts or ends
    inside a word, or it reaches further than the bound either side."""
    words = " ".join(f"word{n:04d}" for n in range(200))
    text = compared_text(f"{words} The plan costs twelve dollars a month. {words}")
    quote = "plan costs twelve dollars"
    [(token, _)] = locate_each(text, [quote])
    shown, [[start, end]] = passage(text, token)
    assert shown[start:end] == quote
    assert start <= PASSAGE_AROUND and len(shown) - end <= PASSAGE_AROUND
    assert shown.startswith("word") and shown[-1].isdigit() and len(shown.split()[0]) == 8
    assert shown in text and len(shown) > len(quote) + PASSAGE_AROUND
    # A short text is its own passage, and a quote at an end has no context there.
    brief = compared_text("The plan costs twelve dollars a month.")
    [(whole, _)] = locate_each(brief, ["The plan costs twelve"])
    assert passage(brief, whole) == (brief, [[0, 21]])
    # One word longer than the bound either side leaves the quote alone.
    solid = compared_text("x" * 600 + " the quoted words here " + "y" * 600)
    [(mid, _)] = locate_each(solid, ["the quoted words here"])
    assert passage(solid, mid) == ("the quoted words here", [[0, 21]])


def test_the_stale_rule_names_each_reason() -> None:
    """Fails when a moved target, a taken key or a changed source does not make an item
    stale with its own reason, or when a citation the reviewer cannot read does."""
    revise = _stored(_item())
    at = _row()
    assert rules.stale_reason(revise, at, [("found", "")]) == ""
    for head in (None, _row(content_sha256="c" * 64)):
        assert rules.stale_reason(revise, head, []) == "target_changed"
    add = _stored(_add("refund", "pricing/refund"))
    assert rules.stale_reason(add, None, []) == ""
    assert rules.stale_reason(add, at, []) == "key_holds_row"
    for reason in ("superseded", "missing", "too_large"):
        assert rules.citation_blocks("unchecked", reason) == ("stale", reason)
        assert rules.stale_reason(revise, at, [("found", ""), ("unchecked", reason)]) == reason
    missed = "not_in_cited_revision"
    assert rules.stale_reason(revise, at, [(missed, "")]) == missed
    # The target is judged first; a check that read nothing is no changed source.
    assert rules.stale_reason(revise, None, [("unchecked", "superseded")]) == "target_changed"
    assert rules.citation_blocks("found", "") == ("", "")
    assert rules.citation_blocks("unchecked", "over_budget") == ("over_budget", "")
    for reason in ("unreadable", "revision_not_recorded", "kind_not_checked", ""):
        assert rules.citation_blocks("unchecked", reason) == ("unreadable", "")
        assert rules.stale_reason(revise, at, [("unchecked", reason)]) == ""
    # A redacted item holds no text to publish.
    assert rules.stale_reason({**revise, "value": None}, at, []) == "target_changed"


def test_a_copy_of_the_same_content_keeps_a_revise_and_a_change_the_plan_judged_moves_it() -> None:
    """Fails when a `revise` reads as moved because its row was stored again with the
    content it had: an entity pass, a touch, a pin and a verification move the row's
    version alone, and the item's write is conditioned on the content hash. Fails too
    when a row that holds other content, is another row or another type, left the
    statuses readers are served or became `high` since the plan was written does not
    read as moved: the submission judged each of those."""
    revise = _stored(_item())
    assert revise["target"]["version"] == 7
    for later in (_row(version=8), _row(version=8, status="conflicted")):
        assert rules.moved_target(revise, later) == ""
    for change in (
        {"content_sha256": "c" * 64},
        {"memory_id": "22222222-2222-4222-8222-222222222222"},
        {"memory_type": "episodic"},
        {"status": "superseded"},
        {"status": "duplicate"},
        {"status": "proposed"},
        {"status": "rejected"},
        {"sensitivity": "high"},
    ):
        assert rules.moved_target(revise, _row(version=8, **change)) == "target_changed", change
    assert rules.moved_target(revise, None) == "target_changed"


def test_the_plan_state_follows_the_outcomes() -> None:
    """Fails when all, some or no applied items do not read `applied`,
    `partly_applied` and `awaiting_review`, or a stale item does not end the plan."""
    order = ["a", "b", "c"]
    done = [rules.outcome(n, rules.ITEM_APPLIED, memory_id=MEMORY_ID, version=9) for n in order]
    refused = rules.outcome("b", rules.ITEM_REFUSED, code="BLACKLISTED")
    assert rules.plan_state_after(3, done, []) == ("applied", 3)
    some = rules.with_outcome(done, refused, order)
    assert [o["item"] for o in some] == order
    assert rules.plan_state_after(3, some, []) == ("partly_applied", 2)
    assert rules.plan_state_after(3, [refused], []) == ("awaiting_review", 0)
    assert rules.plan_state_after(3, [], []) == ("awaiting_review", 0)
    stale = rules.outcome("c", rules.ITEM_STALE, reason="target_changed")
    assert rules.plan_state_after(3, rules.with_outcome(some, stale, order), []) == ("stale", 1)
    # A repeat that publishes the refused item replaces its outcome in place.
    again = rules.with_outcome(some, done[1], order)
    assert again == done and rules.applied_names(again) == set(order)
    assert refused == {
        "item": "b",
        "state": "refused",
        "memory_id": "",
        "version": 0,
        "content_sha256": "",
        "code": "BLACKLISTED",
        "reason": "",
    }


def test_a_redacted_item_keeps_its_place_and_loses_its_value() -> None:
    """Fails when blanking one item changes another, or leaves the value."""
    plan = rules.canonical([_stored(_item()), _stored(_add("refund", "pricing/refund"))])
    blank = rules.stored_items(rules.without_value(plan, "price"))
    assert (blank[0]["value"], blank[0]["redacted"]) == (None, True)
    assert blank[1] == rules.stored_items(plan)[1]
    assert rules.item_named(plan, "refund") == blank[1] and rules.item_named(plan, "x") is None


def test_only_a_version_that_keeps_the_text_carries_the_correction_trace() -> None:
    """Fails when a copy, a restored row or a revision with another text keeps the trace
    of an accepted plan: its redaction would then blank the plan's item."""
    from server.memory.domain import delete_marks

    trace = delete_marks.correction_trace("c1", "price")
    assert delete_marks.correction_of(trace) == ("c1", "price")
    assert delete_marks.carried_trace(trace) == trace
    assert delete_marks.copied_trace(trace) == ""
    assert delete_marks.copied_trace("session:42") == "session:42"
    with pytest.raises(ValueError, match="correction:"):
        delete_marks.caller_trace(trace)


@pytest.mark.parametrize(
    ("read", "answer"),
    [
        ({"r1": "bo", "r2": "cy"}, ""),
        ({"r1": "ann", "r2": "cy"}, "filer"),
        # The report that is gone may be the reviewer's own.
        ({"r2": "cy"}, "filer"),
        ({}, "filer"),
    ],
)
def test_an_item_resting_on_a_report_that_cannot_be_read_has_no_independent_reviewer(
    read: dict[str, str], answer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when the filer of a report that is gone accepts a plan because the item's
    other report names someone else."""
    from server.identity.app.reviewers import Reviewer
    from server.knowledge.app import corrections, report_refs

    async def readable(*_: Any, **__: Any) -> dict[str, dict[str, Any]]:
        return {ident: {"reporter": reporter} for ident, reporter in read.items()}

    monkeypatch.setattr(report_refs, "readable_reports", readable)
    item = _stored(_item(supports=["report:r1", "report:r2"]))
    row = {"org": "acme", "namespace": "kb", "opened_by": "human:host"}
    row["plan"] = rules.canonical([item])
    assert (
        asyncio.run(corrections.not_independent(row, Reviewer(frozenset({"ann"})), "ann")) == answer
    )
    # The single user has no second person to be independent of.
    you = Reviewer(frozenset({"you"}), single_user=True)
    assert asyncio.run(corrections.not_independent(row, you, None)) == ""


def _served(**changed: Any) -> SimpleNamespace:
    """The row `_item` names as a read by id or by key answers it: found in `ns`,
    served, a later version than the item's, holding the item's content."""
    read = {"found": True, "namespace": "ns", "version": 8, "value": "x", **_row()}
    return SimpleNamespace(**{**read, **changed})


def _held(trace: str, value: Any) -> Any:
    """The row a point read finds under the target, holding `value` with `trace`."""
    from server.core.hashing import served_content_sha256
    from server.memory.app.handlers import ReadableRow

    return ReadableRow(8, served_content_sha256(value), "-", "-", "-", "active", False, trace)


@pytest.mark.parametrize(
    ("trace", "moved"),
    [("correction:c1:price", False), ("session:42", True), (None, True)],
)
def test_a_revise_target_that_holds_the_plans_own_write_has_not_moved(
    monkeypatch: pytest.MonkeyPatch, trace: str | None, moved: bool
) -> None:
    """Fails when the plan read serves `target_changed` for the row an interrupted
    accept of this plan wrote: the page then warns that accepting publishes nothing,
    while the accept's resume read records that row as published and publishes the
    rest. A row another writer left holding other content has moved."""
    from server.core.hashing import served_content_sha256

    stored = _stored(_item("price"))
    value = stored["value"]
    row = {"org": "o", "namespace": "ns", "correction_id": "c1"}

    async def by_id(_: Any, *, in_namespace: str) -> SimpleNamespace:
        assert in_namespace == "ns"  # the plan's namespace: a restored one holds the id too
        return _served(content_sha256=served_content_sha256(value), value=value)

    async def readable(org: str, namespace: str, memory_id: str) -> Any:
        assert (org, namespace, memory_id) == ("o", "ns", MEMORY_ID)
        return None if trace is None else _held(trace, value)

    monkeypatch.setattr("server.memory.app.handlers.handle_memory_get_by_id", by_id)
    monkeypatch.setattr("server.memory.app.handlers.readable_by_id", readable)
    current, changed = asyncio.run(plans._existing(row, stored))
    assert changed is moved
    assert current == {"value": value, "version": 8, "content_sha256": served_content_sha256(value)}


@pytest.mark.parametrize(
    ("trace", "moved"),
    [("correction:c1:a", False), ("session:42", True), (None, False)],
)
def test_an_add_target_that_holds_the_plans_own_write_has_not_moved(
    monkeypatch: pytest.MonkeyPatch, trace: str | None, moved: bool
) -> None:
    """Fails when the key an interrupted accept of this plan wrote reads as taken by
    another writer. An empty key has not moved; one another writer holds has."""
    stored = _stored(_add("a", "pricing/new"))

    async def readable(key: Any, *, exact: bool = False) -> Any:
        assert exact and key.memory_key == "pricing/new"
        return None if trace is None else _held(trace, stored["value"])

    monkeypatch.setattr("server.memory.app.handlers.readable_version", readable)
    row = {"org": "o", "namespace": "ns", "correction_id": "c1"}
    assert asyncio.run(plans._existing(row, stored)) == (None, moved)


@pytest.mark.parametrize("proposed", [True, False])
def test_a_procedure_that_serves_the_items_graph_has_not_moved(
    monkeypatch: pytest.MonkeyPatch, proposed: bool
) -> None:
    """Fails when a procedure revised to the item's own graph reads as moved: the
    accept counts it as the item's, whoever revised it."""
    stored = _stored(_procedure("steps"))
    graph = plans.proposed_graph(stored) if proposed else _graph("Ask", "Refund", "Log")
    held = {"graph": pydantic.TypeAdapter(Any).dump_python(graph), "steps": [], "revision": 2}

    async def served(_: Any) -> SimpleNamespace:
        return SimpleNamespace(
            found=True,
            agent="cli",
            user_id="-",
            session_id="-",
            memory_type=rules.PROCEDURE_TYPE,
            value=held,
        )

    monkeypatch.setattr("server.memory.app.handlers.handle_memory_get", served)
    row = {"org": "o", "namespace": "ns", "correction_id": "c1"}
    _, changed = asyncio.run(plans._existing(row, stored))
    assert changed is not proposed


@pytest.mark.parametrize(("version", "redacted", "moved"), [(7, False, False), (8, True, True)])
def test_a_revise_target_is_read_again_only_when_it_moved_and_the_item_holds_a_value(
    monkeypatch: pytest.MonkeyPatch, version: int, redacted: bool, moved: bool
) -> None:
    """Fails when the plan read pays a second read for a row still at the item's
    version, or for a redacted item, which holds no value to match a write by."""
    stored = {**_stored(_item("price")), **({"value": None} if redacted else {})}

    async def by_id(_: Any, **_named: Any) -> SimpleNamespace:
        return _served(version=version)

    async def readable(*_: Any) -> Any:
        raise AssertionError("read again")

    monkeypatch.setattr("server.memory.app.handlers.handle_memory_get_by_id", by_id)
    monkeypatch.setattr("server.memory.app.handlers.readable_by_id", readable)
    row = {"org": "o", "namespace": "ns", "correction_id": "c1"}
    assert asyncio.run(plans._existing(row, stored))[1] is moved


@pytest.mark.parametrize(
    ("served", "status", "moved"),
    [
        ({}, "active", False),
        ({}, "conflicted", False),
        ({}, "superseded", True),
        ({}, "duplicate", True),
        ({"content_sha256": "c" * 64}, "active", True),
        ({"memory_type": "episodic"}, "active", True),
        ({"sensitivity": "high"}, "active", True),
    ],
)
def test_a_revise_target_stored_again_with_its_content_has_not_moved(
    monkeypatch: pytest.MonkeyPatch, served: dict[str, Any], status: str, moved: bool
) -> None:
    """Fails when the plan read serves `target_changed` for a row a background pass
    stored again with the content it had, at a later version than the item's: the page
    then warns of a change no one made, and the accept publishes the item. Fails too
    when a row that holds other content, is of another type, is `high` or left the
    statuses readers are served reads as unchanged: the accept stores the plan stale."""
    from server.memory.app.handlers import ReadableRow

    stored = _stored(_item("price"))
    now = _served(**served)

    async def by_id(_: Any, **_named: Any) -> SimpleNamespace:
        return now

    async def readable(*_: Any) -> Any:
        return ReadableRow(8, now.content_sha256, "-", "-", "-", status, False, "session:42")

    monkeypatch.setattr("server.memory.app.handlers.handle_memory_get_by_id", by_id)
    monkeypatch.setattr("server.memory.app.handlers.readable_by_id", readable)
    row = {"org": "o", "namespace": "ns", "correction_id": "c1"}
    assert asyncio.run(plans._existing(row, stored))[1] is moved


def test_the_plan_read_takes_only_the_status_of_a_revise_target_from_its_second_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when the plan read judges a `revise` target by fields of two reads: a row
    rewritten between them is then judged by a hash that `existing` does not serve."""
    from server.memory.app.handlers import ReadableRow

    stored = _stored(_item("price"))

    async def by_id(_: Any, **_named: Any) -> SimpleNamespace:
        return _served()

    async def readable(*_: Any) -> Any:
        return ReadableRow(9, "c" * 64, "-", "-", "-", "active", False, "session:42")

    monkeypatch.setattr("server.memory.app.handlers.handle_memory_get_by_id", by_id)
    monkeypatch.setattr("server.memory.app.handlers.readable_by_id", readable)
    row = {"org": "o", "namespace": "ns", "correction_id": "c1"}
    current, moved = asyncio.run(plans._existing(row, stored))
    assert current is not None
    assert (current["content_sha256"], moved) == (SHA, False)


def test_an_accept_publishes_over_a_copy_of_the_row_and_goes_stale_on_other_content() -> None:
    """Fails when the accept's recheck stores a plan `stale` because a background pass
    stored the row again with the content it had, or when it lets an item through
    whose row holds other content than the plan was written against."""
    from server.knowledge.app import corrections_apply

    item = _stored(_item())
    assert corrections_apply._judged([(item, _served())], {"price": []}) == []
    for change in ({"content_sha256": "c" * 64}, {"status": "superseded"}):
        (stale,) = corrections_apply._judged([(item, _served(**change))], {"price": []})
        assert (stale["item"], stale["state"], stale["reason"]) == (
            "price",
            "stale",
            "target_changed",
        )


def test_a_close_holds_a_revise_to_the_rows_content_and_stores_the_version_it_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when a close that names the version its author read is refused because
    the row was stored again with the same content since, when the plan stores another
    version than the one the server read, or when a row that holds other content, or
    that readers are not served, is admitted."""
    from server.core.errors import PreconditionFailedError
    from server.core.hashing import served_content_sha256

    text = "The plan is $10."
    head = {"value": text, "version": 8, "status": "active", "requires_review": False}
    head |= {"agent": "-", "user_id": "-", "session_id": "-", "sensitivity": ""}
    head |= {"memory_key": "pricing/plan", "memory_type": "semantic"}
    changed: dict[str, Any] = {}

    async def by_id(org: str, namespace: str, memory_id: str) -> SimpleNamespace:
        assert (org, namespace, memory_id) == ("o", "ns", MEMORY_ID)
        return SimpleNamespace(**{**head, **changed})

    monkeypatch.setattr("server.memory.app.handlers.live_row_by_id", by_id)
    item = _item()
    item["target"]["content_sha256"] = served_content_sha256(text)
    row = {"org": "o", "namespace": "ns"}
    target, read = asyncio.run(plans._target(row, item))
    assert (item["target"]["version"], read.version) == (7, 8)
    assert (target["version"], target["content_sha256"]) == (8, served_content_sha256(text))
    for change, reason in (
        ({"value": "The plan is $11."}, "target_changed"),
        ({"status": "superseded"}, "target_not_served"),
        ({"status": "duplicate"}, "target_not_served"),
        ({"status": "proposed", "requires_review": True}, "target_not_served"),
        ({"status": "rejected"}, "target_not_served"),
    ):
        changed.clear()
        changed.update(change)
        with pytest.raises(PreconditionFailedError) as refused:
            asyncio.run(plans._target(row, item))
        assert refused.value.extra["reason"] == reason, change


@pytest.mark.parametrize(
    ("held", "named"),
    [({"revision": 2}, {"revision": 2}), ({"revision": "two of them"}, {}), ({}, {})],
    ids=["integer", "text", "none"],
)
def test_a_rejected_topology_is_refused_and_names_its_revision_only_as_an_integer(
    monkeypatch: pytest.MonkeyPatch, held: dict[str, Any], named: dict[str, int]
) -> None:
    """Fails when a `procedure` item that proposes a topology the procedure's evaluation
    rejected is admitted, or when the refusal names, in its message or its `revision`
    field, anything but the integer the row holds as the rejected revision: text a row
    holds there is in neither, and a row that holds none names none."""
    from server.memory.domain.procedure_graph import graph_digest

    item = _procedure("steps", value=_graph("Ask", "Refund", "Log"))
    rejected = {"digest": graph_digest(plans.proposed_graph(item)), **held}
    value = {"graph": _graph("Check", "Refund"), "steps": ["Check", "Refund"], "revision": 3}
    head = SimpleNamespace(found=True, agent="cli", user_id="-", session_id="-", sensitivity="")
    head.memory_type, head.value = rules.PROCEDURE_TYPE, {**value, "rejected": [rejected]}
    item["target"]["graph_digest"] = plans.serving_digest(head)

    async def served(_: Any) -> SimpleNamespace:
        return head

    monkeypatch.setattr("server.memory.app.handlers.handle_memory_get", served)
    with pytest.raises(ValidationError) as refused:
        asyncio.run(plans._target({"org": "o", "namespace": "ns"}, item))
    detail = refused.value.to_detail()
    at = " at revision 2" if named else ""
    assert detail == {
        "code": "VALIDATION_FAILED",
        "message": f"item 'steps': this topology was rejected{at}",
        "reason": "rejected_topology",
        "item": "steps",
        **named,
    }
