"""Which shadow rows a request reads (`label_scope`, `namespace_labels._with_shadows`): a
label set is readable when the request holds every entry of it at the namespace's current
incarnation, its rows are served under the target's name, and a scope that cannot read
the sets serves none of them."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from server.auth import authz, namespace_labels, reach
from server.auth.namespace_labels import NamespaceLabelFacts, ShadowSet, ShadowSets, _OrgState
from server.core import label_scope
from server.core.label_scope import AdmitContext, LabelScope
from server.knowledge.app import coverage_tally
from server.memory.api.models_crud import MemorySetOutput

ORG = "acme"
R1, R12 = 11, 12  # the ids of the sets {r1} and {r1, r2}


def _ctx(*entries: str) -> AdmitContext:
    return AdmitContext(frozenset(entries))


# --- admission ------------------------------------------------------------------------


def test_a_set_is_readable_only_with_every_entry_at_its_incarnation() -> None:
    assert label_scope.set_admitted(["r1#0"], _ctx("r1#0"))
    assert not label_scope.set_admitted(["r1#0"], _ctx())
    assert not label_scope.set_admitted(["r1#0", "r2#0"], _ctx("r1#0"))
    assert label_scope.set_admitted(["r1#0", "r2#0"], _ctx("r1#0", "r2#0"))
    # A namespace erased since holds a new incarnation: the old entry is held by nobody.
    assert not label_scope.set_admitted(["r1#0"], _ctx("r1#1"))


def test_reach_alone_holds_no_person_entry() -> None:
    person = "user:ana@example.com/notes"
    assert not label_scope.entry_admitted(person, _ctx(person))


# --- statements -----------------------------------------------------------------------


def _scope(ids: tuple[int, ...], **kw: Any) -> LabelScope:
    return LabelScope(
        targets=("c",),
        shadows={"c~derived": ids},
        org=ORG,
        admit=_ctx("r1#0"),
        **kw,
    )


def test_a_readable_shadow_is_read_inside_its_targets_group() -> None:
    params: dict[str, Any] = {}
    sql = label_scope.namespaces_sql(_scope((R1,)), params)
    assert sql == (
        "(namespace = {ls_t0:String}"
        " OR (namespace = {ls_s0:String} AND label_set_id IN {ls_l0:Array(UInt64)}))"
    )
    assert (params["ls_t0"], params["ls_s0"], params["ls_l0"]) == ("c", "c~derived", [R1])
    keys: dict[str, Any] = {}
    assert label_scope.key_sql(_scope((R1,)), keys) == "namespace IN {lk_n:Array(String)}"
    assert keys["lk_n"] == ["c", "c~derived"]


@pytest.mark.parametrize(("count", "bound"), [(1_000, True), (1_001, False)])
def test_past_the_bound_a_shadow_reads_its_sets_in_a_subquery(count: int, bound: bool) -> None:
    ids = tuple(range(1, count + 1))
    params: dict[str, Any] = {}
    sql = label_scope.namespaces_sql(_scope(ids), params)
    assert ("ls_l0" in params) is bound
    assert ("loom.label_sets" in sql) is not bound
    if not bound:
        assert params["ls_l0_a"] == ["r1#0"] and params["ls_l0_org"] == ORG
        assert all(not isinstance(v, list) or len(v) < 1_000 for v in params.values())
    # Postgres takes one array parameter of any length.
    args: list[Any] = []
    label_scope.pg_namespaces(_scope(ids), label_scope.binder(args))
    assert list(ids) in args


def test_a_capped_shadow_reads_its_sets_in_a_subquery_whatever_its_ids() -> None:
    for ids in ((R1,), ()):
        params: dict[str, Any] = {}
        sql = label_scope.namespaces_sql(_scope(ids, capped=frozenset({"c~derived"})), params)
        assert "loom.label_sets" in sql and "ls_l0" not in params
        assert params["ls_l0_a"] == ["r1#0"]


def test_without_sets_in_clickhouse_a_term_binds_the_ids_it_holds() -> None:
    # Under the Postgres authority the loader leaves `admit` out: no statement reads the
    # sets, so a term binds the ids past the bound and a capped shadow serves only those.
    ids = tuple(range(1, 1_002))
    params: dict[str, Any] = {}
    scope = replace(_scope(ids), admit=None)
    assert "loom.label_sets" not in label_scope.namespaces_sql(scope, params)
    assert params["ls_l0"] == list(ids)
    capped = replace(_scope(()), admit=None, capped=frozenset({"c~derived"}))
    assert label_scope.namespaces_sql(capped, {}) == "(namespace = {ls_t0:String})"


@pytest.mark.parametrize(
    ("row", "kept"),
    [
        ({"namespace": "c"}, True),
        ({"namespace": "c~derived", "label_set_id": R1}, True),
        ({"namespace": "c~derived", "label_set_id": R12}, False),
        ({"namespace": "d~derived", "label_set_id": R1}, False),
    ],
)
def test_a_fetched_row_is_kept_as_the_statement_keeps_it(row: dict[str, Any], kept: bool) -> None:
    assert label_scope.admits(row, _scope((R1,))) is kept


def test_a_scope_without_shadows_reads_the_namespace_alone() -> None:
    scope = label_scope.without_shadows(_scope((R1,), capped=frozenset({"c~derived"})))
    assert scope.shadows == {} and scope.capped == frozenset()
    params: dict[str, Any] = {}
    assert label_scope.namespaces_sql(scope, params) == "(namespace = {ls_t0:String})"


def test_a_write_is_judged_beside_the_rows_of_its_own_readers() -> None:
    read = _scope((R1, R12), capped=frozenset({"c~derived"}))
    # An unlabelled write: the target's rows alone.
    assert label_scope.beside_write(read, 0) == label_scope.without_shadows(read)
    # A labelled one: those and its own set's shadow rows, never a wider or narrower set's.
    own = label_scope.beside_write(read, R1)
    assert own.shadows == {"c~derived": (R1,)} and own.capped == frozenset()
    assert label_scope.reads_shadows(own, ["c"]) == ["c~derived"]
    # A set the request does not read: no shadow row.
    assert label_scope.beside_write(read, 99).shadows == {}
    plain = LabelScope(targets=("c",))
    assert label_scope.beside_write(plain, 0) is plain


def test_a_capped_shadow_is_read_by_any_statement_that_judges_sets_in_sql() -> None:
    capped = _scope((), capped=frozenset({"c~derived"}))
    assert label_scope.reads_shadows(capped, ["c"]) == ["c~derived"]
    assert label_scope.sql_admitted(capped) == {"c~derived": frozenset({"r1#0"})}
    # Without `admit` no statement judges a set in SQL: the capped shadow serves its ids.
    assert label_scope.sql_admitted(replace(capped, admit=None)) == {}
    assert label_scope.reads_shadows(replace(capped, admit=None), ["c"]) == []


def test_the_served_shadows_include_the_capped_ones() -> None:
    from server.core import request_work

    with request_work.collect_served() as served:
        request_work.note_admitted({"a~derived": (R1,)}, {"c~derived": {"r1#0"}})
    assert served.admitted == {"a~derived": {R1}, "c~derived": set()}
    assert served.capped == {"c~derived": {"r1#0"}}


# --- presentation ---------------------------------------------------------------------


def test_a_reply_names_the_target_wherever_it_names_the_shadow() -> None:
    answer = {
        "hits": [{"namespace": "c~derived", "ref": "memory:c~derived/k1"}],
        "text": "From c~derived. See knowledge:c~derived/a.md, not abc~derived.",
        "by_namespace": {"c": 2, "c~derived": 3},
        "names": ("c~derived",),
    }
    shown = label_scope.present_answer(answer, {"c~derived"})
    assert shown == {
        "hits": [{"namespace": "c", "ref": "memory:c/k1"}],
        "text": "From c. See knowledge:c/a.md, not abc~derived.",
        "by_namespace": {"c": 5},
        "names": ("c",),
    }
    assert answer["hits"][0]["namespace"] == "c~derived"  # the stored row is not touched


def test_a_rows_stored_text_is_sent_as_its_writer_wrote_it() -> None:
    hit = {
        "namespace": "c~derived",
        "value": "moved from c~derived",
        "content": "see memory:c~derived/k1",
        "title": "c~derived notes",
        "description": "about c~derived",
        "content_excerpt": "moved from c~derived (#k1)",
        "excerpt": "moved from c~derived",
        "span": "see memory:c~derived/k1",
        "section": "Notes > c~derived",
    }
    shown = label_scope.present_answer({"results": [hit]}, ["c~derived"])
    assert shown == {"results": [{**hit, "namespace": "c"}]}

    class Hit(BaseModel):
        namespace: str
        value: str

    shown_hit = label_scope.present_answer(
        Hit(namespace="c~derived", value="c~derived"), ["c~derived"]
    )
    assert (shown_hit.namespace, shown_hit.value) == ("c", "c~derived")


def test_a_structured_value_is_sent_as_its_writer_wrote_it() -> None:
    """A memory's value may be any JSON: a mapping or a list that names the shadow, in a
    text or as a key, reads as stored, so a client that writes it back under
    `if_match_sha256` stores the same value."""
    value = {"from": "c~derived", "c~derived": ["memory:c~derived/k1", {"in": "c~derived"}]}
    answer = {
        "namespace": "c~derived",
        "value": value,
        "results": [{"namespace": "c~derived", "value": [value]}],
    }
    assert label_scope.present_answer(answer, ["c~derived"]) == {
        "namespace": "c",
        "value": value,
        "results": [{"namespace": "c", "value": [value]}],
    }


def test_a_key_or_uri_that_spells_the_shadow_is_sent_as_its_writer_chose_it() -> None:
    """Only a namespace is presented: a key, URI, path or tag its writer chose, in its own
    field or inside a reference, reads as stored, so a follow-up call with it finds the
    row."""
    hit = {
        "namespace": "c~derived",
        "memory_key": "notes/c~derived",
        "source_uri": "s3://b/c~derived/a.md",
        "section_path": ["c~derived"],
        "tags": ["c~derived", "team"],
        "ref": "memory:c~derived/notes/c~derived",
        "citation": "knowledge:c~derived/s3://b/c~derived/a.md",
        "hint": "the key notes/c~derived holds a newer version in c~derived",
    }
    shown = label_scope.present_answer({"hits": [hit]}, ["c~derived"])
    assert shown == {
        "hits": [
            {
                **hit,
                "namespace": "c",
                "ref": "memory:c/notes/c~derived",
                "citation": "knowledge:c/s3://b/c~derived/a.md",
                "hint": "the key notes/c~derived holds a newer version in c",
            }
        ]
    }


def test_values_a_target_and_its_shadow_both_hold_are_merged() -> None:
    answer = {
        "counts": {"c": 2, "c~derived": 3},
        "flags": {"c": False, "c~derived": True},
        "hits": {"c": ["a"], "c~derived": ("b",)},
        "nested": {"c": {"facts": 1, "kinds": ["x"]}, "c~derived": {"facts": 2, "kinds": ["y"]}},
        "same": {"c": "ok", "c~derived": "ok"},
    }
    assert label_scope.present_answer(answer, ["c~derived"]) == {
        "counts": {"c": 5},
        "flags": {"c": True},
        "hits": {"c": ["a", "b"]},
        "nested": {"c": {"facts": 3, "kinds": ["x", "y"]}},
        "same": {"c": "ok"},
    }


_EARLY, _LATE = datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 2, 1, tzinfo=UTC)


@pytest.mark.parametrize(
    ("a", "b", "kept"),
    [("ok", "late", "ok"), (1.5, 2.5, 1.5), (1, True, 1), (None, 1, 1), (_EARLY, _LATE, _EARLY)],
)
def test_values_that_do_not_merge_keep_the_targets(a: Any, b: Any, kept: Any) -> None:
    for by_ns in ({"c": a, "c~derived": b}, {"c~derived": b, "c": a}):
        shown = label_scope.present_answer({"by_ns": by_ns}, ["c~derived"])
        assert shown == {"by_ns": {"c": kept}}


def test_a_per_namespace_entry_with_times_merges_its_counts_and_keeps_the_targets_times() -> None:
    entry = {"rows": 2, "last_write_at": _EARLY}
    shown = label_scope.present_answer(
        {"namespaces": {"c~derived": {"rows": 3, "last_write_at": _LATE}, "c": entry}},
        ["c~derived"],
    )
    assert shown == {"namespaces": {"c": {"rows": 5, "last_write_at": _EARLY}}}


def test_a_model_is_copied_only_where_it_changes() -> None:
    out = MemorySetOutput(version=1, namespace="c~derived", memory_key="k")
    shown = label_scope.present_answer(out, ["c~derived"])
    assert (shown.namespace, out.namespace) == ("c", "c~derived")
    kept = MemorySetOutput(version=1, namespace="c", memory_key="k")
    assert label_scope.present_answer(kept, ["c~derived"]) is kept
    assert label_scope.present_answer(out, []) is out


# --- the loader -----------------------------------------------------------------------


async def test_a_read_past_the_cap_caps_the_shadow_it_stopped_in_and_those_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        {
            "namespace": ns,
            "label_set_id": i,
            "input_namespaces": [f"r{i}#0"],
            "item_set_id": 0,
            "item_count": 0,
        }
        for ns, i in (("a~derived", 1), ("b~derived", 2), ("b~derived", 3), ("b~derived", 4))
    ]
    reads: list[list[str]] = []

    async def read_sets(org: str, shadows: list[str]) -> list[Any]:
        reads.append(shadows)
        return [r for r in rows if r["namespace"] in shadows]

    monkeypatch.setattr(namespace_labels, "SETS_READ_MAX", 3)
    monkeypatch.setattr(namespace_labels, "_read_sets", read_sets)
    namespace_labels._shadow_sets.clear()
    wanted = ["a~derived", "b~derived", "c~derived"]
    got = await namespace_labels.shadow_sets(ORG, wanted)
    assert got["a~derived"] == ShadowSets((ShadowSet(1, ("r1#0",)),))
    assert got["b~derived"] == ShadowSets(
        (ShadowSet(2, ("r2#0",)), ShadowSet(3, ("r3#0",))), capped=True
    )
    assert got["c~derived"] == ShadowSets(capped=True)
    # The shadows kept answer from this process; the one the read never reached is read.
    again = await namespace_labels.shadow_sets(ORG, wanted)
    assert again == {**got, "c~derived": ShadowSets()} and reads[-1] == ["c~derived"]
    namespace_labels._shadow_sets.clear()


class _Sets:
    def __init__(self, held: dict[str, Any]) -> None:
        self.held, self.asked, self.fail = held, [], False

    async def __call__(self, org: str, shadows: Any) -> dict[str, ShadowSets]:
        self.asked.append(list(shadows))
        if self.fail:
            raise RuntimeError("replica down")
        return {s: self.held.get(s, ShadowSets()) for s in shadows}


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> Any:
    sets = _Sets(
        {"c~derived": ShadowSets((ShadowSet(R1, ("r1#0",)), ShadowSet(R12, ("r1#0", "r2#0"))))}
    )
    # `audience_reads`: what a narrowed audience reads, None for none.
    w = SimpleNamespace(sets=sets, reads={"r1"}, audience_reads=None)

    async def row_reach(org: str, name: str, role: Any = None) -> bool | None:
        # The gate's answer: the caller's own reach, then a narrowed audience's.
        return name in w.reads and (w.audience_reads is None or name in w.audience_reads)

    async def state(org: str) -> _OrgState:
        return _OrgState(settings={}, labelled=frozenset())

    async def facts(org: str, names: Any) -> dict[str, NamespaceLabelFacts]:
        return {n: NamespaceLabelFacts() for n in names}

    monkeypatch.setattr(namespace_labels, "shadow_sets", sets)
    monkeypatch.setattr(authz, "row_reach", row_reach)
    monkeypatch.setattr(namespace_labels, "_state", state)
    monkeypatch.setattr(namespace_labels, "facts", facts)
    return w


async def test_the_sets_of_every_entry_the_caller_reads_are_let_in(world: Any) -> None:
    scope = await namespace_labels._with_shadows(ORG, LabelScope(targets=("c",)))
    assert scope.shadows == {"c~derived": (R1,)} and scope.capped == frozenset()
    assert scope.allowed == frozenset({"r1#0"}) and scope.admit == _ctx("r1#0")
    assert not scope.shadows_unread
    world.reads = {"r1", "r2"}
    scope = await namespace_labels._with_shadows(ORG, LabelScope(targets=("c",)))
    assert scope.shadows == {"c~derived": (R1, R12)}


async def test_under_an_audience_a_set_needs_every_entry_the_audience_reads(
    world: Any,
) -> None:
    world.reads, world.audience_reads = {"r1", "r2"}, {"r1"}
    scope = await namespace_labels._with_shadows(ORG, LabelScope(targets=("c",)))
    assert scope.shadows == {"c~derived": (R1,)} and scope.admit == _ctx("r1#0")


async def test_a_label_namespace_the_audience_cuts_marks_the_answer_partial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Admission asks the gate itself: a namespace the caller reads and the audience does
    not is held by no request, and is noted as the audience's cut, which the coverage of
    a search reads as partial for the audience. No read counts the labelled rows it costs,
    so a scope whose sets name it says so (`uncounted`), and a leg that counts what the
    audience cost it reads partial too."""
    import server.code.domain.index.repos as repos
    from server.auth.jwt import AuthInfo
    from server.identity.app import namespace_classification
    from server.settings import settings

    async def no_grant(org: str, ns: str, subject: str) -> None:
        return None

    async def not_restricted(org: str, ns: str) -> bool:
        return False

    async def audience_reads(org: str, audience: reach.Audience) -> frozenset[str]:
        return frozenset({"c", "r1"})

    async def state(org: str) -> _OrgState:
        return _OrgState(settings={}, labelled=frozenset())

    async def facts(org: str, names: Any) -> dict[str, NamespaceLabelFacts]:
        return {n: NamespaceLabelFacts() for n in names}

    auth = AuthInfo(
        subject="sa:reader",
        org=ORG,
        namespaces=("c", "r1", "r2"),
        roles=(),
        is_service_account=True,
        ns_roles=tuple((ns, "viewer") for ns in ("c", "r1", "r2")),
    )
    monkeypatch.setattr(type(settings), "auth_actually_required", lambda self: True)
    monkeypatch.setattr(repos, "config_entry", lambda org, ns: None)
    monkeypatch.setattr(authz, "_lookup_grant", no_grant)
    monkeypatch.setattr(authz, "may_be_restricted", not_restricted)
    monkeypatch.setitem(namespace_classification._closed, ORG, frozenset())
    monkeypatch.setattr(reach, "_namespaces", audience_reads)
    monkeypatch.setattr(namespace_labels, "_state", state)
    monkeypatch.setattr(namespace_labels, "facts", facts)
    monkeypatch.setattr("server.auth.context.current_auth", lambda: auth)
    whole = (_ctx("r1#0", "r2#0"), False)
    assert await namespace_labels._admission(ORG, {"r1", "r2"}) == whole
    group = reach.Audience("group", name="g", sent="group:g")
    sets = _Sets({"c~derived": ShadowSets((ShadowSet(R1, ("r1#0",)),))})
    monkeypatch.setattr(namespace_labels, "shadow_sets", sets)
    with reach.bound(reach.Reach(org=ORG, audience=group)):
        assert await namespace_labels._admission(ORG, {"r1"}) == (_ctx("r1#0"), False)
        scope = await namespace_labels._with_shadows(ORG, LabelScope(targets=("c",)))
        assert scope.shadows == {"c~derived": (R1,)} and not scope.uncounted
        # The audience's cut is a verified answer: the scope stays whole.
        assert await namespace_labels._admission(ORG, {"r1", "r2"}) == (_ctx("r1#0"), False)
        assert reach.audience_cut() and reach.withheld_namespaces() == {"r2"}
        sets.held["c~derived"] = ShadowSets((ShadowSet(R12, ("r1#0", "r2#0")),))
        scope = await namespace_labels._with_shadows(ORG, LabelScope(targets=("c",)))
        assert scope.shadows == {} and scope.uncounted and not scope.shadows_unread


async def test_each_read_that_takes_a_scope_the_audience_cut_marks_its_own_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when the mark is the request's or a repeat the memo answers skips it: each
    leg of an answer counts what the audience withheld from its own reads, so it reads
    partial for the labelled rows the audience cut only when its own read took the scope,
    whichever leg built it first."""
    built: list[tuple[str, ...] | None] = []

    async def plain(auth: Any, org: str, targets: Any, removals: Any) -> LabelScope:
        return LabelScope(targets=targets)

    async def no_removals(org: str) -> tuple[()]:
        return ()

    async def with_shadows(org: str, scope: LabelScope) -> LabelScope:
        built.append(scope.targets)
        return replace(scope, uncounted=scope.targets == ("c",))

    auth = SimpleNamespace()
    monkeypatch.setattr(namespace_labels, "_scope", plain)
    monkeypatch.setattr(namespace_labels, "_removals", no_removals)
    monkeypatch.setattr(namespace_labels, "_with_shadows", with_shadows)
    monkeypatch.setattr("server.auth.context.current_auth", lambda: auth)
    namespace_labels.scope_memo.set(None)
    with coverage_tally.collect() as answer:
        with coverage_tally.collect() as first:
            await namespace_labels.request_scope(ORG, ("c",))
        with coverage_tally.collect() as again:
            await namespace_labels.request_scope(ORG, ("c",))
        with coverage_tally.collect() as other:
            await namespace_labels.request_scope(ORG, ("d",))
    assert built == [("c",), ("d",)]
    assert first.audience_uncounted and again.audience_uncounted
    assert not other.audience_uncounted and not answer.audience_uncounted


async def test_admission_keeps_no_handler_check_and_asks_a_bounded_few_at_once(
    world: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The checks that admit label sets decide which rows a read shows, not a namespace
    the call acts on: a repeat of the call is not held to every namespace a set of the
    shadow names. They run a bounded few at a time."""
    from server.core import request_work

    running, peak = 0, 0

    async def row_reach(org: str, name: str, role: Any = None) -> bool:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0)
        authz.note_admitted(auth, org, name, authz.Role.VIEWER)
        running -= 1
        return True

    auth = SimpleNamespace(org=ORG)
    monkeypatch.setattr(authz, "row_reach", row_reach)
    monkeypatch.setattr("server.auth.context.current_auth", lambda: auth)
    names = {f"r{i}" for i in range(40)}
    with request_work.bind(request_work.RequestWork()), request_work.handler_checks_noted():
        admit, _ = await namespace_labels._admission(ORG, names)
        authz.note_admitted(auth, ORG, "c", authz.Role.VIEWER)  # the handler's own check
        assert request_work.handler_checks() == {(ORG, "c"): ("VIEWER", int(authz.Role.VIEWER))}
    assert admit == _ctx(*(f"{n}#0" for n in names))
    assert peak == namespace_labels._GATE_CHECKS_AT_ONCE


async def test_a_request_asks_the_gate_once_per_label_namespace(
    world: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scopes of one request over different targets name some label namespaces alike:
    the gate is asked about each once, and its answer holds for the rest of the request."""
    asked: list[str] = []

    async def row_reach(org: str, name: str, role: Any = None) -> bool:
        asked.append(name)
        return name == "r1"

    monkeypatch.setattr(authz, "row_reach", row_reach)
    token = namespace_labels.reach_memo.set({})
    try:
        assert await namespace_labels._admission(ORG, {"r1", "r2"}) == (_ctx("r1#0"), False)
        assert await namespace_labels._admission(ORG, {"r1", "r3"}) == (_ctx("r1#0"), False)
    finally:
        namespace_labels.reach_memo.reset(token)
    assert sorted(asked) == ["r1", "r2", "r3"]
    # Outside a request nothing is kept.
    await namespace_labels._admission(ORG, {"r1"})
    assert asked.count("r1") == 2


async def test_a_capped_shadow_is_named_and_postgres_binds_its_ids(
    world: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.sets.held["c~derived"] = ShadowSets((ShadowSet(R1, ("r1#0",)),), capped=True)
    scope = await namespace_labels._with_shadows(ORG, LabelScope(targets=("c",)))
    assert scope.capped == frozenset({"c~derived"}) and scope.admit == _ctx("r1#0")
    monkeypatch.setattr(namespace_labels.pg, "enabled", lambda: True)
    scope = await namespace_labels._with_shadows(ORG, LabelScope(targets=("c",)))
    assert scope.admit is None and scope.shadows == {"c~derived": (R1,)}


async def test_unread_sets_serve_no_shadow_and_keep_the_removal_part(world: Any) -> None:
    """A read under a scope whose sets could not be read renders the condition it rendered
    before the scope said so, and keys a cache alike: only a caller that keeps the
    readable sets (an erasure's plan) reads `shadows_unread`."""
    world.sets.fail = True
    held = LabelScope(targets=("c",), unheld={"c": ("e1#0",)})
    scope = await namespace_labels._with_shadows(ORG, held)
    assert scope == replace(held, shadows_unread=True) and scope.shadows == {}
    read: dict[str, Any] = {}
    before: dict[str, Any] = {}
    assert label_scope.namespaces_sql(scope, read) == label_scope.namespaces_sql(held, before)
    assert read == before and scope.cache_key == held.cache_key


async def test_an_org_wide_or_reserved_scope_reads_no_set(world: Any) -> None:
    for targets in (None, ("acl-0123456789abcdef01234567",)):
        scope = LabelScope(targets=targets)
        assert await namespace_labels._with_shadows(ORG, scope) is scope
    assert world.sets.asked == []


async def test_an_unverifiable_reach_holds_nothing(world: Any, monkeypatch: Any) -> None:
    async def unverified(org: str, name: str, role: Any = None) -> None:
        return None

    noted: list[bool] = []
    monkeypatch.setattr(authz, "row_reach", unverified)
    monkeypatch.setattr(
        "server.auth.fail_closed.note_answered_unverified", lambda: noted.append(True)
    )
    scope = await namespace_labels._with_shadows(ORG, LabelScope(targets=("c",)))
    assert scope.shadows == {} and noted and scope.shadows_unread


async def test_a_reach_unverified_earlier_in_the_request_leaves_the_scope_unread(
    world: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate is asked once a request: a later scope naming a namespace whose answer
    could not be verified is not whole either, though it asks the gate nothing."""
    asked: list[str] = []

    async def row_reach(org: str, name: str, role: Any = None) -> bool | None:
        asked.append(name)
        return None if name == "r2" else name == "r1"

    monkeypatch.setattr(authz, "row_reach", row_reach)
    token = namespace_labels.reach_memo.set({})
    try:
        assert await namespace_labels._admission(ORG, {"r2"}) == (_ctx(), True)
        scope = await namespace_labels._with_shadows(ORG, LabelScope(targets=("c",)))
    finally:
        namespace_labels.reach_memo.reset(token)
    assert asked == ["r2", "r1"]
    assert scope.shadows == {"c~derived": (R1,)} and scope.shadows_unread


@pytest.mark.parametrize(
    ("scope", "ordered"),
    [
        (LabelScope(targets=("c",)), False),
        (_scope((R1,)), True),
        # A capped shadow with no set loaded is still read, by its SQL term.
        (_scope((), capped=frozenset({"c~derived"})), True),
    ],
)
async def test_a_keyed_read_and_a_bulk_read_pick_one_row_of_a_key_in_both_names(
    monkeypatch: pytest.MonkeyPatch, scope: LabelScope, ordered: bool
) -> None:
    """A key the target and a shadow the request reads both hold: memory.get and
    memory.bulk_get each answer one row, picked by the same order (a served row before a
    retired or proposed one, then the newest), as the Postgres authority picks it."""
    from server.identity.domain.read_scope import WHOLE_NAMESPACE
    from server.memory.store import reads

    sent: list[str] = []

    async def lookup(ch: Any, sql: str, params: Any, **kw: Any) -> None:
        sent.append(sql)

    async def current(org: str, targets: Any) -> LabelScope:
        return scope

    monkeypatch.setattr(reads.pg, "enabled", lambda: False)
    monkeypatch.setattr(reads, "_point_lookup", lookup)
    monkeypatch.setattr(label_scope, "scope", current)
    identity = reads.Identity(org=ORG, namespace="c", agent="a", user_id="-", session_id="-")
    await reads.get_by_key(identity, "k", scope=WHOLE_NAMESPACE, ch=object())  # type: ignore[arg-type]
    located, _ = reads._keys_locate(
        identity,
        ["k"],
        label=scope,
        scope=WHOLE_NAMESPACE,
        strong=False,
        exclude_high_sensitivity=False,
        columns="memory_key",
    )
    assert (f"ORDER BY {reads.WILDCARD_KEY_ORDER}" in sent[0]) is ordered
    one_per_key = f"ORDER BY memory_key ASC, {reads.WILDCARD_KEY_ORDER} LIMIT 1 BY memory_key"
    assert (one_per_key in located) is ordered
