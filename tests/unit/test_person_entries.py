"""Who reads a row whose label names a person (`label_scope.entry_admitted`, the statement
`_admitted_sql` renders, and the person, bot and audience `namespace_labels` reads for a
request): `user:<P>` is P's alone, with no audience or the audience `user:<P>`; its bot
form `user:<P>/<bot>` is P's too, and that bot's under the audience exactly `user:<P>`."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from server.auth import aliases, authz, context, namespace_labels, reach
from server.auth.bot_flags import BotFlags
from server.auth.jwt import AuthorizationClaims
from server.auth.namespace_labels import NamespaceLabelFacts, ShadowSet, ShadowSets, _OrgState
from server.core import label_scope
from server.core.label_scope import AdmitContext, LabelScope
from server.settings import settings

ORG = "acme"
P1, P1_X, P1_Y = "user:p1", "user:p1/sa:x", "user:p1/sa:y"
KEPT = label_scope.KEPT_SUFFIX


def _ctx(reader: str = "", bot: str = "", audience: str = "", *allowed: str) -> AdmitContext:
    return AdmitContext(frozenset(allowed), reader=reader, bot=bot, audience=audience)


@pytest.mark.parametrize(
    ("ctx", "held"),
    [
        pytest.param(_ctx("p1"), {P1, P1_X, P1_Y}, id="the person read as, no audience"),
        pytest.param(_ctx("p1", audience=P1), {P1, P1_X, P1_Y}, id="the person for themself"),
        pytest.param(_ctx("p1", "sa:x"), {P1, P1_X, P1_Y}, id="a delegation for the person"),
        pytest.param(_ctx("p2", "sa:x", P1), set(), id="a delegation for another person under P1"),
        pytest.param(_ctx("p1", audience="group:g"), set(), id="the person for a group"),
        pytest.param(_ctx("p2"), set(), id="another person"),
        pytest.param(_ctx("", "sa:x", P1), {P1_X}, id="bot x for the person"),
        pytest.param(_ctx("", "sa:x"), set(), id="bot x without an audience"),
        pytest.param(_ctx("", "sa:x", "group:g"), set(), id="bot x for a group"),
        pytest.param(_ctx("", "sa:y", "user:p2"), set(), id="bot y for another person"),
        pytest.param(_ctx("", "", "", P1, P1_X), set(), id="reach alone"),
    ],
)
def test_who_holds_a_person_entry(ctx: AdmitContext, held: set[str]) -> None:
    entries = {P1, P1_X, P1_Y, "user:p10", "user:p10/sa:x"}
    assert {e for e in entries if label_scope.entry_admitted(e, ctx)} == held
    # A kept entry is held exactly as the entry it extends.
    kept = {e + KEPT for e in entries}
    assert {e for e in kept if label_scope.entry_admitted(e, ctx)} == {e + KEPT for e in held}


def test_a_set_with_a_person_needs_every_namespace_too() -> None:
    assert label_scope.set_admitted(["r1#0", P1], _ctx("p1", "", "", "r1#0"))
    assert not label_scope.set_admitted(["r1#0", P1], _ctx("p1"))
    assert not label_scope.set_admitted(["r1#0", P1], _ctx("", "", "", "r1#0"))


def _scope(ids: tuple[int, ...], admit: AdmitContext, **kw: Any) -> LabelScope:
    return LabelScope(targets=("c",), shadows={"c~derived": ids}, org=ORG, admit=admit, **kw)


def test_past_the_bound_the_subquery_admits_a_person_as_the_request_does() -> None:
    ids = tuple(range(1, 1_002))
    params: dict[str, Any] = {}
    sql = label_scope.namespaces_sql(_scope(ids, _ctx("p1", "", "", "r1#0")), params)
    assert (params["ls_l0_a"], params["ls_l0_a_pe"], params["ls_l0_a_pp"]) == (
        ["r1#0"],
        [P1, P1 + KEPT],
        "user:p1/",
    )
    assert (
        "arrayAll(e -> has({ls_l0_a:Array(String)}, e) OR has({ls_l0_a_pe:Array(String)}, e)"
        " OR ({ls_l0_a_pp:String} != '' AND startsWith(e, {ls_l0_a_pp:String})),"
        " input_namespaces)"
    ) in sql
    params = {}
    label_scope.namespaces_sql(_scope(ids, _ctx("", "sa:x", P1)), params)
    assert (params["ls_l0_a_pe"], params["ls_l0_a_pp"]) == ([P1_X, P1_X + KEPT], "")
    params = {}
    label_scope.namespaces_sql(_scope(ids, _ctx("p2", "sa:x", P1)), params)
    assert (params["ls_l0_a_pe"], params["ls_l0_a_pp"]) == ([], "")


def test_a_capped_shadow_notes_the_person_entries_the_request_holds() -> None:
    capped = frozenset({"c~derived"})
    person = _scope((), _ctx("p1", "", "", "r1#0"), capped=capped)
    assert label_scope.sql_admitted(person) == {"c~derived": frozenset({"r1#0", P1})}
    bot = _scope((), _ctx("", "sa:x", P1), capped=capped)
    assert label_scope.sql_admitted(bot) == {"c~derived": frozenset({P1_X})}


def test_readers_of_the_same_namespaces_key_their_answers_apart() -> None:
    keys = {_scope((1,), c).cache_key for c in (_ctx("p1"), _ctx("p2"), _ctx("", "sa:x", P1))}
    assert len(keys) == 3


# --- whom a request reads as -----------------------------------------------------------


def _auth(**kw: Any) -> AuthorizationClaims:
    base: dict[str, Any] = {
        "subject": "P1@example.com",
        "org": ORG,
        "namespaces": ("c",),
        "roles": (),
        "is_service_account": False,
    }
    return AuthorizationClaims(**(base | kw))


@pytest.fixture
def signed_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(type(settings), "auth_actually_required", lambda self: True)

    async def canonical_subject(org: str, subject: str, **_: Any) -> str:
        return {"p1@example.com": "P1"}.get(subject.lower(), subject)

    monkeypatch.setattr(aliases, "canonical_subject", canonical_subject)
    monkeypatch.setattr(namespace_labels, "_bot_of", lambda auth: auth.act or "")


@pytest.mark.usefixtures("signed_in")
@pytest.mark.parametrize(
    ("auth", "reader", "bot"),
    [
        pytest.param(_auth(session_id="s1"), "p1", "", id="a sign-in"),
        pytest.param(
            _auth(
                subject="sa:p1-agent",
                is_service_account=True,
                creator="P1@example.com",
                reads_as_creator=True,
            ),
            "p1",
            "",
            id="a personal token",
        ),
        pytest.param(_auth(act="sa:x"), "p1", "sa:x", id="a delegation"),
        pytest.param(
            _auth(impersonated_by="sa:gw", bot_flags=BotFlags(acting_for="strict")),
            "p1",
            "",
            id="a strict caller",
        ),
        pytest.param(_auth(impersonated_by="sa:gw"), "", "", id="an attribution caller"),
        pytest.param(_auth(subject="sa:x", is_service_account=True), "", "", id="a bot"),
    ],
)
async def test_the_person_a_request_reads_as(
    auth: AuthorizationClaims, reader: str, bot: str
) -> None:
    bound = SimpleNamespace(audience=reach.Audience("user", "P2"))
    assert await namespace_labels._person_context(ORG, auth, bound) == (reader, bot, "user:p2")
    assert (await namespace_labels._person_context(ORG, auth, None))[2] == ""


async def test_a_readers_address_is_read_from_the_directory_once_per_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read: list[str] = []

    async def canonical_subject(org: str, subject: str, **_: Any) -> str:
        read.append(subject)
        return "P1"

    monkeypatch.setattr(aliases, "canonical_subject", canonical_subject)
    auth = _auth(session_id="s1")
    for _ in range(2):  # each request binds its principal
        context.set_current_auth(None)
        for _ in range(3):  # one read of each target set's shadows
            assert (await namespace_labels._person_context(ORG, auth, None))[0] == "p1"
    assert read == ["P1@example.com"] * 2


# --- the loader -----------------------------------------------------------------------


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> Any:
    sets = {
        "c~derived": ShadowSets(
            (ShadowSet(21, (P1,)), ShadowSet(22, (P1_X,)), ShadowSet(23, ("r1#0", P1)))
        ),
    }
    w = SimpleNamespace(auth=None, reads={"r1"}, bot="", uncounted=False)

    async def shadow_sets(org: str, shadows: Any) -> dict[str, ShadowSets]:
        return {s: sets.get(s, ShadowSets()) for s in shadows}

    async def row_reach(org: str, name: str, role: Any = None) -> bool:
        return name in w.reads

    async def state(org: str) -> _OrgState:
        return _OrgState(settings={}, labelled=frozenset())

    async def facts(org: str, names: Any) -> dict[str, NamespaceLabelFacts]:
        return {n: NamespaceLabelFacts() for n in names}

    async def person_context(org: str, auth: Any, bound: Any) -> tuple[str, str, str]:
        return auth.reader, w.bot, bound.audience.wire() if bound is not None else ""

    monkeypatch.setattr(namespace_labels, "shadow_sets", shadow_sets)
    monkeypatch.setattr(authz, "row_reach", row_reach)
    monkeypatch.setattr(namespace_labels, "_state", state)
    monkeypatch.setattr(namespace_labels, "facts", facts)
    monkeypatch.setattr(namespace_labels, "_person_context", person_context)
    monkeypatch.setattr("server.auth.context.current_auth", lambda: w.auth)
    return w


async def _read(w: Any, reader: str, audience: str = "", bot: str = "") -> LabelScope:
    w.auth, w.bot = SimpleNamespace(reader=reader), bot
    if not audience:
        return await namespace_labels._with_shadows(ORG, LabelScope(targets=("c",)))
    kind, _, name = audience.partition(":")
    sent = reach.Audience(kind, name=name, sent=audience)  # type: ignore[arg-type]
    with reach.bound(reach.Reach(org=ORG, audience=sent)):
        scope = await namespace_labels._with_shadows(ORG, LabelScope(targets=("c",)))
        w.uncounted = scope.uncounted
    return scope


async def test_a_person_reads_the_rows_labelled_for_them(world: Any) -> None:
    assert (await _read(world, "p1")).shadows == {"c~derived": (21, 22, 23)}
    world.reads = set()
    assert (await _read(world, "p1")).shadows == {"c~derived": (21, 22)}
    assert (await _read(world, "p2")).shadows == {}


async def test_a_bot_reads_its_own_form_for_that_person_alone(world: Any) -> None:
    assert (await _read(world, "", P1, bot="sa:x")).shadows == {"c~derived": (22,)}
    assert not world.uncounted
    assert (await _read(world, "", "", bot="sa:x")).shadows == {}
    assert (await _read(world, "", "user:p2", bot="sa:x")).shadows == {}


async def test_a_person_reading_for_a_group_leaves_out_their_own_rows(world: Any) -> None:
    assert (await _read(world, "p1", "group:g")).shadows == {}
    assert world.uncounted
    assert (await _read(world, "p2", "group:g")).shadows == {}
    assert not world.uncounted
