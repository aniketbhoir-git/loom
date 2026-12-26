"""A `github` source's boards through the source ops: an add or update past
`knowledge_boards_per_source_max` is refused, one that sets boards or board rules waits
for every build that reads them and needs the installation's organization projects read,
an update answers and audits the boards it added and removed, and inspect answers each
selected board, `pending` before its first listing, and the proposals while the source has
rules, to a caller shown the source's details alone; a stored source's probe checks its
rules as an add does, a check and a scheduled probe answer a lost projects read as a
refused credential, and a removal retracts the source's links and empties its board
state. Over the in-memory registry of the source ops' tests and the GitHub API of
`tests.unit.github_issues_fake`; every repository and board is made up here.

A defect these fail on: a source past the bound stored, boards stored while an older build
runs, boards stored or audited for an installation that cannot read them, an update whose
answer or audit row misses a board it changed, a board answered that no item selects, a
board's title or field names answered to a caller not shown the source's details, a
stored source's rules left unchecked by its probe, a lost projects read that a check or a
scheduled probe answers as an error of Loom's own, and a removed source's board links or
board state left behind."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import pydantic
import pytest

from server.core.errors import AuthInsufficientError, OverloadedError
from server.knowledge.api.models_sources import (
    KnowledgeSourceCheckInput,
    KnowledgeSourceInspectInput,
    KnowledgeSourceKindOptions,
    KnowledgeSourceRemoveInput,
)
from server.knowledge.app import item_links_write, scheduled_probes, source_gates, source_probes
from server.knowledge.app import sources as app
from server.knowledge.domain import sources as domain
from server.knowledge.store import source_boards
from server.observability import audit
from server.operations.base import Role
from server.settings import settings
from tests.unit.github_issues_fake import FakeGitHub
from tests.unit.test_knowledge_source_github import (
    API,
    WEB,
    _add,
    _refusal,
    _repo,
    _stored,
    _update,
)
from tests.unit.test_knowledge_source_github import hub as hub  # the fixture
from tests.unit.test_knowledge_source_github import key as key  # the fixture
from tests.unit.test_knowledge_source_slack import _World
from tests.unit.test_knowledge_source_slack import world as world  # the fixture
from tests.unit.test_knowledge_sources import NS, ORG
from tests.unit.test_knowledge_sources import fake as fake  # the fixture

PROJECTS = {"organization_projects": "read"}
RULES = {"board_rules": ["Roadmap *"]}


@pytest.fixture
def boards(hub: FakeGitHub, world: _World) -> FakeGitHub:
    """An installation that reads the owners' boards, on a fleet that runs the gate."""
    hub.permissions |= PROJECTS
    world.fleet["runs"] = domain.GITHUB_BOARDS_MIGRATION
    return hub


@pytest.fixture
def audits(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The event of each audit row a handler writes itself. An op's own row is written
    only once its handler answered (`server.transport.post_rows`), so a refusal has none."""
    events: list[str] = []

    async def emit(event_type: str, **_: Any) -> str:
        events.append(event_type)
        return ""

    monkeypatch.setattr(audit, "emit", emit)
    monkeypatch.setattr(audit, "emit_strict", emit)
    return events


def test_the_gate_names_boards_and_board_rules() -> None:
    plain, chosen = [_repo(API)], [_repo(API, boards=[7])]
    assert source_gates.gate_of("github", plain, {}, {}) == domain.GITHUB_SOURCE_MIGRATION
    assert source_gates.gate_of("github", chosen, {}, {}) == domain.GITHUB_BOARDS_MIGRATION
    assert source_gates.gate_of("github", plain, RULES, {}) == domain.GITHUB_BOARDS_MIGRATION
    # Any sent option waits for its own gate, a clearing one too.
    assert source_gates.gate_of("github", plain, {"board_rules": []}, {}) == (
        domain.GITHUB_BOARDS_MIGRATION
    )


def test_a_repository_item_stores_its_boards_sorted_once() -> None:
    [item] = domain.parse_items("github", [_repo(API, boards=[10, 7, 7])])
    assert item["boards"] == [7, 10]
    [item] = domain.parse_items("github", [_repo(API, boards=[])])
    assert "boards" not in item
    for bad in ([0], [2**31], ["7"], [True], 7):
        with pytest.raises(Exception, match="boards"):
            domain.parse_items("github", [_repo(API, boards=bad)])


def test_the_rules_option_is_bounded_on_the_wire() -> None:
    KnowledgeSourceKindOptions(board_rules=["r"] * 20)
    for bad in (["r"] * 21, ["x" * 101], [""]):
        with pytest.raises(pydantic.ValidationError):
            KnowledgeSourceKindOptions(board_rules=bad)


def test_more_boards_than_the_bound_are_refused(
    world: _World, boards: FakeGitHub, key: tuple[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "knowledge_boards_per_source_max", 50)
    items = [_repo(API, boards=list(range(1, 52)))]
    refused = _refusal(app.handle_knowledge_source_add(_add(key, items=items)))
    assert (refused["code"], refused["selected"], refused["limit"]) == ("BOARDS_MAX", 51, 50)
    assert "knowledge_boards_per_source_max is 50" in refused["message"]
    assert world.store.rows == {} and boards.requests == []
    # A source over a bound lowered since may keep or drop boards, or swap one for
    # another, but never select more.
    asyncio.run(app.handle_knowledge_source_add(_add(key, items=[_repo(API, boards=[1, 2, 3])])))
    monkeypatch.setattr(settings, "knowledge_boards_per_source_max", 1)
    asyncio.run(app.handle_knowledge_source_update(_update(add_items=[_repo(API, boards=[1, 2])])))
    refused = _refusal(
        app.handle_knowledge_source_update(_update(add_items=[_repo(API, boards=[1, 2, 4])]))
    )
    assert refused["code"] == "BOARDS_MAX"
    assert _stored(world).items[0]["boards"] == [1, 2]


@pytest.mark.parametrize("sent", ["boards", "rules"])
def test_boards_wait_for_every_build_that_reads_them(
    world: _World, boards: FakeGitHub, key: tuple[str, Any], sent: str
) -> None:
    body: dict[str, Any] = (
        {"items": [_repo(API, boards=[7])]} if sent == "boards" else {"kind_options": RULES}
    )
    world.fleet.update(ready=False, runs=domain.GITHUB_BOARDS_MIGRATION - 1)
    with pytest.raises(OverloadedError) as refused:
        asyncio.run(app.handle_knowledge_source_add(_add(key, **body)))
    assert refused.value.extra["reason"] == "rollout_incomplete"
    assert refused.value.extra["retry_after_s"] == 30
    assert world.store.rows == {}
    # A dry run stores nothing, so it waits for no build.
    asyncio.run(app.handle_knowledge_source_add(_add(key, dry_run=True, **body)))
    world.fleet["runs"] = domain.GITHUB_BOARDS_MIGRATION
    asyncio.run(app.handle_knowledge_source_add(_add(key, **body)))
    assert (ORG, NS, "issues") in world.store.rows


@pytest.mark.parametrize("sent", ["boards", "rules"])
def test_boards_need_the_installations_projects_read(
    world: _World, boards: FakeGitHub, key: tuple[str, Any], audits: list[str], sent: str
) -> None:
    body: dict[str, Any] = (
        {"items": [_repo(API, boards=[7])]} if sent == "boards" else {"kind_options": RULES}
    )
    del boards.permissions["organization_projects"]
    refused = _refusal(app.handle_knowledge_source_add(_add(key, **body)))
    assert (refused["code"], refused["reason"], refused["permissions"]) == (
        "BAD_CONFIG",
        "permission_missing",
        ["organization_projects:read"],
    )
    assert refused["checks"][-1]["name"] == "permissions"
    assert world.store.rows == {} and audits == []
    # A projects write is refused as every permission beyond read is.
    boards.permissions["organization_projects"] = "write"
    refused = _refusal(app.handle_knowledge_source_add(_add(key, **body)))
    assert (refused["reason"], refused["permissions"]) == (
        "permission_refused",
        ["organization_projects:write"],
    )


def test_an_update_that_sets_rules_checks_the_permission_and_probes_no_item(
    world: _World, boards: FakeGitHub, key: tuple[str, Any], audits: list[str]
) -> None:
    asyncio.run(app.handle_knowledge_source_add(_add(key)))
    del boards.permissions["organization_projects"]
    audits.clear()
    refused = _refusal(app.handle_knowledge_source_update(_update(kind_options=RULES)))
    assert refused["reason"] == "permission_missing"
    assert "board_rules" not in _stored(world).kind_options and audits == []
    boards.permissions |= PROJECTS
    boards.requests.clear()
    asyncio.run(app.handle_knowledge_source_update(_update(kind_options=RULES)))
    assert _stored(world).kind_options["board_rules"] == ("Roadmap *",)
    assert "/installation/repositories" not in boards.paths()
    # Clearing them needs nothing of the installation.
    del boards.permissions["organization_projects"]
    asyncio.run(app.handle_knowledge_source_update(_update(kind_options={"board_rules": []})))


@pytest.mark.parametrize("held", ["boards", "rules"])
def test_an_update_that_probes_checks_the_permission_while_the_source_has_boards(
    world: _World, boards: FakeGitHub, key: tuple[str, Any], held: str
) -> None:
    """The probe reads the added repository alone, which names no board: the boards a held
    item selects, or the board rules, need the projects read all the same."""
    body: dict[str, Any] = (
        {"items": [_repo(API, boards=[7])]} if held == "boards" else {"kind_options": RULES}
    )
    asyncio.run(app.handle_knowledge_source_add(_add(key, **body)))
    del boards.permissions["organization_projects"]
    refused = _refusal(app.handle_knowledge_source_update(_update(add_items=[_repo(WEB)])))
    assert (refused["reason"], refused["permissions"]) == (
        "permission_missing",
        ["organization_projects:read"],
    )
    assert [i["id"] for i in _stored(world).items] == [API]


def test_a_stored_sources_check_and_probe_answer_a_lost_projects_read(
    world: _World, boards: FakeGitHub, key: tuple[str, Any]
) -> None:
    """A stored source with board rules whose installation lost the projects read: a check
    answers it unreachable with its checklist, and a scheduled probe records a refused
    credential, as each answers a lost pull requests read."""
    asyncio.run(app.handle_knowledge_source_add(_add(key, kind_options=RULES)))
    del boards.permissions["organization_projects"]
    checked = asyncio.run(
        app.handle_knowledge_source_check(
            KnowledgeSourceCheckInput(org=ORG, namespace=NS, name="issues")
        )
    )
    assert not checked.reachable and "organization_projects:read" in checked.summary
    assert (checked.checks[-1].name, checked.checks[-1].outcome) == ("permissions", "refused")
    candidate = scheduled_probes.Candidate(datetime.now(UTC), _stored(world), {})
    probed = asyncio.run(scheduled_probes._run_probe(candidate, 5.0))
    assert probed == ("failed", "credential_refused")


def test_an_update_answers_and_audits_the_boards_it_changed(
    world: _World, boards: FakeGitHub, key: tuple[str, Any]
) -> None:
    asyncio.run(app.handle_knowledge_source_add(_add(key, items=[_repo(API, boards=[3])])))
    sent = _update(add_items=[_repo(API, boards=[3, 7])])
    out = asyncio.run(app.handle_knowledge_source_update(sent))
    assert (out.boards_added, out.boards_removed) == (["acme/7"], [])
    subject = app.source_update_audit_subject(sent, out.model_dump())
    assert subject["boards_added"] == ["acme/7"] and "boards_removed" not in subject
    sent = _update(add_items=[_repo(API)])
    out = asyncio.run(app.handle_knowledge_source_update(sent))
    assert (out.boards_added, out.boards_removed) == ([], ["acme/3", "acme/7"])
    subject = app.source_update_audit_subject(sent, out.model_dump())
    assert subject["boards_removed"] == ["acme/3", "acme/7"]


def test_an_approval_by_a_writer_is_refused(
    world: _World, boards: FakeGitHub, key: tuple[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(app.handle_knowledge_source_add(_add(key)))

    async def writer_only(org: str, namespace: str, role: Role) -> bool:
        return role <= Role.WRITER

    async def refusal(message: str, *_: Any) -> AuthInsufficientError:
        return AuthInsufficientError(message)

    monkeypatch.setattr(app.authz, "row_in_scope", writer_only)
    monkeypatch.setattr(app.authz, "scope_refusal", refusal)
    refused = _refusal(
        app.handle_knowledge_source_update(_update(add_items=[_repo(API, boards=[7])]))
    )
    assert refused["code"] == AuthInsufficientError.code
    assert "boards" not in _stored(world).items[0]


def _held_state() -> source_boards.BoardsState:
    """A board state as turns left it: two proposals, one since approved, and two boards,
    one no item selects any more."""
    return source_boards.BoardsState(
        v=1,
        proposed=[
            {
                "owner": "acme",
                "number": n,
                "title": f"Roadmap {n}",
                "rule": "Roadmap *",
                "first_seen": "2026-12-01T00:00:00+00:00",
            }
            # 10 was approved after the last turn proposed it: it is no longer answered.
            for n in (8, 10)
        ],
        capped_by_owner={"acme": 2},
        boards={
            "acme/7": {
                "title": "Roadmap",
                "status": "ok",
                "listed_at": "2026-12-01T00:00:00+00:00",
                "fields": {"PVTSSF_status": "Status"},
                "counts": {"member": 4, "withheld": 1},
                "withheld_by_repository": {"acme/secret": 1},
                "error": "",
            },
            "acme/99": {"title": "Gone", "status": "ok"},
        },
    )


@pytest.fixture
def held(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The board state reads, by source name, each answered `_held_state()`."""
    reads: list[str] = []

    async def read(org: str, namespace: str, name: str, source_id: str, **_: Any) -> Any:
        reads.append(name)
        return _held_state()

    monkeypatch.setattr(source_boards, "read", read)
    return reads


def _inspect() -> Any:
    return asyncio.run(
        app.handle_knowledge_source_inspect(
            KnowledgeSourceInspectInput(org=ORG, namespace=NS, name="issues")
        )
    )


def test_inspect_answers_each_selected_board_and_the_proposals(
    world: _World, boards: FakeGitHub, key: tuple[str, Any], held: list[str]
) -> None:
    items = [_repo(API, boards=[7, 10])]
    asyncio.run(app.handle_knowledge_source_add(_add(key, items=items, kind_options=RULES)))
    out = _inspect()
    assert [(b.board, b.status, b.title) for b in out.boards] == [
        ("acme/7", "ok", "Roadmap"),
        ("acme/10", "pending", ""),
    ]
    assert out.boards[0].withheld_by_repository == {"acme/secret": 1}
    assert [(p.number, p.rule) for p in out.proposed_boards] == [(8, "Roadmap *")]
    assert out.proposals_capped == 2


def test_inspect_answers_no_board_to_a_caller_not_shown_the_details(
    world: _World,
    boards: FakeGitHub,
    key: tuple[str, Any],
    held: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items = [_repo(API, boards=[7, 10])]
    asyncio.run(app.handle_knowledge_source_add(_add(key, items=items, kind_options=RULES)))

    async def no_details(src: Any, caller: Any) -> tuple[bool, bool]:
        return False, False

    monkeypatch.setattr(app, "_source_access", no_details)
    out = _inspect()
    assert (out.boards, out.proposed_boards, out.proposals_capped) == ([], [], 0)
    assert held == []


def test_the_probe_options_carry_the_rules_to_the_probe(
    world: _World, boards: FakeGitHub, key: tuple[str, Any]
) -> None:
    probed = app._probe_options("github", {}, (), projects_read=True)
    assert probed[source_probes.GITHUB_PROJECTS_READ] is True
    assert app._probe_options("gdrive", {}, (), projects_read=True) == {}
    # A stored source's probe, as a check or a scheduled probe runs it, checks its rules too.
    asyncio.run(app.handle_knowledge_source_add(_add(key, kind_options=RULES)))
    stored = asyncio.run(app.probe_config(_stored(world)))
    assert stored[source_probes.GITHUB_PROJECTS_READ] is True


def test_a_removal_retracts_the_sources_links_and_empties_its_board_state(
    world: _World, boards: FakeGitHub, key: tuple[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The removal's retraction takes the source's board listings' rows with its rules'
    (`test_item_links_write`), and the board state goes with the source."""
    asyncio.run(app.handle_knowledge_source_add(_add(key, items=[_repo(API, boards=[7])])))
    src = _stored(world)
    calls: list[str] = []

    async def retract(removed: Any) -> int:
        calls.append(f"retract {removed.source_id}")
        return 0

    async def forget(org: str, namespace: str, name: str, **_: Any) -> None:
        calls.append(f"forget {namespace}/{name}")

    monkeypatch.setattr(item_links_write, "retract_source", retract)
    monkeypatch.setattr(source_boards, "forget", forget)
    removal = KnowledgeSourceRemoveInput(
        org=ORG, namespace=NS, name="issues", confirm="issues", delete_documents=False
    )
    asyncio.run(app.handle_knowledge_source_remove(removal))
    # Retracted before the row is retired, and again once it is, for a turn still running.
    retracted = f"retract {src.source_id}"
    assert calls == [retracted, f"forget {NS}/issues", retracted]
    assert "board:issues/" in item_links_write.removal_asserters(src)
