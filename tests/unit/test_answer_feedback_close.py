"""`assistant.feedback.close`: an admin of the answer's namespace who reads every namespace
the answer read settles a label that waits as an answer report. Any other caller, a
missing label and a run of another org answer as missing; an admin who cannot read the
note is refused 403 `note_unreadable` before the label's state is told, naming no
namespace, and one whose reach could not be verified is refused 503 with a retry. The home
namespace's history rules judge a close its admin check admitted there. A close copies the
label with its `ts` and the next version (the round trip on clickhouse-local, and a newer
label replacing it, is in test_answer_report_worklist.py), unless an erasure that deletes
the label reached it since the close began. CH-free: the label read, the gates, the
erasure fence and the insert are stubbed."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

import pytest

from server.assistant.api.models import AssistantFeedbackCloseInput
from server.assistant.api.ops import assistant_feedback_close
from server.assistant.app import feedback
from server.assistant.domain.feedback import EPOCH
from server.assistant.store import feedback as feedback_store
from server.auth import authz, machines
from server.core.errors import (
    AuthInsufficientError,
    BackendUnavailableError,
    ErasureRunningError,
    NotFoundError,
    OverloadedError,
)
from server.knowledge.app import record_writes
from server.operations.base import Role
from server.operations.toolsets import _MCP_HIDDEN_OPS
from server.settings import settings
from server.transport.mcp_op import _INSTEAD, _NO_WORKAROUND, PERSON_DECISION, person_decision

ORG, HOME, READ, OTHER = "acme", "support", "policies", "billing"
RUN = "assistant-" + "a" * 32
LABELER = "ada@example.com"
TS = datetime(2026, 3, 1, 12, 1, 0, 250000)
VERSION = 1_772_366_460_250_000_000
RETENTION = 90


def _label(**kw: Any) -> dict[str, Any]:
    """A stored label row as `label_of` reads it: every column."""
    return {
        "answered_at": datetime(2026, 3, 1, 12, 0),
        "ts": TS,
        "org": ORG,
        "namespace": HOME,
        "run_id": RUN,
        "kind": "label",
        "labeler": LABELER,
        "labeler_kind": "person",
        "label": "partly_correct",
        "criteria": {},
        "note": "The cutoff moved to the 15th.",
        "answer_sha256": "c" * 64,
        "fingerprint": "",
        "namespaces_read": [HOME, READ],
        "citations": [],
        "audience": "",
        "closed_at": EPOCH,
        "agent": "-",
        "user_id": LABELER,
        "session_id": "-",
        "actor": f"human:{LABELER}",
        "source_class": "asserted",
        "retention_days": 365,
        "version": VERSION,
        **kw,
    }


class World:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.label: dict[str, Any] | None = _label()
        self.admin = True
        self.reach: dict[str, bool | None] = {HOME: True, READ: True}
        self.reached: list[str] = []
        self.read: list[tuple[str, str, str, int]] = []
        self.inserted: list[dict[str, Any]] = []
        self.fleet = True
        # The namespaces an erasure reaching the label covers, and each fence asked.
        self.erased: set[str] = set()
        self.fenced: list[tuple[str, str, set[str]]] = []

        async def label_of(org: str, run_id: str, labeler: str, *, retention: int) -> Any:
            self.read.append((org, run_id, labeler, retention))
            return None if self.label is None or org != ORG else dict(self.label)

        async def row_in_scope(
            org: str, namespace: str, role: Role = Role.VIEWER, *, files_row: bool = False
        ) -> bool:
            assert (org, namespace, role, files_row) == (ORG, HOME, Role.ADMIN, True)
            return self.admin

        async def row_reach(org: str, namespace: str, role: Role = Role.VIEWER) -> bool | None:
            assert (org, role) == (ORG, Role.VIEWER)
            self.reached.append(namespace)
            return self.reach.get(namespace, False)

        async def refuse_erased(org: str, namespace: str, started_s: int, people: set[str]) -> None:
            self.fenced.append((org, namespace, people))
            if namespace in self.erased:
                raise ErasureRunningError("an erasure reaching this record is running")

        async def insert_rows(rows: list[dict[str, Any]]) -> None:
            self.inserted.extend(rows)

        async def fleet_at(ch: Any, migration: int) -> bool:
            assert migration == feedback_store.ANSWER_FEEDBACK_MIGRATION
            return self.fleet

        monkeypatch.setattr(feedback_store, "label_of", label_of)
        monkeypatch.setattr(feedback_store, "insert_rows", insert_rows)
        monkeypatch.setattr(authz, "row_in_scope", row_in_scope)
        monkeypatch.setattr(authz, "row_reach", row_reach)
        monkeypatch.setattr(record_writes, "refuse_erased", refuse_erased)
        monkeypatch.setattr(machines, "fleet_at", fleet_at)
        monkeypatch.setattr(settings, "answer_feedback_retention_days", RETENTION)

    async def close(self, org: str = ORG) -> bool:
        out = await feedback.handle_assistant_feedback_close(
            AssistantFeedbackCloseInput(org=org, run_id=RUN, labeler=LABELER)
        )
        return out.closed


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return World(monkeypatch)


async def test_an_admin_who_reads_every_namespace_read_closes_the_report(world: World) -> None:
    assert await world.close() is True
    assert world.read == [(ORG, RUN, LABELER, RETENTION)]
    assert sorted(world.reached) == sorted([HOME, READ])
    # Every namespace whose erasure deletes the label, and its labeler, fence the copy.
    assert world.fenced == [(ORG, HOME, {LABELER}), (ORG, READ, {LABELER})]
    (row,) = world.inserted
    # The label as stored, with its ts, closed now at the next version.
    assert {k: v for k, v in row.items() if k not in ("closed_at", "version")} == {
        k: v for k, v in _label().items() if k not in ("closed_at", "version")
    }
    assert row["version"] == VERSION + 1 and row["closed_at"] > EPOCH


@pytest.mark.parametrize(
    "reach",
    [{READ: False}, {READ: None, OTHER: False}],
    ids=["not read", "not read beside an unverified one"],
)
@pytest.mark.parametrize(
    "label",
    [_label(), _label(label="correct"), _label(closed_at=TS)],
    ids=["open report", "no report", "closed"],
)
async def test_an_admin_who_cannot_read_the_note_is_refused_whatever_its_state(
    world: World, reach: dict[str, bool | None], label: dict[str, Any]
) -> None:
    world.label = {**label, "namespaces_read": [HOME, READ, OTHER]}
    world.reach |= {OTHER: True, **reach}
    with pytest.raises(AuthInsufficientError) as refused:
        await world.close()
    assert refused.value.extra.get("reason") == "note_unreadable"
    assert refused.value.status_code == 403
    assert not any(name in str(refused.value) for name in (HOME, READ, OTHER))
    assert world.fenced == [] and world.inserted == []


@pytest.mark.parametrize("unverified", [HOME, READ], ids=["home", "a namespace read"])
async def test_a_reach_that_could_not_be_verified_refuses_with_a_retry(
    world: World, unverified: str
) -> None:
    """Fails when an admin whose grants on a namespace the answer read could not be read is
    told to ask another admin (403 `note_unreadable`): only a retry tells whether they read
    the note."""
    world.reach[unverified] = None
    with pytest.raises(BackendUnavailableError) as refused:
        await world.close()
    assert refused.value.status_code == 503
    assert HOME not in str(refused.value) and READ not in str(refused.value)
    assert world.fenced == [] and world.inserted == []


@pytest.mark.parametrize("case", ["not admin", "missing", "other org"])
async def test_a_caller_without_admin_a_missing_label_and_another_org_answer_as_missing(
    world: World, case: str
) -> None:
    world.admin = case != "not admin"
    if case == "missing":
        world.label = None
    with pytest.raises(NotFoundError) as refused:
        await world.close(org="other" if case == "other org" else ORG)
    assert str(refused.value) == f"answer run {RUN!r} has no such label"
    assert world.reached == [] and world.inserted == []


@pytest.mark.parametrize("admin", [True, False], ids=["admin", "not admin"])
async def test_the_home_namespaces_rules_judge_a_close_its_admin_check_admitted(
    world: World, monkeypatch: pytest.MonkeyPatch, admin: bool
) -> None:
    """Fails when a close its admin check filed under the home namespace is not judged by
    that namespace's history rules before the copy is written, or when rules are asked
    for a caller the check refused."""
    world.admin = admin
    asked: list[tuple[str, int]] = []

    async def gate_row(op: str) -> None:
        asked.append((op, len(world.inserted)))

    monkeypatch.setattr(feedback, "gate_row", gate_row)
    if admin:
        assert await world.close() is True
    else:
        with pytest.raises(NotFoundError):
            await world.close()
    assert asked == ([("assistant.feedback.close", 0)] if admin else [])


@pytest.mark.parametrize(
    "label",
    [
        _label(closed_at=TS),
        _label(note=""),
        _label(label="correct"),
        _label(label="retracted", note=""),
        _label(labeler_kind="automation"),
    ],
    ids=["closed", "no note", "correct", "retracted", "automation"],
)
async def test_a_label_that_waits_as_no_report_is_not_closed(
    world: World, label: dict[str, Any]
) -> None:
    world.label = label
    assert await world.close() is False
    assert world.fenced == [] and world.inserted == []


async def test_a_fleet_below_the_tables_migration_refuses_before_the_label_is_read(
    world: World,
) -> None:
    world.fleet = False
    with pytest.raises(OverloadedError) as refused:
        await world.close()
    assert refused.value.extra.get("reason") == "rollout_incomplete"
    assert world.read == [] and world.inserted == []


async def test_the_erasure_checks_run_at_once_within_their_bound(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a close reads the erasure ledger for one namespace after another, which
    an answer that read many namespaces turns into as many round trips in a row, or when
    it reads it for more namespaces at once than its bound."""
    many = [f"team-{i}" for i in range(20)]
    world.label = _label(namespaces_read=[HOME, *many])
    world.reach |= dict.fromkeys(many, True)
    running, most = 0, 0

    async def refuse_erased(org: str, namespace: str, started_s: int, people: set[str]) -> None:
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0)
        running -= 1
        world.fenced.append((org, namespace, people))

    monkeypatch.setattr(record_writes, "refuse_erased", refuse_erased)
    assert await world.close() is True
    assert most == feedback._ERASURE_CHECKS_AT_ONCE
    assert sorted(namespace for _, namespace, _ in world.fenced) == sorted([HOME, *many])


@pytest.mark.parametrize("erased", [HOME, READ], ids=["home", "a namespace read"])
async def test_an_erasure_that_deletes_the_label_refuses_its_copy(
    world: World, erased: str
) -> None:
    """The copy keeps the label's note and `ts`, which a census counts: written after an
    erasure deleted the label, it would bring both back. A user erasure of the labeler is
    the fence's own case (`record_writes.refuse_erased`)."""
    world.erased = {erased}
    with pytest.raises(ErasureRunningError) as refused:
        await world.close()
    assert refused.value.status_code == 409
    assert world.inserted == []


def test_the_op_is_an_admins_row_scoped_write_kept_off_mcp() -> None:
    op = assistant_feedback_close
    assert op.required_role == Role.ADMIN and op.idempotent and op.row_scoped
    assert not op.audit and op.maturity == "experimental"
    assert op.name in _MCP_HIDDEN_OPS
    text = _INSTEAD[op.name]
    assert text == person_decision(
        "on the dashboard's Review queue → Reports → Answers → Close, which a namespace admin uses",
        "the CLI's `loom call` with this operation, the run id and the labeler",
    )
    assert text.startswith(f"{PERSON_DECISION}: ")
    assert text.endswith(f". Tell the user. {_NO_WORKAROUND}")
    assert ", or " in text and "assistant.feedback" not in text
