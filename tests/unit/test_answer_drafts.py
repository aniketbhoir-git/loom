"""The review drafts a person's `wrong` label on an assistant answer files: one open
`incorrect` report per cited item the labeler reads now and a read now still finds at the
cited version and copy, and whose namespace's history rules allow it as a write, under the
server's own actor with the labeler as reporter, never with the note. A repeat of the label
files nothing new. CH-free: the target read, the history rules' verdict (`policy_gate.gate`;
`gate_namespace` is the real one, over the label's kept call), the claim and the fenced
insert are stubbed."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest

from server.assistant.api.ops import assistant_feedback_submit
from server.assistant.domain.feedback import CitedItem, answer_problem
from server.auth import authz
from server.core import request_work
from server.core.errors import ErasureRunningError, OverloadedError
from server.identity.app import policy_gate
from server.identity.domain.policy_rules import PolicyDecision
from server.knowledge.app import record_writes
from server.knowledge.app import reports as reports_app
from server.knowledge.store import reports as reports_store
from server.memory.domain.provenance import ANSWER_FEEDBACK_ACTOR, PIPELINE_ACTORS
from server.operations.base import Operation, Role

ORG, DOCS, TEAM = "acme", "docs", "team"
RUN = "assistant-" + "a" * 32
LABELER = "ada@example.com"
DOC = CitedItem("document", DOCS, "kb://acme/refunds.md", 4, 2, True, "d-1")
# A second document in the same namespace.
GUIDE = CitedItem("document", DOCS, "kb://acme/returns.md", 2, 0, True, "d-2")
MEMORY = CitedItem("memory", TEAM, "refunds/window", 7, -1, True)


class World:
    """The labeler's reach, the targets as a read finds them now, and the report table."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.readable = {DOCS, TEAM}
        self.found: dict[str, reports_app._Target | None] = {
            DOC.item_key: reports_app._Target(4, "d" * 64, copy="", doc_id="d-1"),
            GUIDE.item_key: reports_app._Target(2, "g" * 64, copy="", doc_id="d-2"),
            MEMORY.item_key: reports_app._Target(7, "m" * 64, ("-", "-", "-")),
        }
        self.reports: dict[str, dict[str, Any]] = {}
        self.refuse: Exception | None = None
        # A target whose read now fails, by its key.
        self.unread: dict[str, Exception] = {}
        # The namespaces whose history rules deny the label, each one asked with whether it
        # was asked as a write, each key read.
        self.denied: set[str] = set()
        # The namespaces whose rules deny only a write: a rule set that cannot be evaluated.
        self.unevaluable: set[str] = set()
        self.gated: list[tuple[str, bool]] = []
        self.read_keys: list[str] = []

        async def row_in_scope(
            org: str, namespace: str, role: Role = Role.VIEWER, *, hides_answer: bool = True
        ) -> bool:
            # The labeler's own refusal decides nothing the caller asked for.
            assert (org, role, hides_answer) == (ORG, Role.VIEWER, False)
            return namespace in self.readable

        async def gate(
            op: Operation,
            identity: dict[str, Any],
            raw_args: Any,
            *,
            as_write: bool = False,
            **_: Any,
        ) -> None:
            assert (op.name, identity["org"]) == ("assistant.feedback.submit", ORG)
            namespace = identity["namespace"]
            self.gated.append((namespace, as_write))
            if namespace in self.denied or (as_write and namespace in self.unevaluable):
                denied = PolicyDecision("deny", ["r"], [], [], enforcing_rules=["r"])
                raise policy_gate.PolicyForbiddenError("denied", denied)

        async def target_now(row: dict[str, Any], *, exact: bool = True) -> Any:
            # Read as a namespace-wide read finds it: no user, any agent and session.
            assert not exact and (row["agent"], row["user_id"], row["session_id"]) == ("-",) * 3
            self.read_keys.append(row["target_key"])
            if row["target_key"] in self.unread:
                raise self.unread[row["target_key"]]
            return self.found.get(row["target_key"])

        async def latest(org: str, namespace: str, report_id: str, **_: Any) -> Any:
            return self.reports.get(report_id)

        @asynccontextmanager
        async def holding(name: str, **_: Any) -> AsyncIterator[bool]:
            yield True

        async def fenced_insert(row: dict[str, Any], started_s: int, people: set[str], **_: Any):
            if self.refuse is not None:
                raise self.refuse
            assert people == {LABELER, row["user_id"]}
            self.reports[row["report_id"]] = dict(row)

        monkeypatch.setattr(authz, "row_in_scope", row_in_scope)
        monkeypatch.setattr(policy_gate, "gate", gate)
        monkeypatch.setattr(reports_app, "_target_now", target_now)
        monkeypatch.setattr(reports_store, "latest", latest)
        monkeypatch.setattr(record_writes.leases, "holding", holding)
        monkeypatch.setattr(record_writes, "fenced_insert", fenced_insert)

    async def drafts(self, *targets: CitedItem, home: str = "") -> int:
        """`file_answer_drafts` within the label's call as the transport kept it; with
        `home`, after the handler's own ask of the answer's home namespace (`gate_row`)."""
        with request_work.bind(request_work.begin()):
            policy_gate.keep_call(
                assistant_feedback_submit,
                {"agent": "-", "user_id": LABELER, "session_id": "-"},
                {"run_id": RUN, "label": "wrong"},
                request_id="r",
                asked=(ORG, "-"),
                exposed_as=("-", LABELER, "-"),
            )
            if home:
                await policy_gate.gate_namespace(assistant_feedback_submit.name, ORG, home)
            return await reports_app.file_answer_drafts(ORG, RUN, targets, labeler=LABELER)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return World(monkeypatch)


async def test_each_readable_target_at_its_version_takes_one_open_draft(world: World) -> None:
    assert await world.drafts(DOC, MEMORY) == 2
    by_key = {r["target_key"]: r for r in world.reports.values()}
    doc, memory = by_key[DOC.item_key], by_key[MEMORY.item_key]
    for row, item in ((doc, DOC), (memory, MEMORY)):
        assert {k: row[k] for k in ("org", "namespace", "kind", "state", "version")} == {
            "org": ORG,
            "namespace": item.namespace,
            "kind": "incorrect",
            "state": "open",
            "version": 1,
        }
        assert (row["reporter"], row["written_by"]) == (LABELER, LABELER)
        assert (row["actor"], row["source_class"]) == (ANSWER_FEEDBACK_ACTOR, "derived")
        assert (row["target_kind"], row["target_version"]) == (item.kind, item.version)
        assert (row["run_id"], row["problem"]) == (RUN, answer_problem(RUN, item))
        # The answer's note and words go into no column.
        assert row["suggested_correction"] == "" and row["evidence"] == []
    assert (doc["target_sha256"], memory["target_sha256"]) == ("d" * 64, "m" * 64)
    assert (memory["agent"], memory["user_id"], memory["session_id"]) == ("-", "-", "-")
    assert ANSWER_FEEDBACK_ACTOR in PIPELINE_ACTORS


async def test_a_target_in_a_namespace_the_labeler_does_not_read_takes_none(
    world: World,
) -> None:
    world.readable = {TEAM}
    assert await world.drafts(DOC, MEMORY) == 1
    assert [r["namespace"] for r in world.reports.values()] == [TEAM]
    # The rules of a namespace the labeler does not read are never asked.
    assert world.gated == [(TEAM, True)]


async def test_a_target_whose_namespaces_rules_deny_the_label_takes_none(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails when a draft is written in a namespace whose history rules were not asked, or
    were asked as for a read, or when the item is read before they were: a draft is a write
    in the item's namespace. Fails too when a later item in a denying namespace takes a
    draft: the gate asks a namespace once a call and does not raise its denial again."""
    world.denied = {DOCS}
    with caplog.at_level(logging.INFO, logger=reports_app.log.name):
        assert await world.drafts(DOC, MEMORY, GUIDE) == 1
    assert world.gated == [(DOCS, True), (TEAM, True)]
    assert world.read_keys == [MEMORY.item_key]
    assert [r["namespace"] for r in world.reports.values()] == [TEAM]
    assert [r.getMessage() for r in caplog.records] == [
        "answer draft skipped: PolicyForbiddenError"
    ]


async def test_the_home_namespace_s_rules_judge_its_drafts_again_as_a_write(
    world: World,
) -> None:
    """The label's own ask of the answer's home namespace judged a viewer's call, which a
    rule set that cannot be evaluated admits: the drafts filed there are asked for again,
    once for all of them and as a write, which such a rule set refuses."""
    assert await world.drafts(DOC, GUIDE, home=DOCS) == 2
    assert world.gated == [(DOCS, False), (DOCS, True)]
    world.reports.clear()
    world.gated.clear()
    world.unevaluable = {DOCS}
    assert await world.drafts(DOC, MEMORY, GUIDE, home=DOCS) == 1
    assert world.gated == [(DOCS, False), (DOCS, True), (TEAM, True)]
    assert [r["target_key"] for r in world.reports.values()] == [MEMORY.item_key]


@pytest.mark.parametrize(
    "now",
    [
        None,
        reports_app._Target(5, "d" * 64, doc_id="d-1"),
        reports_app._Target(4, "d" * 64, doc_id="d-2"),
    ],
    ids=["gone", "revised since", "another copy"],
)
async def test_a_target_a_read_no_longer_finds_as_cited_takes_none(
    world: World, now: reports_app._Target | None
) -> None:
    world.found[DOC.item_key] = now
    assert await world.drafts(DOC) == 0
    assert world.reports == {}


async def test_a_refused_filing_is_skipped_and_logged_by_its_class(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    world.refuse = ErasureRunningError("an erasure reaching this record is running")
    with caplog.at_level(logging.INFO, logger=reports_app.log.name):
        assert await world.drafts(DOC, MEMORY) == 0
    assert world.reports == {}
    assert [r.getMessage() for r in caplog.records] == [
        "answer draft skipped: ErasureRunningError"
    ] * 2


async def test_a_target_whose_read_fails_is_skipped_and_the_others_still_file(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    world.unread[DOC.item_key] = OverloadedError("the pool is full")
    with caplog.at_level(logging.INFO, logger=reports_app.log.name):
        assert await world.drafts(DOC, MEMORY) == 1
    assert [r["target_key"] for r in world.reports.values()] == [MEMORY.item_key]
    assert [r.getMessage() for r in caplog.records] == ["answer draft skipped: OverloadedError"]


async def test_a_repeated_label_files_nothing_and_counts_the_drafts_it_holds(
    world: World,
) -> None:
    assert await world.drafts(DOC, MEMORY) == 2
    filed = dict(world.reports)
    assert await world.drafts(DOC, MEMORY) == 2
    assert world.reports == filed
