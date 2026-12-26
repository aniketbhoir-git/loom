"""`assistant.feedback.list`: an admin pages a namespace's labelled answers. The window,
the cursor and the page size are checked before any read; a note shows only to a caller
who reads every namespace the answer read, through the request's gate, and a cited item
only in a namespace the caller reads. A token that reads below the namespace is refused
before the handler. The page counts the label the domain counts, which the statements are
checked for on clickhouse-local where it is installed. CH-free otherwise
(`tests/unit/ch_fake.py`)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError as WireError

from server.assistant.api.models import AssistantFeedbackListInput, AssistantFeedbackListOutput
from server.assistant.api.ops import assistant_feedback_list
from server.assistant.app import feedback
from server.assistant.domain.feedback import EPOCH, LabelRow, effective_label
from server.assistant.store import feedback as feedback_store
from server.auth import authz
from server.core import ch, request_work
from server.core.cursors import encode_bound_cursor
from server.core.errors import ValidationError
from server.identity.domain.read_scope import honours_read_scope
from server.observability import degradations
from server.operations.base import Role
from server.operations.toolsets import _MCP_HIDDEN_OPS
from server.settings import settings
from server.transport.mcp_op import _INSTEAD, _NO_WORKAROUND, OPERATOR_READ
from tests.unit import clickhouse_local
from tests.unit.ch_fake import RecordingCH

ORG, HOME, READ, OTHER = "acme", "support", "policies", "billing"
RUN_A, RUN_B = "assistant-" + "a" * 32, "assistant-" + "b" * 32
NOW = datetime(2026, 3, 10, 9, 0)
ANSWERED = datetime(2026, 3, 1, 12, 0, 0, 125000)
RETENTION = 90
NOTE = "The cutoff moved to the 15th."
PAGE_SQL = "GROUP BY answered_at, run_id"
ROWS_SQL = "run_id IN {runs:Array(String)}"


def _page(run: str = RUN_A, at: datetime = ANSWERED) -> dict[str, Any]:
    return {"answered_at": at, "run_id": run, "effective": "wrong", "effective_kind": "person"}


def _answer(run: str = RUN_A, citations: tuple[tuple[Any, ...], ...] = ()) -> dict[str, Any]:
    return {
        "run_id": run,
        "kind": "answer",
        "labeler": "",
        "labeler_kind": "",
        "label": "",
        "ts": ANSWERED,
        "version": 1,
        "fingerprint": "",
        "closed_at": EPOCH,
        "namespaces_read": [HOME, READ],
        "citations": list(citations),
        "has_note": 0,
        "note": "",
    }


def _label(
    labeler: str,
    label: str,
    *,
    run: str = RUN_A,
    labeler_kind: str = "person",
    note: str = "",
    minutes: int = 1,
    closed: bool = False,
) -> dict[str, Any]:
    at = ANSWERED + timedelta(minutes=minutes)
    return {
        **_answer(run),
        "kind": "judge" if labeler_kind == "judge" else "label",
        "labeler": labeler,
        "labeler_kind": labeler_kind,
        "label": label,
        "ts": at,
        "version": minutes,
        "fingerprint": "jf1:" + "c" * 32,
        "closed_at": at if closed else EPOCH,
        "citations": [],
        "has_note": int(bool(note)),
        "note": note,
    }


class World:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.ch = RecordingCH()
        self.ch.install(monkeypatch)
        self.reach: dict[str, bool | None] = {HOME: True, READ: True}
        self.checked: list[str] = []

        async def row_reach(org: str, namespace: str, role: Role = Role.VIEWER) -> bool | None:
            assert (org, role) == (ORG, Role.VIEWER)
            self.checked.append(namespace)
            return self.reach.get(namespace, False)

        async def claims_reach(*_: Any, **__: Any) -> bool:
            raise AssertionError("a note is decided by the request's gate, never claims_reach")

        monkeypatch.setattr(authz, "row_reach", row_reach)
        monkeypatch.setattr(authz, "claims_reach", claims_reach)
        monkeypatch.setattr(feedback, "naive_utc_now", lambda: NOW)
        monkeypatch.setattr(settings, "answer_feedback_retention_days", RETENTION)

    def runs(self, *page: dict[str, Any]) -> World:
        self.ch.on(PAGE_SQL, list(page))
        return self

    def rows(self, *rows: dict[str, Any]) -> World:
        def answer(sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            with_note = ", note\nFROM" in sql
            return [
                {k: v for k, v in r.items() if with_note or k != "note"}
                for r in rows
                if r["run_id"] in params["runs"]
            ]

        self.ch.on(ROWS_SQL, answer)
        return self

    async def list(self, **body: Any) -> AssistantFeedbackListOutput:
        degradations.begin()
        return await feedback.handle_assistant_feedback_list(
            AssistantFeedbackListInput(**{"org": ORG, "namespace": HOME, **body})
        )

    def page_params(self) -> dict[str, Any]:
        return self.ch.statements(PAGE_SQL)[-1].params


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return World(monkeypatch)


async def test_the_cursor_reads_on_from_the_last_run_and_only_in_its_namespace(
    world: World,
) -> None:
    world.runs(_page(RUN_A), _page(RUN_B, ANSWERED - timedelta(hours=1))).rows(
        _answer(RUN_A), _label("ada@example.com", "wrong")
    )
    first = await world.list(limit=1)
    assert [i.run_id for i in first.items] == [RUN_A] and first.next_cursor
    assert world.page_params()["limit"] == 2

    await world.list(limit=1, cursor=first.next_cursor)
    assert (world.page_params()["after_at"], world.page_params()["after_run"]) == (
        ANSWERED,
        RUN_A,
    )
    assert "(answered_at, run_id) < (" in world.ch.statements(PAGE_SQL)[-1].sql

    elsewhere = encode_bound_cursor(("assistant.feedback.list", ORG, OTHER), ANSWERED, RUN_A)
    with pytest.raises(ValidationError):
        await world.list(cursor=elsewhere)


async def test_an_empty_window_is_refused_before_any_read(world: World) -> None:
    with pytest.raises(ValidationError) as refused:
        await world.list(since=NOW, until=NOW)
    assert refused.value.extra.get("reason") == "window_empty"
    assert world.ch.calls == []


async def test_the_window_is_30_days_and_one_run_is_looked_for_over_the_retention(
    world: World,
) -> None:
    world.runs()
    await world.list()
    assert (world.page_params()["since"], world.page_params()["until"]) == (
        NOW - timedelta(days=30),
        NOW,
    )
    assert "run_id = {run_id:String}" not in world.ch.statements(PAGE_SQL)[-1].sql

    await world.list(run_id=RUN_A)
    assert world.page_params()["since"] == NOW - timedelta(days=RETENTION)
    assert world.page_params()["run_id"] == RUN_A
    assert "run_id = {run_id:String}" in world.ch.statements(PAGE_SQL)[-1].sql

    sent = datetime(2026, 3, 9, 10, 0, tzinfo=UTC)
    await world.list(since=sent, until=sent + timedelta(hours=2))
    assert (world.page_params()["since"], world.page_params()["until"]) == (
        datetime(2026, 3, 9, 10, 0),
        datetime(2026, 3, 9, 12, 0),
    )


async def test_the_waiting_answers_are_kept_by_their_open_reports_over_the_retention(
    world: World,
) -> None:
    """With `open_only` the page keeps the runs holding a label that waits, counted after
    FINAL in HAVING, and with no `since` looks over the retention, as the worklist counts;
    without it the statement is the plain page."""
    world.runs()
    await world.list()
    assert feedback_store.OPEN_REPORT_SQL not in world.ch.statements(PAGE_SQL)[-1].sql
    await world.list(open_only=True)
    sql = world.ch.statements(PAGE_SQL)[-1].sql
    having = sql.split("HAVING", 1)[1]
    assert f"countIf({feedback_store.OPEN_REPORT_SQL}) > 0" in having
    assert world.page_params()["since"] == NOW - timedelta(days=RETENTION)


async def test_a_label_waits_when_it_is_an_open_persons_thumbs_down_with_a_note(
    world: World,
) -> None:
    world.runs(_page()).rows(
        _answer(),
        _label("ada@example.com", "partly_correct", note=NOTE),
        _label("bo@example.com", "unsure", minutes=2),
        _label("cy@example.com", "wrong", minutes=3, note=NOTE, closed=True),
        _label("sa:bot", "wrong", labeler_kind="automation", minutes=4, note=NOTE),
        _label("dee@example.com", "correct", minutes=5, note=NOTE),
    )
    # The note need not be asked for: whether one is held decides.
    [item] = (await world.list()).items
    assert {label.labeler: label.waiting for label in item.labels} == {
        "ada@example.com": True,
        "bo@example.com": False,
        "cy@example.com": False,
        "sa:bot": False,
        "dee@example.com": False,
    }


def test_a_page_holds_at_most_200_answers() -> None:
    AssistantFeedbackListInput(org=ORG, namespace=HOME, limit=200)
    with pytest.raises(WireError):
        AssistantFeedbackListInput(org=ORG, namespace=HOME, limit=201)
    with pytest.raises(WireError):
        AssistantFeedbackListInput(org=ORG, namespace=HOME, run_id="run:r1")


async def test_the_label_filters_bind_as_parameters(world: World) -> None:
    world.runs()
    await world.list(labels=["wrong", "unsure"], labeler_kind="person")
    sql = world.ch.statements(PAGE_SQL)[-1].sql
    assert "has({labels:Array(String)}, effective)" in sql
    assert "effective_kind = {labeler_kind:String}" in sql
    assert (world.page_params()["labels"], world.page_params()["labeler_kind"]) == (
        ["wrong", "unsure"],
        "person",
    )


async def test_a_list_without_notes_reads_no_note_and_marks_none_withheld(world: World) -> None:
    world.runs(_page()).rows(_answer(), _label("ada@example.com", "wrong", note=NOTE))
    listed = await world.list()
    sql = world.ch.statements(ROWS_SQL)[-1].sql
    assert "note != '' AS has_note" in sql and ", note\nFROM" not in sql
    [label] = listed.items[0].labels
    assert (label.note, label.note_withheld) == ("", False)

    with_notes = await world.list(include_notes=True)
    assert ", note\nFROM" in world.ch.statements(ROWS_SQL)[-1].sql
    [label] = with_notes.items[0].labels
    assert (label.note, label.note_withheld) == (NOTE, False)


@pytest.mark.parametrize(("read", "degraded"), [(False, False), (None, True)])
async def test_a_namespace_the_caller_does_not_read_withholds_the_note(
    world: World, read: bool | None, degraded: bool
) -> None:
    world.reach[READ] = read
    world.runs(_page()).rows(
        _answer(),
        _label("ada@example.com", "wrong", note=NOTE),
        _label("bo@example.com", "correct", minutes=2),
    )
    listed = await world.list(include_notes=True)
    noted, plain = sorted(listed.items[0].labels, key=lambda label: label.labeler)
    assert (noted.label, noted.note, noted.note_withheld) == ("wrong", "", True)
    assert (plain.note, plain.note_withheld) == ("", False)
    marked = "identity: answer_reach_unverified" in degradations.current()
    assert marked is degraded


@pytest.mark.parametrize(
    ("include_notes", "unread", "note", "served"),
    [
        (True, None, NOTE, {HOME, OTHER, READ}),
        (True, READ, NOTE, {HOME, OTHER}),
        (True, OTHER, NOTE, {HOME}),
        (True, None, "", {HOME, OTHER}),
        (False, None, NOTE, {HOME, OTHER}),
    ],
)
async def test_the_reply_is_recorded_as_read_from_every_namespace_it_serves_from(
    world: World, include_notes: bool, unread: str | None, note: str, served: set[str]
) -> None:
    """The run's record of its reads takes the listed namespace, each shown cited item's,
    and every namespace the answer read only where a note is shown, since a note can repeat
    what the answer read there; a withheld note and a hidden item add nothing."""
    world.reach = {HOME: True, READ: True, OTHER: True} | ({unread: False} if unread else {})
    cited = (("document", OTHER, "kb://acme/invoices.md", 2, -1, 1, ""),)
    world.runs(_page()).rows(
        {**_answer(citations=cited), "namespaces_read": [HOME, READ, OTHER]},
        _label("ada@example.com", "wrong", note=note),
    )
    with request_work.collect_served() as noted:
        await world.list(include_notes=include_notes)
    assert noted.namespaces == served


async def test_reach_is_read_once_per_namespace_through_the_requests_gate(
    world: World,
) -> None:
    world.runs(_page(RUN_A), _page(RUN_B)).rows(
        _answer(RUN_A),
        _label("ada@example.com", "wrong", note=NOTE),
        _answer(RUN_B),
        _label("ada@example.com", "unsure", run=RUN_B, note=NOTE),
    )
    listed = await world.list(include_notes=True)
    assert sorted(world.checked) == [READ, HOME]
    assert [i.labels[0].note for i in listed.items] == [NOTE, NOTE]
    assert [i.namespaces_read_count for i in listed.items] == [2, 2]
    assert READ not in listed.model_dump_json()


async def test_the_label_a_run_counts_and_every_labelers_latest(world: World) -> None:
    world.runs(_page()).rows(
        _answer(),
        _label("sa:triage-bot", "wrong", labeler_kind="automation", minutes=5),
        _label("judge:jf1:" + "c" * 32, "wrong", labeler_kind="judge", minutes=7),
        _label("ada@example.com", "correct", minutes=2, closed=True),
    )
    [item] = (await world.list()).items
    assert (item.effective.label, item.effective.labeler_kind) == ("correct", "person")
    assert [(i.labeler_kind, i.label, i.closed) for i in item.labels] == [
        ("judge", "wrong", False),
        ("automation", "wrong", False),
        ("person", "correct", True),
    ]
    assert item.labels[0].fingerprint == "jf1:" + "c" * 32


async def test_a_label_counts_by_its_row_kind_as_the_statement_counts_it(world: World) -> None:
    """A judge row is the judge's whatever labeler kind it stores, and a label row of a
    labeler kind other than person or automation counts nowhere, as in the page's
    statement."""
    world.runs(_page()).rows(
        _answer(),
        {**_label("judge:jf1:" + "c" * 32, "wrong", labeler_kind="judge"), "labeler_kind": ""},
        {**_label("sa:grader", "correct", minutes=2), "labeler_kind": "judge"},
    )
    [item] = (await world.list()).items
    assert (item.effective.label, item.effective.labeler_kind) == ("wrong", "judge")
    assert [(i.labeler_kind, i.labeler) for i in item.labels] == [
        ("judge", "judge:jf1:" + "c" * 32)
    ]


@pytest.mark.parametrize(
    ("filters", "labels", "kept"),
    [
        ({"labels": ["wrong"], "labeler_kind": "person"}, [_label("ada@example.com", "wrong")], 1),
        ({}, [_label("ada@example.com", "retracted")], 0),
        ({"labels": ["wrong"]}, [_label("ada@example.com", "correct")], 0),
        (
            {"labeler_kind": "automation"},
            [
                _label("sa:triage-bot", "wrong", labeler_kind="automation"),
                _label("ada@example.com", "wrong", minutes=2),
            ],
            0,
        ),
    ],
)
async def test_a_run_whose_counted_label_left_the_filters_since_the_page_is_left_out(
    world: World, filters: dict[str, Any], labels: list[dict[str, Any]], kept: int
) -> None:
    """The page's statement kept the run as `wrong` by a person; a label or a retraction
    stored before the second read changes the label it counts, which the filters no longer
    keep, or leaves none."""
    world.runs(_page()).rows(_answer(), *labels)
    assert len((await world.list(**filters)).items) == kept


async def test_a_run_whose_answer_row_is_gone_reads_its_newest_labels_namespaces(
    world: World,
) -> None:
    world.runs(_page()).rows(
        {**_label("ada@example.com", "wrong", minutes=1), "namespaces_read": [HOME]},
        _label("bo@example.com", "wrong", minutes=3),
    )
    [item] = (await world.list()).items
    assert (item.namespaces_read_count, item.cited_items, item.cited_hidden) == (2, [], 0)


CITED = (
    ("document", HOME, "kb://acme/refunds.md", 4, 0, 1, "d-1"),
    ("memory", READ, "refunds/window", 3, -1, 1, ""),
    ("document", HOME, "kb://acme/refunds.md", 4, 2, 1, "d-1"),
    ("document", OTHER, "kb://acme/invoices.md", 2, -1, 1, ""),
)


@pytest.mark.parametrize(
    ("reach", "shown", "hidden"),
    [
        ({HOME: True, READ: True, OTHER: True}, [HOME, READ, OTHER], 0),
        ({HOME: True, READ: False, OTHER: None}, [HOME], 2),
    ],
)
async def test_a_cited_item_shows_only_in_a_namespace_the_caller_reads(
    world: World, reach: dict[str, bool | None], shown: list[str], hidden: int
) -> None:
    world.reach = reach
    world.runs(_page()).rows(_answer(citations=CITED), _label("ada@example.com", "wrong"))
    [item] = (await world.list()).items
    assert [c.namespace for c in item.cited_items] == shown
    assert item.cited_hidden == hidden
    if HOME in shown:
        assert item.cited_items[0].model_dump() == {
            "kind": "document",
            "namespace": HOME,
            "key": "kb://acme/refunds.md",
            "version": 4,
        }


def test_the_op_is_an_admins_read_kept_off_mcp() -> None:
    op = assistant_feedback_list
    assert op.required_role == Role.ADMIN and op.idempotent and not op.replays
    assert not op.row_scoped and not op.skip_namespace_authz
    # The gate refuses a token that reads below the namespace, so every caller of the
    # handler reads all of each namespace it reads.
    assert not honours_read_scope(op.name)
    assert op.name in _MCP_HIDDEN_OPS
    # A note is content: the list takes and echoes an audience.
    assert op.returns_content
    text = _INSTEAD[op.name]
    assert text.startswith(f"{OPERATOR_READ}, ")
    assert text.endswith(f". Tell the user. {_NO_WORKAROUND}")
    assert ", or " in text and "assistant.feedback" not in text


# ---- the statements, on clickhouse-local ------------------------------------------------

needs_clickhouse = pytest.mark.skipif(
    clickhouse_local.CLICKHOUSE is None, reason="needs the clickhouse binary (clickhouse-local)"
)
_COLUMNS = (
    "answered_at, ts, org, namespace, run_id, kind, labeler, labeler_kind, label, note, "
    "version, namespaces_read, citations, retention_days"
)


def _literal(at: datetime) -> str:
    """`at` as a DateTime64(3) literal."""
    return f"'{at:%Y-%m-%d %H:%M:%S}.{at.microsecond // 1000:03d}'"


def _seed(
    runs: dict[str, tuple[datetime, list[LabelRow]]], *, kind: str = "", retention_days: int = 365
) -> list[str]:
    """The table and an insert of each run, kept `retention_days`: its answer row and its
    labels as given, each a judge row when the judge gave it and a label row otherwise, or
    all of `kind`."""
    values = []
    for run, (at, labels) in runs.items():
        values.append(
            f"({_literal(at)}, {_literal(at)}, '{ORG}', '{HOME}', '{run}', 'answer', '', '', "
            f"'', '', 1, ['{HOME}', '{READ}'], [('memory', '{READ}', 'k', 3, -1, 1, '')], "
            f"{retention_days})"
        )
        values += [
            f"({_literal(at)}, {_literal(r.recorded_at)}, '{ORG}', '{HOME}', '{run}', "
            f"'{kind or ('judge' if r.labeler_kind == 'judge' else 'label')}', "
            f"'{r.labeler}', '{r.labeler_kind}', '{r.label}', '{r.note}', "
            f"{r.version}, ['{HOME}', '{READ}'], [], {retention_days})"
            for r in labels
        ]
    return [
        clickhouse_local.ddl("answer_feedback"),
        f"INSERT INTO loom.answer_feedback ({_COLUMNS}) VALUES " + ", ".join(values),
    ]


def _row(
    labeler: str, kind: str, label: str, at: datetime, version: int = 1, note: str = ""
) -> LabelRow:
    return LabelRow(
        labeler=labeler,
        labeler_kind=kind,  # type: ignore[arg-type]
        label=label,
        note=note,
        closed=False,
        version=version,
        recorded_at=at,
        fingerprint="",
    )


def _runs(now: datetime) -> dict[str, tuple[datetime, list[LabelRow]]]:
    """Runs answered in the hour before `now`, each with labels that test the precedence."""
    t = [now - timedelta(minutes=50 - i) for i in range(12)]
    return {
        "assistant-" + "1" * 32: (
            t[0],
            [
                _row("ada@example.com", "person", "correct", t[1], note="cutoff moved"),
                _row("sa:bot", "automation", "wrong", t[2]),
                _row("judge:x", "judge", "wrong", t[3]),
            ],
        ),
        "assistant-" + "2" * 32: (
            t[1],
            [
                _row("ada@example.com", "person", "correct", t[2]),
                _row("bo@example.com", "person", "wrong", t[3]),
            ],
        ),
        "assistant-" + "3" * 32: (
            t[2],
            [
                _row("ada@example.com", "person", "retracted", t[4]),
                _row("sa:bot", "automation", "partly_correct", t[3]),
            ],
        ),
        "assistant-" + "4" * 32: (t[3], [_row("judge:x", "judge", "unsure", t[4])]),
        "assistant-" + "5" * 32: (t[4], [_row("ada@example.com", "person", "retracted", t[5])]),
        "assistant-" + "6" * 32: (
            t[5],
            [
                _row("ada@example.com", "person", "correct", t[6], version=1),
                _row("bo@example.com", "person", "unsure", t[6], version=2),
            ],
        ),
    }


@pytest.fixture
def local(monkeypatch: pytest.MonkeyPatch) -> tuple[datetime, dict[str, Any]]:
    now = datetime.now(UTC).replace(tzinfo=None, microsecond=0)
    runs = _runs(now)
    monkeypatch.setattr(ch, "get_client", lambda: clickhouse_local.LocalCH(*_seed(runs)))
    return now, runs


async def _page_of(now: datetime, **kw: Any) -> list[dict[str, Any]]:
    args: dict[str, Any] = {
        "since": now - timedelta(days=1),
        "until": now + timedelta(minutes=1),
        "labels": [],
        "labeler_kind": "",
        "run_id": "",
        "after": None,
        "limit": 50,
        "retention": 365,
    }
    return await feedback_store.page_runs(ORG, HOME, **(args | kw))


@needs_clickhouse
async def test_the_page_counts_the_label_the_domain_counts(
    local: tuple[datetime, dict[str, Any]],
) -> None:
    now, runs = local
    page = await _page_of(now)
    counted = {}
    for run, (_, labels) in runs.items():
        effective = effective_label(labels)
        if effective is not None:
            counted[run] = (effective.label, effective.labeler_kind)
    assert {p["run_id"]: (p["effective"], p["effective_kind"]) for p in page} == counted
    assert [p["run_id"] for p in page] == sorted(counted, reverse=True)

    wrong = await _page_of(now, labels=["wrong"])
    assert [p["run_id"] for p in wrong] == ["assistant-" + "2" * 32]
    automation = await _page_of(now, labeler_kind="automation")
    assert [p["run_id"] for p in automation] == ["assistant-" + "3" * 32]


@needs_clickhouse
async def test_the_page_counts_a_label_row_only_as_a_persons_or_automations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC).replace(tzinfo=None, microsecond=0)
    stray = _row("sa:grader", "judge", "correct", now - timedelta(minutes=9))
    seeded = _seed({RUN_A: (now - timedelta(minutes=10), [stray])}, kind="label")
    monkeypatch.setattr(ch, "get_client", lambda: clickhouse_local.LocalCH(*seeded))
    assert await _page_of(now) == []


@needs_clickhouse
@pytest.mark.parametrize(("retention_days", "retention"), [(1, 365), (365, 1)])
async def test_a_run_past_either_retention_bound_is_neither_paged_nor_read(
    monkeypatch: pytest.MonkeyPatch, retention_days: int, retention: int
) -> None:
    """A run answered three days ago is past its own stamp's retention or the live
    setting's, and neither statement returns it; a run of the hour is within both."""
    now = datetime.now(UTC).replace(tzinfo=None, microsecond=0)
    old, fresh = now - timedelta(days=3), now - timedelta(minutes=10)
    seeded = _seed(
        {
            RUN_A: (old, [_row("ada@example.com", "person", "wrong", old + timedelta(minutes=1))]),
            RUN_B: (fresh, [_row("ada@example.com", "person", "wrong", fresh)]),
        },
        retention_days=retention_days,
    )
    monkeypatch.setattr(ch, "get_client", lambda: clickhouse_local.LocalCH(*seeded))
    page = await _page_of(now, since=now - timedelta(days=7), retention=retention)
    assert [p["run_id"] for p in page] == [RUN_B]
    rows = await feedback_store.rows_of_runs(
        ORG, HOME, [RUN_A, RUN_B], oldest=old, newest=now, include_notes=False, retention=retention
    )
    assert {r["run_id"] for r in rows} == {RUN_B}


@needs_clickhouse
async def test_the_page_reads_on_past_its_cursor_and_one_run_alone(
    local: tuple[datetime, dict[str, Any]],
) -> None:
    now, _ = local
    first = await _page_of(now, limit=2)
    rest = await _page_of(now, after=(first[-1]["answered_at"], first[-1]["run_id"]))
    whole = await _page_of(now)
    assert [p["run_id"] for p in first + rest] == [p["run_id"] for p in whole]
    one = await _page_of(now, run_id="assistant-" + "1" * 32)
    assert [p["run_id"] for p in one] == ["assistant-" + "1" * 32]


@needs_clickhouse
async def test_the_rows_of_a_page_carry_a_note_only_when_asked(
    local: tuple[datetime, dict[str, Any]],
) -> None:
    now, runs = local
    run = "assistant-" + "1" * 32
    at = runs[run][0]
    plain = await feedback_store.rows_of_runs(
        ORG, HOME, [run], oldest=at, newest=at, include_notes=False, retention=365
    )
    assert sorted(r["kind"] for r in plain) == ["answer", "judge", "label", "label"]
    assert not any("note" in r for r in plain)
    assert {r["labeler"]: r["has_note"] for r in plain if r["has_note"]} == {"ada@example.com": 1}
    noted = await feedback_store.rows_of_runs(
        ORG, HOME, [run], oldest=at, newest=at, include_notes=True, retention=365
    )
    assert {r["labeler"]: r["note"] for r in noted if r["note"]} == {
        "ada@example.com": "cutoff moved"
    }
    assert (
        await feedback_store.rows_of_runs(
            ORG,
            HOME,
            [run],
            oldest=at + timedelta(seconds=1),
            newest=now,
            include_notes=False,
            retention=365,
        )
        == []
    )
