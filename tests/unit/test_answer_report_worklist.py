"""The `answer_report` worklist kind: a person's label other than `correct`, with a note,
not closed, waits for the admins of the answer's namespace. The kind's row in the table,
its lister (a count, the oldest first, never the note), and the statements, which read
the waiting labels after FINAL so a closed copy hides the label it closed: on
clickhouse-local where it is installed, CH-free otherwise."""

from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from server.assistant.app import feedback
from server.assistant.domain.feedback import (
    EPOCH,
    REPORT_LABELS,
    AnswerRecord,
    opens_answer_report,
)
from server.assistant.store import feedback as feedback_store
from server.core import ch
from server.memory.app import worklist as worklist_app
from server.memory.domain.worklist import ANSWER_REPORT, KINDS, Caller
from server.settings import settings
from tests.unit import clickhouse_local
from tests.unit.ch_fake import RecordingCH

ORG, HOME = "acme", "support"
RUN_A, RUN_B, RUN_C, RUN_D = ("assistant-" + c * 32 for c in "abcd")
AT = datetime(2026, 3, 1, 12, 0)
RETENTION = 90


def test_the_kind_waits_after_the_reports_for_an_admin_who_closes_it() -> None:
    names = [k.kind for k in KINDS]
    assert names.index(ANSWER_REPORT) == names.index("report") + 1
    kind = KINDS[names.index(ANSWER_REPORT)]
    assert (kind.settle_op, kind.settle_role, kind.listing_role, kind.row) == (
        "assistant.feedback.close",
        "admin",
        "admin",
        False,
    )
    assert all(words in kind.reason for words in ("wrong, partly correct or unsure", "note"))


def test_the_lister_is_shared_by_every_admin_it_answers() -> None:
    assert worklist_app.LISTERS[ANSWER_REPORT] is feedback.answer_reports_waiting
    assert ANSWER_REPORT in worklist_app.ANY_CALLER


class _Unread:
    """A caller no lister of the kind may read: every admin is answered the same."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"the lister read its caller's {name}")


def _waiting(run: str, labeler: str, label: str, minutes: int) -> dict[str, Any]:
    return {
        "run_id": run,
        "labeler": labeler,
        "label": label,
        "ts": AT + timedelta(minutes=minutes),
    }


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> RecordingCH:
    monkeypatch.setattr(settings, "answer_feedback_retention_days", RETENTION)
    rows = [_waiting(RUN_A, "ada@example.com", "wrong", 1), _waiting(RUN_B, "bo", "unsure", 2)]
    recording = (
        RecordingCH()
        .on("SELECT count() AS n", [{"n": 7}])
        .on("SELECT run_id, labeler, label, ts", rows)
    )
    recording.install(monkeypatch)
    return recording


async def test_a_count_only_read_counts_and_lists_nothing(recorded: RecordingCH) -> None:
    caller: Any = _Unread()
    assert await feedback.answer_reports_waiting(ORG, HOME, 0, caller) == (7, False, [])
    (count,) = recorded.statements("FROM loom.answer_feedback")
    assert count.params == {"org": ORG, "ns": HOME, "retention": RETENTION}


async def test_an_entry_names_the_run_and_the_labeler_and_never_the_note(
    recorded: RecordingCH,
) -> None:
    total, capped, entries = await feedback.answer_reports_waiting(
        ORG, HOME, 2, Caller("admin", "cy")
    )
    assert (total, capped) == (7, False)
    assert [
        (e.kind, e.target_kind, e.target_key, e.agent, e.ref, e.revision, e.state, e.label)
        for e in entries
    ] == [
        (ANSWER_REPORT, "answer", RUN_A, "-", "ada@example.com", None, "open", "wrong"),
        (ANSWER_REPORT, "answer", RUN_B, "-", "bo", None, "open", "unsure"),
    ]
    assert [e.waiting_since for e in entries] == [AT + timedelta(minutes=m) for m in (1, 2)]
    # The entry has no field a note could go in, and its statement reads none.
    assert "note" not in {f.name for f in dataclasses.fields(entries[0])}
    (page,) = recorded.statements("SELECT run_id, labeler, label, ts")
    assert ", note" not in page.sql.split("FROM", 1)[0]
    assert page.params["limit"] == 2


# ---- the statements, on clickhouse-local ------------------------------------------------

needs_clickhouse = pytest.mark.skipif(
    clickhouse_local.CLICKHOUSE is None, reason="needs the clickhouse binary (clickhouse-local)"
)
_COLUMNS = (
    "answered_at, ts, org, namespace, run_id, kind, labeler, labeler_kind, label, note, "
    "closed_at, version, namespaces_read, retention_days"
)


def _at(at: datetime) -> str:
    return f"'{at:%Y-%m-%d %H:%M:%S}.{at.microsecond // 1000:03d}'"


def _value(
    run: str,
    answered: datetime,
    labeler: str,
    label: str,
    *,
    kind: str = "person",
    note: str = "",
    closed: bool = False,
    version: int = 1,
    minutes: int = 1,
) -> str:
    """One label row of `run`, closed or not, as `version`."""
    ts = answered + timedelta(minutes=minutes)
    closed_at = _at(ts) if closed else "toDateTime64(0, 3)"
    return (
        f"({_at(answered)}, {_at(ts)}, '{ORG}', '{HOME}', '{run}', 'label', '{labeler}', "
        f"'{kind}', '{label}', '{note}', {closed_at}, {version}, ['{HOME}'], 365)"
    )


def _seed(now: datetime) -> tuple[list[str], dict[str, str]]:
    """Four runs answered in the hour before `now`; the labels that wait, by labeler."""
    a, b, c, d = (now - timedelta(minutes=50 - 10 * i) for i in range(4))
    values = [
        # Waits: a person's wrong with a note.
        _value(RUN_A, a, "ada", "wrong", note="cutoff moved", minutes=1),
        # Waits: a person's partly_correct with a note, the oldest label of all but ada's.
        _value(RUN_A, a, "bo", "partly_correct", note="half of it", minutes=2),
        # None waits: no note, a correct, automation's.
        _value(RUN_B, b, "cy", "unsure", minutes=1),
        _value(RUN_B, b, "dee", "correct", note="spot on", minutes=2),
        _value(RUN_B, b, "sa:bot", "wrong", kind="automation", note="bad", minutes=3),
        # Closed: its closed copy (version + 1) hides the open version it replaced.
        _value(RUN_C, c, "eve", "unsure", note="which one?", version=5, minutes=1),
        _value(RUN_C, c, "eve", "unsure", note="which one?", closed=True, version=6, minutes=1),
        # Closed, then labelled again: the newer label waits.
        _value(RUN_C, c, "fay", "wrong", note="old", version=5, minutes=2),
        _value(RUN_C, c, "fay", "wrong", note="old", closed=True, version=6, minutes=2),
        _value(RUN_C, c, "fay", "partly_correct", note="new", version=9, minutes=3),
        # Closed, and the run's only label: the run holds no label that waits.
        _value(RUN_D, d, "gus", "wrong", note="stale", version=5, minutes=1),
        _value(RUN_D, d, "gus", "wrong", note="stale", closed=True, version=6, minutes=1),
    ]
    insert = f"INSERT INTO loom.answer_feedback ({_COLUMNS}) VALUES " + ", ".join(values)
    return [clickhouse_local.ddl("answer_feedback"), insert], {
        "ada": RUN_A,
        "bo": RUN_A,
        "fay": RUN_C,
    }


@pytest.fixture
def local(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    now = datetime.now(UTC).replace(tzinfo=None, microsecond=0)
    setup, waiting = _seed(now)
    monkeypatch.setattr(ch, "get_client", lambda: clickhouse_local.LocalCH(*setup))
    return waiting


@needs_clickhouse
async def test_the_count_and_the_page_read_exactly_the_waiting_labels_oldest_first(
    local: dict[str, str],
) -> None:
    assert await feedback_store.count_open_answer_reports(ORG, HOME, retention=365) == 3
    page = await feedback_store.open_answer_reports(ORG, HOME, limit=10, retention=365)
    assert [(r["labeler"], r["run_id"], r["label"]) for r in page] == [
        ("ada", RUN_A, "wrong"),
        ("bo", RUN_A, "partly_correct"),
        ("fay", RUN_C, "partly_correct"),
    ]
    assert all(
        opens_answer_report(labeler_kind="person", label=r["label"], has_note=True, closed=False)
        for r in page
    )
    assert {r["label"] for r in page} <= set(REPORT_LABELS)
    assert len(await feedback_store.open_answer_reports(ORG, HOME, limit=1, retention=365)) == 1
    assert await feedback_store.count_open_answer_reports(ORG, "billing", retention=365) == 0


@needs_clickhouse
async def test_the_list_keeps_only_the_runs_holding_a_waiting_label(local: dict[str, str]) -> None:
    now = datetime.now(UTC).replace(tzinfo=None)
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
    every = await feedback_store.page_runs(ORG, HOME, **args)
    assert {p["run_id"] for p in every} == {RUN_A, RUN_B, RUN_C, RUN_D}
    # The PREWHERE runs before FINAL merges: a closed copy still hides the label it closed.
    waiting = await feedback_store.page_runs(ORG, HOME, **args, open_only=True)
    assert [p["run_id"] for p in waiting] == [RUN_C, RUN_A]


@needs_clickhouse
async def test_a_close_hides_the_label_and_a_newer_label_reopens_it(
    local: dict[str, str],
) -> None:
    closed = await feedback_store.label_of(ORG, RUN_C, "eve", retention=365)
    assert closed is not None and int(closed["version"]) == 6
    # clickhouse-local answers a time as its text.
    assert not str(closed["closed_at"]).startswith("1970-01-01")
    again = await feedback_store.label_of(ORG, RUN_C, "fay", retention=365)
    assert again is not None and (again["label"], int(again["version"])) == ("partly_correct", 9)
    assert await feedback_store.label_of(ORG, RUN_C, "nobody", retention=365) is None


class _TypedCH(clickhouse_local.KeptCH):
    """A kept clickhouse-local database whose insert reads each row by the table's column
    types: schema inference reads a label's empty `criteria` map as text."""

    async def insert(
        self,
        table: str,
        rows: list[dict[str, Any]],
        settings: Any = None,
        *,
        required_columns: Any = frozenset(),
    ) -> None:
        types = {c["name"]: c["type"] for c in await self.query_all(f"DESCRIBE TABLE {table}")}
        for row in rows:
            cols = ", ".join(row)
            structure = ", ".join(f"{c} {types[c]}" for c in row)
            data = json.dumps(row, default=str)
            await self.execute(
                f"INSERT INTO {table} ({cols}) SELECT {cols} "
                f"FROM format(JSONEachRow, '{structure}', $${data}$$)"
            )


@needs_clickhouse
async def test_a_close_copies_its_label_and_a_newer_label_replaces_the_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The close's round trip through the store: the label as `label_of` reads it, closed
    by `closed_row` and read back, differs only in `closed_at` and `version`; a label the
    same person sends later is stamped past the close's version and waits again, also
    when it lands between the close's read and its copy: the copy of the label it read
    never replaces the newer one."""
    kept = _TypedCH(tmp_path, clickhouse_local.ddl("answer_feedback"))
    monkeypatch.setattr(ch, "get_client", lambda: kept)
    answered = datetime.now(UTC).replace(tzinfo=None, microsecond=0) - timedelta(hours=1)
    record = AnswerRecord(
        org=ORG,
        home=HOME,
        run_id=RUN_A,
        answered_at=answered,
        answer_sha256="c" * 64,
        namespaces_read=(HOME, "policies"),
        citations=(),
        audience="",
        user_id="ada",
        actor="human:ada",
        retention_days=365,
    )

    async def label(words: str, note: str) -> dict[str, Any]:
        row = feedback_store.label_row(
            record,
            labeler="ada",
            labeler_kind="person",
            label=words,
            note=note,
            fingerprint="",
            user_id="ada",
            actor="human:ada",
            source_class="asserted",
        )
        await feedback_store.insert_rows([row])
        stored = await feedback_store.label_of(ORG, RUN_A, "ada", retention=365)
        assert stored is not None
        return stored

    opened = await label("unsure", "Which plan?")
    await feedback_store.insert_rows([feedback_store.closed_row(opened)])
    closed = await feedback_store.label_of(ORG, RUN_A, "ada", retention=365)
    assert closed is not None
    changed = ("closed_at", "version")
    assert {k: v for k, v in closed.items() if k not in changed} == {
        k: v for k, v in opened.items() if k not in changed
    }
    assert (int(closed["version"]), opened["closed_at"]) == (int(opened["version"]) + 1, EPOCH)
    assert closed["closed_at"] > EPOCH
    assert await feedback_store.count_open_answer_reports(ORG, HOME, retention=365) == 0

    again = await label("wrong", "The 15th, not the 1st.")
    assert (again["label"], again["closed_at"]) == ("wrong", EPOCH)
    assert int(again["version"]) > int(closed["version"])
    assert await feedback_store.count_open_answer_reports(ORG, HOME, retention=365) == 1

    # A close read `again`; a newer label lands before its copy does.
    newer = await label("partly_correct", "Only the annual plan.")
    await feedback_store.insert_rows([feedback_store.closed_row(again)])
    found = await feedback_store.label_of(ORG, RUN_A, "ada", retention=365)
    assert found is not None
    assert (found["label"], found["note"], found["closed_at"]) == (
        "partly_correct",
        "Only the annual plan.",
        EPOCH,
    )
    assert int(found["version"]) == int(newer["version"])
    assert await feedback_store.count_open_answer_reports(ORG, HOME, retention=365) == 1
