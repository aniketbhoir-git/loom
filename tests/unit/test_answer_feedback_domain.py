"""The pure parts of answer feedback: who an answer's audience admits, the answer's hash,
a cited item's stored tuple, the run id an answer carries, the label a run counts, who
may read its notes, which label waits as an answer report and what a person's `wrong`
files a review draft on, with which words."""

from __future__ import annotations

import itertools
import re
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from server.assistant.app.agent import State
from server.assistant.domain.feedback import (
    MAX_DRAFTS_PER_LABEL,
    REPORT_LABELS,
    RUN_ID_PATTERN,
    CitedItem,
    LabelRow,
    answer_digest,
    answer_problem,
    audience_admits,
    draft_targets,
    effective_label,
    note_visible,
    opens_answer_report,
)
from server.knowledge.domain import reports as report_rules

ROOT = Path(__file__).resolve().parents[2]
[MIGRATION] = (ROOT / "schemas/migrations").glob("*_answer_feedback.sql")
DDL = MIGRATION.read_text()


@pytest.mark.parametrize(
    ("audience", "held", "admits"),
    [
        ("", frozenset({"user:ada", "group:support"}), False),
        ("everyone", frozenset(), True),
        ("public", frozenset(), True),
        ("group:support", frozenset({"user:ada", "group:support"}), True),
        ("group:support", frozenset({"user:ada", "group:sales"}), False),
        ("user:ada", frozenset({"user:ada"}), True),
        ("user:ada", frozenset({"user:bo"}), False),
    ],
)
def test_an_audience_admits_only_a_caller_holding_it(
    audience: str, held: frozenset[str], admits: bool
) -> None:
    assert audience_admits(audience, held) is admits


def test_the_answer_digest_is_the_sha256_of_its_utf8_text() -> None:
    assert answer_digest("abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
    assert answer_digest("é") != answer_digest("e")


def test_a_cited_items_tuple_follows_the_columns_field_order() -> None:
    block = re.search(r"`citations` Array\(Tuple\((.*?)\)\) DEFAULT", DDL, re.S)
    assert block, "the citations column is not an array of tuples"
    fields = [line.strip().split()[0] for line in block[1].split(",") if line.strip()]
    item = CitedItem("document", "support", "kb://acme/refunds.md", 4, 2, True, "d-1")
    assert fields == [
        "kind",
        "namespace",
        "item_key",
        "version",
        "chunk_idx",
        "verified",
        "doc_id",
    ]
    assert item.as_tuple() == ("document", "support", "kb://acme/refunds.md", 4, 2, 1, "d-1")
    assert CitedItem("memory", "support", "refunds/window", 3, -1, False).as_tuple()[-2:] == (
        0,
        "",
    )


def test_the_run_id_pattern_takes_an_answers_run_id_only() -> None:
    assert re.fullmatch(RUN_ID_PATTERN.strip("^$"), State().run_id)
    for other in ("assistant-x", "run:r1", "assistant-" + "0" * 31, "Assistant-" + "0" * 32):
        assert not re.fullmatch(RUN_ID_PATTERN.strip("^$"), other), other


AT = datetime(2026, 3, 1, 12, 0)


def _row(labeler_kind: str, label: str, *, minutes: int = 0, version: int = 1) -> LabelRow:
    """A label `minutes` after AT; each row its own labeler."""
    return LabelRow(
        labeler=f"{labeler_kind}-{minutes}-{version}",
        labeler_kind=labeler_kind,  # type: ignore[arg-type]
        label=label,
        note="",
        closed=False,
        version=version,
        recorded_at=AT + timedelta(minutes=minutes),
        fingerprint="",
    )


def test_a_persons_label_outranks_automation_and_the_judge() -> None:
    person = _row("person", "correct")
    rows = [_row("automation", "wrong", minutes=5), _row("judge", "wrong", minutes=9), person]
    assert effective_label(rows) == person


def test_of_two_persons_the_later_label_counts() -> None:
    later = _row("person", "wrong", minutes=3)
    assert effective_label([_row("person", "correct", minutes=1), later]) == later


def test_a_retracted_label_drops_its_person_and_automation_then_counts() -> None:
    automation = _row("automation", "partly_correct")
    rows = [_row("person", "retracted", minutes=4), automation, _row("judge", "wrong")]
    assert effective_label(rows) == automation


def test_every_label_retracted_or_none_counts_nothing() -> None:
    assert effective_label([_row("person", "retracted"), _row("automation", "retracted")]) is None
    assert effective_label([]) is None


def test_a_tie_on_the_time_breaks_on_the_version() -> None:
    newer = _row("person", "wrong", version=2)
    assert effective_label([_row("person", "correct", version=1), newer]) == newer
    assert effective_label([newer, _row("person", "correct", version=1)]) == newer


@pytest.mark.parametrize(
    ("admin", "reach", "visible"),
    [
        (True, {"support": True, "policies": True}, True),
        (True, {"support": True, "policies": False}, False),
        (True, {"support": True, "policies": None}, False),
        (True, {"support": True}, False),
        (False, {"support": True, "policies": True}, False),
    ],
)
def test_a_note_shows_only_to_an_admin_who_reads_every_namespace_read(
    admin: bool, reach: dict[str, bool | None], visible: bool
) -> None:
    assert (
        note_visible(admin_of_home=admin, reach=reach, namespaces_read=["support", "policies"])
        is visible
    )


def test_an_answer_that_read_nothing_shows_its_notes_to_an_admin() -> None:
    assert note_visible(admin_of_home=True, reach={}, namespaces_read=[])


@pytest.mark.parametrize(
    ("labeler_kind", "label", "has_note", "closed"),
    list(
        itertools.product(
            ("person", "automation", "judge"),
            ("wrong", "partly_correct", "unsure", "correct", "retracted"),
            (True, False),
            (True, False),
        )
    ),
)
def test_only_a_persons_open_thumbs_down_with_a_note_waits(
    labeler_kind: str, label: str, has_note: bool, closed: bool
) -> None:
    waits = (
        labeler_kind == "person"
        and label in ("wrong", "partly_correct", "unsure")
        and has_note
        and not closed
    )
    assert (
        opens_answer_report(
            labeler_kind=labeler_kind, label=label, has_note=has_note, closed=closed
        )
        is waits
    )


def test_each_label_that_waits_is_a_plain_word_the_statements_can_quote() -> None:
    # The store writes each one into its statements as a literal (`OPEN_REPORT_SQL`).
    assert all(re.fullmatch(r"[a-z_]+", label) for label in REPORT_LABELS)


def _cited(key: str, version: int = 3, *, verified: bool = True, chunk: int = -1) -> CitedItem:
    return CitedItem("document", "policies", key, version, chunk, verified, "d-1")


def test_a_wrong_drafts_each_verified_known_version_once_in_citation_order() -> None:
    first = _cited("kb://acme/refunds.md", chunk=2)
    cited = [
        first,
        _cited("kb://acme/refunds.md", chunk=5),
        _cited("kb://acme/unknown.md", version=0),
        _cited("kb://acme/unchecked.md", verified=False),
        _cited("kb://acme/refunds.md", version=4),
        CitedItem("memory", "policies", "kb://acme/refunds.md", 3, -1, True),
    ]
    assert draft_targets(cited) == [first, cited[4], cited[5]]


def test_one_wrong_drafts_at_most_the_cap() -> None:
    cited = [_cited(f"kb://acme/{n}.md") for n in range(MAX_DRAFTS_PER_LABEL + 4)]
    assert draft_targets(cited) == cited[:MAX_DRAFTS_PER_LABEL] and MAX_DRAFTS_PER_LABEL == 16


@pytest.mark.parametrize(
    ("item", "words"),
    [
        (_cited("kb://acme/refunds.md", version=4), "this document at revision 4"),
        (
            CitedItem("memory", "policies", "refunds/window", 7, -1, True),
            "this memory at version 7",
        ),
    ],
)
def test_a_drafts_problem_names_the_run_and_the_answers_view_and_no_namespace(
    item: CitedItem, words: str
) -> None:
    run = "assistant-" + "a" * 32
    text = answer_problem(run, item)
    assert report_rules.check_problem(text) == text
    assert f"(run {run})" in text and words in text
    assert "Review queue, Reports, Answers" in text
    assert "policies" not in text and "support" not in text
