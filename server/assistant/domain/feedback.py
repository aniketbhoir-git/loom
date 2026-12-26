"""Labels on an assistant answer's run, and the record they rest on: what a finished
answer leaves (its text's hash, the namespaces it read, the items it cited, its
audience), who labels it and with what, which label a run counts and who may read its
notes. Pure: the store builds the rows, the app layer decides who may label and list
(docs/architecture/assistant.md, "Answer feedback")."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Literal

from server.core.principals import EVERYONE, PUBLIC

AnswerLabel = Literal["correct", "partly_correct", "wrong", "unsure", "retracted"]
LabelerKind = Literal["person", "automation"]
# Who gave a label, the online judge included, in the order a label counts.
EffectiveKind = Literal["person", "automation", "judge"]
# An answer's run id, as the native runtime names it (`agent.State.run_id`).
RUN_ID_PATTERN: Final = r"^assistant-[0-9a-f]{32}$"
MAX_CITED_ITEMS: Final = 64  # not a setting: bounds one answer row's array
# not a setting: the request schema's `maxLength` on a note, and the ceiling of
# answer_feedback_note_chars, the setting that lowers it
MAX_NOTE_CHARS: Final = 8000
EPOCH: Final = datetime(1970, 1, 1)  # closed_at of an open label
# not a setting: the list's default window before `until`, which the request schema's
# description of `since` states as 30 days; a caller widens it with `since`
LIST_WINDOW_DAYS: Final = 30
MAX_LIST_LIMIT: Final = 200  # not a setting: the most answers one list page holds
MAX_DRAFTS_PER_LABEL: Final = 16  # not a setting: bounds one label's report writes
# The labels a thumbs-down sends: with a note, each one waits for the home namespace's
# admins as an answer report. The store's `OPEN_REPORT_SQL` writes them as literals, so
# each is a plain word.
REPORT_LABELS: Final = ("wrong", "partly_correct", "unsure")
# A person's label outranks automation's, which outranks the judge's.
_RANK: Final[Mapping[str, int]] = {"person": 3, "automation": 2, "judge": 1}


@dataclass(frozen=True, slots=True)
class CitedItem:
    """One memory or document an answer cited that one of its reads verified."""

    kind: Literal["document", "memory"]
    namespace: str
    item_key: str  # memory key, or document source URI
    version: int  # memory version, or document revision; 0 unknown
    chunk_idx: int  # -1 for a whole item or a memory
    verified: bool
    doc_id: str = ""  # the copy knowledge.get served; '' when found by search only

    def as_tuple(self) -> tuple[str, str, str, int, int, int, str]:
        """The stored tuple, in the column's field order."""
        return (
            self.kind,
            self.namespace,
            self.item_key,
            self.version,
            self.chunk_idx,
            int(self.verified),
            self.doc_id,
        )


@dataclass(frozen=True, slots=True)
class FinishedAnswer:
    """What an answer that ended leaves to be recorded."""

    org: str
    home: str
    run_id: str
    answer_sha256: str
    namespaces_read: tuple[str, ...]  # home first
    citations: tuple[CitedItem, ...]  # at most MAX_CITED_ITEMS
    audience: str  # the audience principal; '' when it read as the asker


@dataclass(frozen=True, slots=True)
class AnswerRecord:
    """An answer row as stored: what a label is checked against and copies, and the items
    the answer cited, on which a person's `wrong` files review drafts. A label keeps no
    citation."""

    org: str
    home: str
    run_id: str
    answered_at: datetime
    answer_sha256: str
    namespaces_read: tuple[str, ...]
    citations: tuple[CitedItem, ...]
    audience: str
    user_id: str
    actor: str
    retention_days: int


def answer_digest(text: str) -> str:
    """SHA-256 hex of the answer text as streamed (UTF-8)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def audience_admits(audience: str, principals: frozenset[str]) -> bool:
    """Whether a caller holding `principals` is in `audience`. '' admits nobody (the
    answer read as its asker); `everyone` and `public` admit any caller of the org;
    `group:G` and `user:S` admit a caller holding that principal."""
    if not audience:
        return False
    return audience in (EVERYONE, PUBLIC) or audience in principals


@dataclass(frozen=True, slots=True)
class LabelRow:
    """One labeler's latest label of a run, or the online judge's."""

    labeler: str
    labeler_kind: EffectiveKind  # a judge row reads 'judge'
    label: str
    note: str
    closed: bool
    version: int
    recorded_at: datetime  # the row's `ts`
    fingerprint: str


def effective_label(rows: Sequence[LabelRow]) -> LabelRow | None:
    """The label a run counts: among the rows not `retracted`, the highest class (person,
    then automation, then judge), and within it the latest `recorded_at`, then the highest
    version (a close copies its label's `ts`). None when every row is retracted or there
    is none. The rows are already one per labeler."""
    return max(
        (r for r in rows if r.label != "retracted"),
        key=lambda r: (_RANK[r.labeler_kind], r.recorded_at, r.version),
        default=None,
    )


def note_visible(
    *, admin_of_home: bool, reach: Mapping[str, bool | None], namespaces_read: Sequence[str]
) -> bool:
    """Whether a caller may read the notes on a run: they administer its home namespace and
    `reach` says True for every namespace the answer read. A name missing from `reach`, or
    one whose check could not be verified (None), withholds the notes."""
    return admin_of_home and all(reach.get(n) is True for n in namespaces_read)


def opens_answer_report(*, labeler_kind: str, label: str, has_note: bool, closed: bool) -> bool:
    """Whether a label waits for the home namespace's admins as an answer report: a
    person's `wrong`, `partly_correct` or `unsure` with a note, not closed."""
    return labeler_kind == "person" and label in REPORT_LABELS and has_note and not closed


def draft_targets(citations: Sequence[CitedItem]) -> list[CitedItem]:
    """The cited items a person's `wrong` files a review draft on: each verified item at a
    known version once, in citation order, at most `MAX_DRAFTS_PER_LABEL`."""
    targets: dict[tuple[str, str, str, int], CitedItem] = {}
    for c in citations:
        if c.verified and c.version > 0:
            targets.setdefault((c.kind, c.namespace, c.item_key, c.version), c)
            if len(targets) == MAX_DRAFTS_PER_LABEL:
                break
    return list(targets.values())


def answer_problem(run_id: str, item: CitedItem) -> str:
    """The problem text of a review draft on `item`: the label, the run and where a note
    can be read. It never holds the note, and never names the namespace the answer was
    asked in, which an admin of the cited item's namespace may not read."""
    what = "revision" if item.kind == "document" else "version"
    return (
        f"A person labelled an assistant answer wrong (run {run_id}); the answer cited "
        f"this {item.kind} at {what} {item.version}. A note the person wrote, if any, is "
        "in the Review queue, Reports, Answers view of the namespace the answer was asked "
        "in, for that namespace's admins."
    )
