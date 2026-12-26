"""loom.answer_feedback: an assistant answer's record and its labels
(`server.assistant.domain.feedback`, docs/architecture/assistant.md, "Answer feedback").

Every statement of the table is here. A row is inserted without `ts` and `version`: the
column defaults stamp both with the server's clock, which the erasure census compares
with when the erasure was recorded. Two rows copy a `ts`. A judge row copies its answer
row's, so the census counts it exactly when it counts the record. A close copies its
label's and writes the label's version plus one, so a newer label from the same labeler,
stamped now, still replaces it. Every read keeps a row within both retention bounds:
the live setting, so a lowered one applies at once, and the row's own stamp, so a raised
one never shows a row past it that a merge has not dropped yet.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any, Final

from server.assistant.domain.feedback import (
    EPOCH,
    REPORT_LABELS,
    AnswerRecord,
    FinishedAnswer,
)
from server.core import ch
from server.core.datetimes import naive_utc_now

TABLE: Final = "loom.answer_feedback"
# The table's migration (`schemas/migrations/*_answer_feedback.sql`, which
# tests/unit/test_answer_feedback_schema.py ties to this number): nothing writes the
# table until every live process runs it, since an older process's erasure has no step
# for it.
ANSWER_FEEDBACK_MIGRATION: Final = 442
# What every read keeps: within the live setting and the row's own stamp.
LIVE_ROWS_SQL: Final = (
    "answered_at >= now64(3) - toIntervalDay({retention:UInt16})"
    " AND toDateTime(answered_at) + toIntervalDay(retention_days) > now()"
)
# A run's rows share answered_at, so FINAL need not merge across monthly partitions.
FINAL_SETTINGS: Final = {"do_not_merge_across_partitions_select_final": 1}
# Each row names its identity and its writer; the insert refuses one without them.
REQUIRED: Final = frozenset(
    {
        "answered_at",
        "org",
        "namespace",
        "run_id",
        "kind",
        "user_id",
        "actor",
        "source_class",
        "retention_days",
    }
)

# The sort key cannot serve a run id without its namespace: `run_id_bloom_idx` reads one
# granule a part in range. `ts` is what the online judge's row copies (`answer_judge`).
_ANSWER_BY_RUN_SQL: Final = f"""
SELECT answered_at, ts, namespace, run_id, answer_sha256, namespaces_read, citations,
       audience, user_id, actor, retention_days
FROM {TABLE} FINAL
WHERE org = {{org:String}} AND run_id = {{run_id:String}} AND kind = 'answer'
  AND {LIVE_ROWS_SQL}
LIMIT 1
"""

# One labeler's label of a run, every column, as a close copies it.
_LABEL_OF_SQL: Final = f"""
SELECT *
FROM {TABLE} FINAL
WHERE org = {{org:String}} AND run_id = {{run_id:String}} AND kind = 'label'
  AND labeler = {{labeler:String}}
  AND {LIVE_ROWS_SQL}
LIMIT 1
"""

# The labels a thumbs-down sends (`domain.feedback.REPORT_LABELS`) as SQL literals: fixed
# words, never a caller's value.
_REPORT_LABELS_SQL: Final = ", ".join(f"'{label}'" for label in REPORT_LABELS)
# A label that waits for the home namespace's admins as an answer report: a person's
# thumbs-down label with a note, not closed. A condition on a column outside the sort key
# is read after FINAL merges (no `optimize_move_to_prewhere_if_final`), so a closed copy
# hides the open version it replaces: keep these in WHERE or HAVING, never in PREWHERE.
OPEN_REPORT_SQL: Final = (
    "kind = 'label' AND labeler_kind = 'person'"
    f" AND label IN ({_REPORT_LABELS_SQL})"
    " AND note != '' AND closed_at = toDateTime64(0, 3)"
)
# The worklist counts them on every admin's Review queue count. `org`, `namespace` and
# `kind` are sort-key columns every version of a row shares, so PREWHERE drops every other
# namespace's rows and this namespace's answer and judge rows after reading only those
# three columns, before FINAL merges the rest.
_OPEN_REPORTS_FROM: Final = f"""
FROM {TABLE} FINAL
PREWHERE org = {{org:String}} AND namespace = {{ns:String}} AND kind = 'label'
WHERE {OPEN_REPORT_SQL}
  AND {LIVE_ROWS_SQL}"""
_COUNT_OPEN_REPORTS_SQL: Final = f"SELECT count() AS n{_OPEN_REPORTS_FROM}"
_OPEN_REPORTS_SQL: Final = f"""
SELECT run_id, labeler, label, ts{_OPEN_REPORTS_FROM}
ORDER BY ts ASC, run_id ASC, labeler ASC
LIMIT {{limit:UInt32}}"""


# The list's runs: one row per run of a home namespace that holds a label or a judge row,
# newest first, with the label it counts by `domain.feedback.effective_label`'s precedence
# (not retracted; a person's, then automation's, then the judge's; the latest within
# each). Filters on a label read that label, so a run a person marked `correct` is never
# listed under `wrong` because automation said so. A close copies its label's `ts`, so
# the version breaks the tie. Every row of a run carries its answer's `answered_at`, so
# grouping on it keeps one row per run and lets the cursor compare stored columns. The
# PREWHERE holds sort-key columns only, as `_OPEN_REPORTS_FROM`'s does, so the answer rows,
# which carry the citations, are dropped before FINAL merges, also over the whole
# retention an `open_only` page reads.
_PERSON: Final = "kind = 'label' AND labeler_kind = 'person' AND label != 'retracted'"
_AUTOMATION: Final = "kind = 'label' AND labeler_kind = 'automation' AND label != 'retracted'"
_JUDGE: Final = "kind = 'judge' AND label != 'retracted'"
_PAGE_SELECT: Final = f"""
SELECT answered_at, run_id,
       countIf({_PERSON}) AS persons,
       argMaxIf(label, (ts, version), {_PERSON}) AS person_label,
       countIf({_AUTOMATION}) AS autos,
       argMaxIf(label, (ts, version), {_AUTOMATION}) AS auto_label,
       countIf({_JUDGE}) AS judges,
       argMaxIf(label, (ts, version), {_JUDGE}) AS judge_label,
       multiIf(persons > 0, person_label, autos > 0, auto_label,
               judges > 0, judge_label, '') AS effective,
       multiIf(persons > 0, 'person', autos > 0, 'automation',
               judges > 0, 'judge', '') AS effective_kind
FROM {TABLE} FINAL
PREWHERE org = {{org:String}} AND namespace = {{ns:String}} AND kind IN ('label', 'judge')
WHERE answered_at >= {{since:DateTime64(3)}} AND answered_at < {{until:DateTime64(3)}}
  AND {LIVE_ROWS_SQL}"""
# The optional pieces of the page, each a whole clause; every value is a parameter.
_ONE_RUN: Final = " AND run_id = {run_id:String}"
_AFTER: Final = " AND (answered_at, run_id) < ({after_at:DateTime64(3)}, {after_run:String})"
_LABELS: Final = " AND has({labels:Array(String)}, effective)"
_LABELER_KIND: Final = " AND effective_kind = {labeler_kind:String}"
_OPEN_ONLY: Final = f" AND countIf({OPEN_REPORT_SQL}) > 0"
_PAGE_ORDER: Final = """
ORDER BY answered_at DESC, run_id DESC
LIMIT {limit:UInt32}"""

# Every row of a page's runs: the answer row (its namespaces read and citations) and each
# label and judge row. The note is selected only for a list that asked for notes, so a
# list without them never returns one; `has_note` says whether there is one.
_RUN_ROWS_SELECT: Final = """
SELECT run_id, kind, labeler, labeler_kind, label, ts, version, fingerprint, closed_at,
       namespaces_read, citations, note != '' AS has_note"""
_RUN_ROWS_FROM: Final = f"""
FROM {TABLE} FINAL
WHERE org = {{org:String}} AND namespace = {{ns:String}} AND run_id IN {{runs:Array(String)}}
  AND answered_at >= {{oldest:DateTime64(3)}} AND answered_at <= {{newest:DateTime64(3)}}
  AND {LIVE_ROWS_SQL}"""


def answer_row(
    answer: FinishedAnswer,
    *,
    user_id: str,
    actor: str,
    answered_at: datetime,
    retention_days: int,
) -> dict[str, Any]:
    """The answer row: what the answer read and cited, its audience and its asker. The
    server saw the answer and nobody asserted it, so it is `observed`. Raises ValueError,
    naming no namespace, for a citation in a namespace the answer did not read: the
    namespace erasure finds every row through `namespaces_read`."""
    read = set(answer.namespaces_read)
    if any(c.namespace not in read for c in answer.citations):
        raise ValueError("a citation names a namespace the answer did not read")
    return {
        "answered_at": answered_at,
        "org": answer.org,
        "namespace": answer.home,
        "run_id": answer.run_id,
        "kind": "answer",
        "labeler": "",
        "labeler_kind": "",
        "label": "",
        "note": "",
        "answer_sha256": answer.answer_sha256,
        "fingerprint": "",
        "namespaces_read": list(answer.namespaces_read),
        "citations": [c.as_tuple() for c in answer.citations],
        "audience": answer.audience,
        "closed_at": EPOCH,
        "agent": "-",
        "user_id": user_id,
        "session_id": "-",
        "actor": actor,
        "source_class": "observed",
        "retention_days": retention_days,
    }


def label_row(
    record: AnswerRecord,
    *,
    labeler: str,
    labeler_kind: str,
    label: str,
    note: str,
    fingerprint: str,
    user_id: str,
    actor: str,
    source_class: str,
) -> dict[str, Any]:
    """One labeler's label of the run. It copies the answer's `answered_at` and
    `retention_days`, so it replaces the labeler's earlier label in the run's partition
    and expires with the run, and its hash and namespaces read. Not its citations or its
    audience, which the answer row keeps: erasing that audience user would otherwise
    delete other people's labels."""
    return {
        "answered_at": record.answered_at,
        "org": record.org,
        "namespace": record.home,
        "run_id": record.run_id,
        "kind": "label",
        "labeler": labeler,
        "labeler_kind": labeler_kind,
        "label": label,
        "note": note,
        "answer_sha256": record.answer_sha256,
        "fingerprint": fingerprint,
        "namespaces_read": list(record.namespaces_read),
        "citations": [],
        "audience": "",
        "closed_at": EPOCH,
        "agent": "-",
        "user_id": user_id,
        "session_id": "-",
        "actor": actor,
        "source_class": source_class,
        "retention_days": record.retention_days,
    }


def closed_row(label: dict[str, Any]) -> dict[str, Any]:
    """`label`, a stored label row as `label_of` read it, closed now. It keeps the label's
    `ts`, so the erasure census counts it as it counts the label, and carries the label's
    version plus one: it replaces that label, and a newer label of the same labeler, whose
    version is the time it was stored, replaces it."""
    return {**label, "closed_at": naive_utc_now(), "version": int(label["version"]) + 1}


async def insert_rows(rows: Sequence[dict[str, Any]]) -> None:
    """Insert `rows` as built; the column defaults stamp `ts` and `version` on a row that
    carries neither. A judge row carries its answer row's `ts`, and a close's copy
    (`closed_row`) carries both."""
    await ch.get_client().insert(TABLE, list(rows), required_columns=REQUIRED)


async def answer_by_run(org: str, run_id: str, *, retention: int) -> dict[str, Any] | None:
    """The answer row of `run_id` within both retention bounds, None for none. It decides
    who may act on the run, and a label sent right after the answer finished must find it,
    so it is a decision read with sequential consistency, whoever calls it."""
    with ch.own_write_reads(), ch.decision_reads():
        rows = await ch.get_client().query_all(
            _ANSWER_BY_RUN_SQL,
            params={"org": org, "run_id": run_id, "retention": retention},
            settings=dict(FINAL_SETTINGS),
        )
    return rows[0] if rows else None


async def label_of(org: str, run_id: str, labeler: str, *, retention: int) -> dict[str, Any] | None:
    """`labeler`'s label of `run_id` within both retention bounds, every column; None for
    none. It decides whether a close settles a report, so it is a decision read that
    sees the caller's own writes."""
    with ch.own_write_reads(), ch.decision_reads():
        rows = await ch.get_client().query_all(
            _LABEL_OF_SQL,
            params={"org": org, "run_id": run_id, "labeler": labeler, "retention": retention},
            settings=dict(FINAL_SETTINGS),
        )
    return rows[0] if rows else None


async def count_open_answer_reports(org: str, namespace: str, *, retention: int) -> int:
    """How many labels of `namespace`'s answers wait as answer reports (`OPEN_REPORT_SQL`)."""
    rows = await ch.get_client().query_all(
        _COUNT_OPEN_REPORTS_SQL,
        params={"org": org, "ns": namespace, "retention": retention},
        settings=dict(FINAL_SETTINGS),
    )
    return int(rows[0]["n"]) if rows else 0


async def open_answer_reports(
    org: str, namespace: str, *, limit: int, retention: int
) -> list[dict[str, Any]]:
    """At most `limit` labels of `namespace`'s answers that wait as answer reports, the
    oldest first: each its `run_id`, `labeler`, `label` and `ts`, never its note."""
    return await ch.get_client().query_all(
        _OPEN_REPORTS_SQL,
        params={"org": org, "ns": namespace, "limit": limit, "retention": retention},
        settings=dict(FINAL_SETTINGS),
    )


async def page_runs(
    org: str,
    namespace: str,
    *,
    since: datetime,
    until: datetime,
    labels: Sequence[str],
    labeler_kind: str,
    run_id: str,
    after: tuple[datetime, str] | None,
    limit: int,
    retention: int,
    open_only: bool = False,
) -> list[dict[str, Any]]:
    """At most `limit` runs of `namespace` answered in [since, until) that hold a label
    or a judge row and pass the filters, newest first, from just past `after` (the
    `answered_at` and run id of the last run read): each with its `answered_at`,
    `run_id`, `effective` label and `effective_kind`. `labels` keeps the runs whose
    effective label is one of them, `labeler_kind` the runs whose effective label is of
    that kind, `run_id` the one run; empty keeps all. `open_only` keeps the runs holding a
    label that waits as an answer report."""
    where, having = "", ""
    params: dict[str, Any] = {
        "org": org,
        "ns": namespace,
        "since": since,
        "until": until,
        "retention": retention,
        "limit": limit,
    }
    if run_id:
        where += _ONE_RUN
        params["run_id"] = run_id
    if after is not None:
        where += _AFTER
        params |= {"after_at": after[0], "after_run": after[1]}
    if labels:
        having += _LABELS
        params["labels"] = list(labels)
    if labeler_kind:
        having += _LABELER_KIND
        params["labeler_kind"] = labeler_kind
    if open_only:
        having += _OPEN_ONLY
    sql = (
        f"{_PAGE_SELECT}{where}\nGROUP BY answered_at, run_id\n"
        f"HAVING effective != ''{having}{_PAGE_ORDER}"
    )
    return await ch.get_client().query_all(sql, params=params, settings=dict(FINAL_SETTINGS))


async def rows_of_runs(
    org: str,
    namespace: str,
    run_ids: Sequence[str],
    *,
    oldest: datetime,
    newest: datetime,
    include_notes: bool,
    retention: int,
) -> list[dict[str, Any]]:
    """Every row of `run_ids` in `namespace`, answered within [oldest, newest] (a page's
    bounds, so the read touches only the parts in range); with `include_notes`, each
    row's `note` too."""
    if not run_ids:
        return []
    select = _RUN_ROWS_SELECT + (", note" if include_notes else "")
    return await ch.get_client().query_all(
        select + _RUN_ROWS_FROM,
        params={
            "org": org,
            "ns": namespace,
            "runs": list(run_ids),
            "oldest": oldest,
            "newest": newest,
            "retention": retention,
        },
        settings=dict(FINAL_SETTINGS),
    )
