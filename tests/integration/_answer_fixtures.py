"""Assistant answer records for the answer feedback tests: an answer row seeded as a
finished answer would leave it (`server.assistant.store.feedback.answer_row`), label and
judge rows seeded beside it, a label sent, a list read and a label closed over HTTP."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from server.assistant.domain.feedback import CitedItem, FinishedAnswer, answer_digest
from server.assistant.store import feedback as feedback_store
from server.memory.domain.trust import actor_for
from tests.integration._resources import past_rate_limit

RETENTION_DAYS = 365


def finished_answer(
    org: str,
    home: str,
    *,
    read: Sequence[str] = (),
    citations: Sequence[CitedItem] = (),
    audience: str = "",
    text: str = "The refund window is 30 days.",
) -> FinishedAnswer:
    """An answer asked in `home` that read `home` and `read`, with a fresh run id."""
    return FinishedAnswer(
        org=org,
        home=home,
        run_id=f"assistant-{uuid.uuid4().hex}",
        answer_sha256=answer_digest(text),
        namespaces_read=(home, *read),
        citations=tuple(citations),
        audience=audience,
    )


def seed_answer(
    ch_client: Any, answer: FinishedAnswer, *, asker: str, ago: timedelta = timedelta(0)
) -> dict[str, Any]:
    """Insert `answer`'s row as person `asker` (an email) asked it `ago`; the row as
    built."""
    row = answer_row_of(answer, asker=asker, ago=ago)
    seed_rows(ch_client, [row])
    return row


def answer_row_of(
    answer: FinishedAnswer, *, asker: str, ago: timedelta = timedelta(0)
) -> dict[str, Any]:
    """`answer`'s row as person `asker` asked it `ago`, not inserted. The time is aware,
    since the raw client would read a naive one in the host's zone."""
    return feedback_store.answer_row(
        answer,
        user_id=asker,
        actor=actor_for(asker, is_service_account=False),
        answered_at=datetime.now(UTC) - ago,
        retention_days=RETENTION_DAYS,
    )


def label_of(
    answer_row: dict[str, Any],
    labeler: str,
    label: str,
    *,
    labeler_kind: str = "person",
    note: str = "",
    after: timedelta = timedelta(seconds=1),
) -> dict[str, Any]:
    """The row of `labeler`'s label of the answer `answer_row` stored `after` the answer, as
    the submit and the online judge write theirs, not inserted."""
    person = labeler_kind == "person"
    return {
        **answer_row,
        "ts": answer_row["answered_at"] + after,
        "kind": "judge" if labeler_kind == "judge" else "label",
        "labeler": labeler,
        "labeler_kind": labeler_kind,
        "label": label,
        "note": note,
        "citations": [],
        "audience": "",
        "user_id": labeler if person else "-",
        "actor": actor_for(labeler, is_service_account=not person),
        "source_class": "asserted" if person else "derived",
    }


def seed_rows(ch_client: Any, rows: Sequence[dict[str, Any]]) -> None:
    """Insert `rows` in one block; every row has the first row's columns."""
    columns = list(rows[0])
    ch_client.insert(
        feedback_store.TABLE, [[r[c] for c in columns] for r in rows], column_names=columns
    )


async def submit_label(
    client: httpx.AsyncClient,
    token: str,
    org: str,
    run_id: str,
    label: str,
    note: str | None = None,
    *,
    on_behalf_of: str = "",
) -> httpx.Response:
    """`assistant.feedback.submit` of `label` on `run_id`, as `token`, acting for
    `on_behalf_of` when one is named."""
    body: dict[str, Any] = {"org": org, "run_id": run_id, "label": label}
    if note is not None:
        body["note"] = note
    headers = {"Authorization": f"Bearer {token}"}
    if on_behalf_of:
        headers["X-Loom-On-Behalf-Of"] = on_behalf_of
    return await past_rate_limit(
        lambda: client.post("/v1/assistant.feedback.submit", json=body, headers=headers)
    )


def rows_of(ch_client: Any, org: str, run_id: str) -> list[dict[str, Any]]:
    """The run's rows as merged, answer row first, then labels by labeler: every column
    a row builder sets, the two times as milliseconds since the epoch, so the server's
    time zone does not change them, and each citation as its stored tuple."""
    result = ch_client.query(
        "SELECT toUnixTimestamp64Milli(answered_at) AS answered_ms, kind, labeler,"
        " labeler_kind, label, criteria, note, answer_sha256, fingerprint, namespaces_read,"
        " citations, audience, toUnixTimestamp64Milli(closed_at) AS closed_ms, agent,"
        " namespace, user_id, session_id, actor, source_class, retention_days"
        f" FROM {feedback_store.TABLE} FINAL"
        " WHERE org = {org:String} AND run_id = {run_id:String} ORDER BY kind, labeler",
        parameters={"org": org, "run_id": run_id},
    )
    rows = [dict(zip(result.column_names, r, strict=True)) for r in result.result_rows]
    for row in rows:
        # A named tuple reads as a dict of its fields, in the column's order.
        row["citations"] = [
            tuple(c.values() if isinstance(c, dict) else c) for c in row["citations"]
        ]
    return rows


def stored_label(ch_client: Any, org: str, run_id: str, labeler: str) -> dict[str, Any] | None:
    """`labeler`'s label of the run as merged, every column; None for none."""
    result = ch_client.query(
        f"SELECT * FROM {feedback_store.TABLE} FINAL WHERE org = {{org:String}}"
        " AND run_id = {run_id:String} AND kind = 'label' AND labeler = {labeler:String}",
        parameters={"org": org, "run_id": run_id, "labeler": labeler},
    )
    rows = [dict(zip(result.column_names, r, strict=True)) for r in result.result_rows]
    return rows[0] if rows else None


async def list_answers(
    client: httpx.AsyncClient, token: str, org: str, namespace: str, **body: Any
) -> httpx.Response:
    """`assistant.feedback.list` of `namespace`, as `token`."""
    headers = {"Authorization": f"Bearer {token}"}
    sent = {"org": org, "namespace": namespace, **body}
    return await past_rate_limit(
        lambda: client.post("/v1/assistant.feedback.list", json=sent, headers=headers)
    )


async def close_label(
    client: httpx.AsyncClient, token: str, org: str, run_id: str, labeler: str
) -> httpx.Response:
    """`assistant.feedback.close` of `labeler`'s label on `run_id`, as `token`."""
    body = {"org": org, "run_id": run_id, "labeler": labeler}
    headers = {"Authorization": f"Bearer {token}"}
    return await past_rate_limit(
        lambda: client.post("/v1/assistant.feedback.close", json=body, headers=headers)
    )


async def answer_reports(
    client: httpx.AsyncClient, token: str, org: str, namespace: str, **body: Any
) -> httpx.Response:
    """`namespace.worklist` of `namespace`'s answer reports, as `token`, read after the
    caller's own writes."""
    headers = {"Authorization": f"Bearer {token}"}
    sent = {"org": org, "namespace": namespace, "kinds": ["answer_report"], "fresh": True}
    return await past_rate_limit(
        lambda: client.post("/v1/namespace.worklist", json={**sent, **body}, headers=headers)
    )
