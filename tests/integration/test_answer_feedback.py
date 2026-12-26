"""Labels on an assistant answer's run, against a live server with auth on.

An answer row is seeded as a finished answer leaves it (`tests/integration/
_answer_fixtures.py`). The asker labels the run, and the label keeps the answer's hash
and namespaces read; a newer label replaces the labeler's earlier one. A caller who
neither asked the run, nor is in its audience, nor reads every namespace it read, a
caller of another org and a run past its retention are answered as for a run nobody
recorded. A call acting for a person labels as that person, and a bot as automation. A
lowered note bound or retention applies to the next call, and the request ledger keeps
the label and never the note. A namespace erasure removes the answer that read the
namespace with its labels and keeps an answer that did not; a user erasure removes the
user's labels, the answers they asked and an answer read for them alone. The case that
asks the assistant itself runs only where `LOOM_TEST_ASSISTANT_OFFLINE=1` states that
the server answers with its offline provider.

An admin of the home namespace lists its labelled answers: each with the label it counts,
a note only for an admin who reads every namespace the answer read, and cited items only
in namespaces the admin reads. A token bound to an audience is refused: the list cannot
keep people's notes to one.

A person's `wrong` files one open review draft on each verified item the answer cited
that still holds the cited version, in a namespace the labeler reads, and a repeat files
none. A person's thumbs-down with
a note waits in the home namespace's worklist until an admin who reads every namespace
the answer read closes it; a newer label waits again, and a user erasure of the labeler
takes their reports.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import httpx
import pytest

from server.assistant.domain.feedback import CitedItem, LabelRow, effective_label
from server.memory.domain.provenance import ANSWER_FEEDBACK_ACTOR
from server.settings import settings
from server.settings.catalog import OP_SHAPE_BUDGETS_P99_MS
from tests.integration import _knowledge_reports
from tests.integration._answer_fixtures import (
    RETENTION_DAYS,
    answer_reports,
    answer_row_of,
    close_label,
    finished_answer,
    label_of,
    list_answers,
    rows_of,
    seed_answer,
    seed_rows,
    stored_label,
    submit_label,
)
from tests.integration._audience_world import audience_world, person_token
from tests.integration._eventually import (
    acl_change_adopted_async,
    eventually,
    overrides_adopted,
)
from tests.integration._op_timing import timed_post
from tests.integration._resources import auth_on, past_rate_limit, unique_org

pytestmark = pytest.mark.asyncio

OFFLINE_SWITCH = "LOOM_TEST_ASSISTANT_OFFLINE"
# The model the offline provider answers as (server/assistant/app/service.py).
OFFLINE_MODEL = "fake-echo-1"
# Longer than the longest an answer may run: the assistant refuses a token that would
# expire before its answer could.
TOKEN_TTL_S = 2 * 3600
# A judge's fingerprint (`server.observability.judge_trust.fingerprint`), '' for none.
FINGERPRINT = re.compile(r"(?:jf1:[0-9a-f]{32})?")
NOTE_SETTING = "answer_feedback_note_chars"
RETENTION_SETTING = "answer_feedback_retention_days"


@dataclass
class World:
    """One org with a home namespace and a namespace the answer also read."""

    url: str
    org: str
    home: str
    read: str
    asker: str
    mint: Callable[..., str]
    client: httpx.AsyncClient

    def person(self, email: str, namespaces: list[str], role: str = "viewer", **kw: Any) -> str:
        return self.mint(
            org=kw.pop("org", self.org),
            namespaces=namespaces,
            roles=[role],
            subject=email,
            is_service_account=False,
            **kw,
        )

    async def erased(self, scope_type: str, scope_value: str) -> dict[str, Any]:
        """The receipt of an erasure of `scope_value`, sent again while a step left rows."""
        admin = self.mint(
            org=self.org, namespaces=["*"], roles=["org_admin", "admin"], subject="ops"
        )
        body = {
            "org": self.org,
            "scope_type": scope_type,
            "scope_value": scope_value,
            "requester": "ops@example.com",
        }
        receipt: dict[str, Any] = {}
        for _ in range(3):
            r = await past_rate_limit(
                lambda: self.client.post(
                    "/v1/erasure.request",
                    json=body,
                    headers={"Authorization": f"Bearer {admin}"},
                    timeout=180.0,
                )
            )
            assert r.status_code == 200, r.text[:400]
            receipt = r.json()
            if receipt["status"] == "completed":
                break
        assert receipt["status"] == "completed", receipt
        return receipt

    @asynccontextmanager
    async def overridden(self, name: str, value: int) -> AsyncIterator[None]:
        """The live setting `name` at `value` deployment-wide for the block, then reset."""
        operator = self.mint(org="*", roles=["platform_admin"], subject="feedback-operator")
        headers = {"Authorization": f"Bearer {operator}"}

        async def change(**body: Any) -> None:
            r = await self.client.post(
                "/v1/admin/settings.set", json={"name": name, **body}, headers=headers
            )
            assert r.status_code == 200, r.text[:400]

        await change(value=value)
        try:
            yield
        finally:
            await change(clear=True)
            await overrides_adopted()


@pytest.fixture
async def world(
    control_plane_url: str, mint_test_token: Callable[..., str]
) -> AsyncIterator[World]:
    if not await auth_on(control_plane_url):
        pytest.skip("who may label a run is decided by the token: needs a server with auth on")
    suffix = uuid.uuid4().hex[:6]
    async with httpx.AsyncClient(base_url=control_plane_url, timeout=60.0) as client:
        yield World(
            url=control_plane_url,
            org=unique_org("answer-feedback"),
            home=f"support-{suffix}",
            read=f"policies-{suffix}",
            asker=f"ada-{suffix}@example.com",
            mint=mint_test_token,
            client=client,
        )


def _missing(response: httpx.Response, run_id: str) -> tuple[int, str, str]:
    """A refusal with the run id taken out of its message."""
    detail = response.json().get("detail") or {}
    return (
        response.status_code,
        detail.get("code", ""),
        detail.get("message", "").replace(run_id, "<run>"),
    )


async def test_the_asker_labels_the_run_and_a_newer_label_replaces_the_earlier(
    world: World, ch_client: Any
) -> None:
    w = world
    cited = CitedItem("memory", w.read, "refunds/window", 3, -1, True)
    answer = finished_answer(w.org, w.home, read=[w.read], citations=[cited])
    seeded = seed_answer(ch_client, answer, asker=w.asker)
    token = w.person(w.asker, [w.home])

    first = await submit_label(w.client, token, w.org, answer.run_id, "wrong", "  Off by a week. ")
    assert first.status_code == 200, first.text[:400]
    body = first.json()
    assert (body["run_id"], body["label"], body["labeler_kind"]) == (
        answer.run_id,
        "wrong",
        "person",
    )
    assert body["recorded_at"]
    again = await submit_label(w.client, token, w.org, answer.run_id, "correct")
    assert again.status_code == 200, again.text[:400]

    async def labelled() -> list[dict[str, Any]]:
        rows = rows_of(ch_client, w.org, answer.run_id)
        return rows if [r["label"] for r in rows] == ["", "correct"] else []

    stored, label = await eventually(labelled, description="the newer label to replace")
    # The label shares its answer's time, so it stays in the run's partition and expires
    # with it.
    answered_ms = stored.pop("answered_ms")
    assert answered_ms > 0 and label.pop("answered_ms") == answered_ms
    assert stored == {
        "kind": "answer",
        "labeler": "",
        "labeler_kind": "",
        "label": "",
        "criteria": {},
        "note": "",
        "answer_sha256": answer.answer_sha256,
        "fingerprint": "",
        "namespaces_read": [w.home, w.read],
        "citations": [cited.as_tuple()],
        "audience": "",
        "closed_ms": 0,
        "agent": "-",
        "namespace": w.home,
        "user_id": w.asker,
        "session_id": "-",
        "actor": seeded["actor"],
        "source_class": "observed",
        "retention_days": RETENTION_DAYS,
    }
    assert FINGERPRINT.fullmatch(label.pop("fingerprint"))
    assert label == {
        "kind": "label",
        "labeler": w.asker,
        "labeler_kind": "person",
        "label": "correct",
        "criteria": {},
        "note": "",
        "answer_sha256": answer.answer_sha256,
        "namespaces_read": [w.home, w.read],
        "citations": [],
        "audience": "",
        "closed_ms": 0,
        "agent": "-",
        "namespace": w.home,
        "user_id": w.asker,
        "session_id": "-",
        "actor": seeded["actor"],
        "source_class": "asserted",
        "retention_days": RETENTION_DAYS,
    }


async def test_a_note_on_a_retraction_or_past_the_bound_is_refused(world: World) -> None:
    w = world
    token = w.person(w.asker, [w.home])
    run_id = f"assistant-{uuid.uuid4().hex}"
    retracted = await submit_label(w.client, token, w.org, run_id, "retracted", "why")
    assert retracted.status_code == 422, retracted.text[:400]
    assert retracted.json()["detail"]["reason"] == "note_on_retracted"
    long = await submit_label(w.client, token, w.org, run_id, "wrong", "x" * 8000)
    assert long.status_code == 422, long.text[:400]
    detail = long.json()["detail"]
    assert detail["reason"] == "note_too_long" and isinstance(detail["limit"], int), detail


async def test_assistant_feedback_submit_out_of_reach_answers_as_missing(
    world: World, ch_client: Any
) -> None:
    """A viewer of the home namespace who does not read the other namespace the answer
    read, and a caller of another org, are each answered as for a run nobody recorded,
    and nothing is stored; a viewer of both namespaces labels it."""
    w = world
    answer = finished_answer(w.org, w.home, read=[w.read])
    seed_answer(ch_client, answer, asker=w.asker)
    absent = f"assistant-{uuid.uuid4().hex}"

    home_only = w.person(f"bo-{uuid.uuid4().hex[:6]}@example.com", [w.home])
    theirs = await submit_label(w.client, home_only, w.org, answer.run_id, "wrong")
    nobody = await submit_label(w.client, home_only, w.org, absent, "wrong")
    assert theirs.status_code == nobody.status_code == 404, theirs.text[:400]
    assert _missing(theirs, answer.run_id) == _missing(nobody, absent)

    other = unique_org("answer-feedback-other")
    elsewhere = w.person(w.asker, [w.home], org=other)
    foreign = await submit_label(w.client, elsewhere, other, answer.run_id, "wrong")
    unknown = await submit_label(w.client, elsewhere, other, absent, "wrong")
    assert foreign.status_code == unknown.status_code == 404, foreign.text[:400]
    assert _missing(foreign, answer.run_id) == _missing(unknown, absent)
    assert [r["kind"] for r in rows_of(ch_client, w.org, answer.run_id)] == ["answer"]

    both = w.person(f"cy-{uuid.uuid4().hex[:6]}@example.com", [w.home, w.read])
    labelled = await submit_label(w.client, both, w.org, answer.run_id, "unsure")
    assert labelled.status_code == 200, labelled.text[:400]


async def test_a_caller_in_the_answers_audience_labels_it_without_reading_its_namespaces(
    world: World, ch_client: Any
) -> None:
    """An answer read for one user takes that user's label although they read none of its
    namespaces; a caller outside the audience who reads none of them is answered as for a
    missing run."""
    w = world
    member, outsider = (f"{n}-{uuid.uuid4().hex[:6]}@example.com" for n in ("bo", "cy"))
    answer = finished_answer(w.org, w.home, read=[w.read], audience=f"user:{member}")
    seed_answer(ch_client, answer, asker=w.asker)
    elsewhere = [f"elsewhere-{uuid.uuid4().hex[:6]}"]

    admitted = await submit_label(
        w.client, w.person(member, elsewhere), w.org, answer.run_id, "correct"
    )
    assert admitted.status_code == 200, admitted.text[:400]
    refused = await submit_label(
        w.client, w.person(outsider, elsewhere), w.org, answer.run_id, "correct"
    )
    assert refused.status_code == 404, refused.text[:400]
    assert [r["labeler"] for r in rows_of(ch_client, w.org, answer.run_id)] == ["", member]


async def test_a_call_acting_for_a_person_labels_as_that_person(
    world: World, ch_client: Any
) -> None:
    """A trusted caller acting for the asker (`X-Loom-On-Behalf-Of`) stores the label
    under the asker as their own assertion, with the actor its token gives."""
    w = world
    answer = finished_answer(w.org, w.home)
    seed_answer(ch_client, answer, asker=w.asker)
    gateway = w.mint(org=w.org, namespaces=[w.home], roles=["viewer"], subject="gateway")
    who = await w.client.get(
        "/v1/whoami",
        headers={"Authorization": f"Bearer {gateway}", "X-Loom-On-Behalf-Of": w.asker},
    )
    if who.json().get("effective_subject") != w.asker:
        pytest.skip("the server under test does not trust `gateway` (LOOM_TRUSTED_CALLERS)")

    acted = await submit_label(
        w.client, gateway, w.org, answer.run_id, "wrong", on_behalf_of=w.asker
    )
    assert acted.status_code == 200, acted.text[:400]
    assert acted.json()["labeler_kind"] == "person"
    label = rows_of(ch_client, w.org, answer.run_id)[-1]
    assert (label["labeler"], label["labeler_kind"], label["user_id"]) == (
        w.asker,
        "person",
        w.asker,
    )
    assert (label["actor"], label["source_class"]) == (f"process:{w.asker}", "asserted")


async def test_a_bot_with_no_person_behind_it_labels_as_automation(
    world: World, ch_client: Any
) -> None:
    w = world
    answer = finished_answer(w.org, w.home, read=[w.read])
    seed_answer(ch_client, answer, asker=w.asker)
    name = f"triage-{uuid.uuid4().hex[:6]}"
    bot = w.mint(org=w.org, namespaces=[w.home, w.read], roles=["viewer"], subject=name)

    labelled = await submit_label(w.client, bot, w.org, answer.run_id, "unsure")
    assert labelled.status_code == 200, labelled.text[:400]
    assert labelled.json()["labeler_kind"] == "automation"
    label = rows_of(ch_client, w.org, answer.run_id)[-1]
    principal = f"process:{name}"
    assert (label["labeler"], label["labeler_kind"], label["user_id"]) == (
        principal,
        "automation",
        "-",
    )
    assert (label["actor"], label["source_class"]) == (principal, "derived")


async def test_a_lowered_note_bound_applies_to_the_next_label(world: World, ch_client: Any) -> None:
    w = world
    answer = finished_answer(w.org, w.home)
    seed_answer(ch_client, answer, asker=w.asker)
    token = w.person(w.asker, [w.home])
    note = "Off by a week."
    bound = len(note) - 1

    async def refused() -> dict[str, Any] | None:
        r = await submit_label(w.client, token, w.org, answer.run_id, "wrong", note)
        return r.json()["detail"] if r.status_code == 422 else None

    async with w.overridden(NOTE_SETTING, bound):
        detail = await eventually(refused, description="the lowered note bound to apply")
    assert (detail["reason"], detail["limit"]) == ("note_too_long", bound), detail
    assert NOTE_SETTING in detail["message"], detail


async def test_a_run_past_its_retention_answers_as_missing(world: World, ch_client: Any) -> None:
    """A row past the retention it was written under is gone, and a lowered retention
    hides a row it no longer covers from the next call."""
    w = world
    token = w.person(w.asker, [w.home])
    expired, recent = finished_answer(w.org, w.home), finished_answer(w.org, w.home)
    seed_answer(ch_client, expired, asker=w.asker, ago=timedelta(days=400))
    seed_answer(ch_client, recent, asker=w.asker, ago=timedelta(days=11))

    gone = await submit_label(w.client, token, w.org, expired.run_id, "wrong")
    assert gone.status_code == 404, gone.text[:400]
    kept = await submit_label(w.client, token, w.org, recent.run_id, "wrong")
    assert kept.status_code == 200, kept.text[:400]

    async def hidden() -> bool:
        r = await submit_label(w.client, token, w.org, recent.run_id, "correct")
        return r.status_code == 404

    async with w.overridden(RETENTION_SETTING, 10):
        await eventually(hidden, description="the lowered retention to hide the run")


async def test_the_request_ledger_keeps_the_run_and_label_and_never_the_note(
    world: World, ch_client: Any
) -> None:
    w = world
    answer = finished_answer(w.org, w.home)
    seed_answer(ch_client, answer, asker=w.asker)
    nonce = uuid.uuid4().hex
    r = await submit_label(
        w.client, w.person(w.asker, [w.home]), w.org, answer.run_id, "wrong", f"See {nonce}."
    )
    assert r.status_code == 200, r.text[:400]

    async def ledgered() -> list[Any]:
        return list(
            ch_client.query(
                "SELECT namespace, run_id, args FROM loom.agent_events"
                " WHERE org = {org:String} AND request_id = {rid:String}"
                " AND operation = 'assistant.feedback.submit'",
                parameters={"org": w.org, "rid": r.headers["X-Request-Id"]},
            ).result_rows
        )

    [(namespace, run_id, args)] = await eventually(ledgered, description="the label's ledger row")
    assert (namespace, run_id, args.get("label")) == (w.home, answer.run_id, "wrong"), args
    assert "note" not in args and nonce not in json.dumps(args), args


async def test_a_user_erasure_removes_their_labels_answers_and_answers_read_for_them(
    world: World, ch_client: Any
) -> None:
    """The asker's label with its note, the answer they asked and an answer read for them
    alone go; another person's label on their answer stays, and the census counts none of
    the user's rows."""
    w = world
    other, third = (f"{n}-{uuid.uuid4().hex[:6]}@example.com" for n in ("vi", "wen"))
    theirs = finished_answer(w.org, w.home)
    seed_answer(ch_client, theirs, asker=w.asker)
    read_for_them = finished_answer(w.org, w.home, audience=f"user:{w.asker}")
    seed_answer(ch_client, read_for_them, asker=third)
    for who, label, note in ((w.asker, "wrong", "Off by a week."), (other, "correct", None)):
        r = await submit_label(w.client, w.person(who, [w.home]), w.org, theirs.run_id, label, note)
        assert r.status_code == 200, r.text[:400]

    receipt = await w.erased("user_id", w.asker)
    assert receipt["census"]["loom.answer_feedback"] == 0, receipt["census"]
    left = rows_of(ch_client, w.org, theirs.run_id)
    assert [(r["kind"], r["labeler"]) for r in left] == [("label", other)]
    assert rows_of(ch_client, w.org, read_for_them.run_id) == []


async def test_a_namespace_erasure_removes_the_answers_that_read_it(
    world: World, ch_client: Any
) -> None:
    """The answer that read the erased namespace goes whole, with the item it cited there
    and its label, from its home namespace too; an answer that read only its home stays."""
    w = world
    cited = CitedItem("document", w.read, "kb://acme/refunds.md", 4, 0, True, "d-7")
    reading = finished_answer(w.org, w.home, read=[w.read], citations=[cited])
    home_only = finished_answer(w.org, w.home)
    for answer in (reading, home_only):
        seed_answer(ch_client, answer, asker=w.asker)
        r = await submit_label(w.client, w.person(w.asker, [w.home]), w.org, answer.run_id, "wrong")
        assert r.status_code == 200, r.text[:400]
    assert rows_of(ch_client, w.org, reading.run_id)[0]["citations"] == [cited.as_tuple()]
    receipt = await w.erased("namespace", w.read)
    assert receipt["census"]["loom.answer_feedback"] == 0, receipt["census"]

    assert rows_of(ch_client, w.org, reading.run_id) == []
    assert [r["kind"] for r in rows_of(ch_client, w.org, home_only.run_id)] == ["answer", "label"]
    again = await submit_label(
        w.client, w.person(w.asker, [w.home]), w.org, reading.run_id, "correct"
    )
    assert again.status_code == 404, again.text[:400]


async def test_an_answer_the_assistant_finished_takes_its_askers_label(world: World) -> None:
    """The offline assistant's answer says its run takes a label, and the asker's label is
    stored."""
    if os.environ.get(OFFLINE_SWITCH) != "1":
        pytest.skip(
            f"asks the assistant a question: set {OFFLINE_SWITCH}=1 for a server whose "
            "assistant answers with its offline provider (LOOM_ASSISTANT_PROVIDER=fake)"
        )
    w = world
    viewer = w.person(w.asker, [w.home], ttl_seconds=TOKEN_TTL_S)
    admin = w.mint(org=w.org, namespaces=["*"], roles=["org_admin", "admin"], subject="ops")
    headers = {"Authorization": f"Bearer {admin}"}
    granted = await past_rate_limit(
        lambda: w.client.post(
            "/v1/grants.create",
            json={"org": w.org, "namespace": w.home, "subject": w.asker, "role": "viewer"},
            headers=headers,
        )
    )
    assert granted.status_code == 200, granted.text[:400]
    await acl_change_adopted_async()
    asked = await past_rate_limit(
        lambda: w.client.post(
            "/v1/assistant.ask",
            json={"org": w.org, "namespace": w.home, "question": "What is the refund window?"},
            headers={"Authorization": f"Bearer {viewer}"},
            timeout=180.0,
        )
    )
    assert asked.status_code == 200, asked.text[:400]
    answer = asked.json()
    assert answer["model"] == OFFLINE_MODEL, "the server's assistant is not its offline one"
    assert answer["completion"]["feedback_recorded"] is True, answer
    assert answer["completion"]["feedback_note_chars"] > 0, answer
    labelled = await submit_label(w.client, viewer, w.org, answer["run_id"], "partly_correct")
    assert labelled.status_code == 200, labelled.text[:400]


NOTE = "The refund window is 14 days for annual plans."


def _email(name: str) -> str:
    return f"{name}-{uuid.uuid4().hex[:6]}@example.com"


async def _listed(w: World, token: str, run_id: str, /, **body: Any) -> dict[str, Any]:
    """The listed item of `run_id` in the home namespace, once the list holds it; `body`
    may name the run too."""

    async def item() -> dict[str, Any]:
        r = await list_answers(w.client, token, w.org, w.home, **body)
        assert r.status_code == 200, r.text[:400]
        return next((i for i in r.json()["items"] if i["run_id"] == run_id), {})

    return await eventually(item, description="the labelled answer to be listed")


def _label_row(row: dict[str, Any]) -> LabelRow:
    """A seeded label or judge row as the domain reads it. A run's labels are stored at
    distinct times, so no version is needed to order them."""
    return LabelRow(
        labeler=row["labeler"],
        labeler_kind=row["labeler_kind"],
        label=row["label"],
        note=row["note"],
        closed=False,
        version=1,
        recorded_at=row["ts"],
        fingerprint="",
    )


async def test_a_note_shows_only_to_an_admin_who_reads_every_namespace_the_answer_read(
    world: World, ch_client: Any
) -> None:
    """An admin of the home namespace who reads the other namespace sees the note and both
    cited items; one who does not sees the label with its note withheld, the home item,
    one hidden item and no name of the other namespace."""
    w = world
    cited = [
        CitedItem("document", w.home, "kb://acme/refunds.md", 4, -1, True),
        CitedItem("document", w.read, "kb://acme/annual-plans.md", 2, -1, True),
    ]
    answer = finished_answer(w.org, w.home, read=[w.read], citations=cited)
    seed_answer(ch_client, answer, asker=w.asker)
    sent = await submit_label(
        w.client, w.person(w.asker, [w.home]), w.org, answer.run_id, "wrong", NOTE
    )
    assert sent.status_code == 200, sent.text[:400]

    reads_both = w.person(_email("a1"), [w.home, w.read], role="admin")
    seen = await _listed(w, reads_both, answer.run_id, include_notes=True)
    [label] = seen["labels"]
    assert (label["label"], label["labeler"], label["note"], label["note_withheld"]) == (
        "wrong",
        w.asker,
        NOTE,
        False,
    )
    assert [(c["namespace"], c["key"], c["version"]) for c in seen["cited_items"]] == [
        (w.home, "kb://acme/refunds.md", 4),
        (w.read, "kb://acme/annual-plans.md", 2),
    ]
    assert (seen["cited_hidden"], seen["namespaces_read_count"]) == (0, 2)

    home_only = w.person(_email("a2"), [w.home], role="admin")
    r = await list_answers(
        w.client, home_only, w.org, w.home, run_id=answer.run_id, include_notes=True
    )
    assert r.status_code == 200, r.text[:400]
    [item] = r.json()["items"]
    [label] = item["labels"]
    assert (label["label"], label["note"], label["note_withheld"]) == ("wrong", "", True)
    assert [c["namespace"] for c in item["cited_items"]] == [w.home]
    assert (item["cited_hidden"], item["namespaces_read_count"]) == (1, 2)
    assert w.read not in r.text and NOTE not in r.text


async def test_a_persons_label_counts_over_automation_and_the_judge(
    world: World, ch_client: Any
) -> None:
    w = world
    answer = finished_answer(w.org, w.home, read=[w.read])
    row = seed_answer(ch_client, answer, asker=w.asker)
    person = await submit_label(
        w.client, w.person(w.asker, [w.home]), w.org, answer.run_id, "correct"
    )
    assert person.status_code == 200, person.text[:400]
    bot = w.mint(org=w.org, namespaces=[w.home, w.read], roles=["viewer"], subject="triage-bot")
    automation = await submit_label(w.client, bot, w.org, answer.run_id, "wrong")
    assert automation.status_code == 200, automation.text[:400]
    assert automation.json()["labeler_kind"] == "automation"
    seed_rows(ch_client, [label_of(row, "judge:jf1:" + "c" * 32, "wrong", labeler_kind="judge")])

    admin = w.person(_email("admin"), [w.home], role="admin")

    async def all_three() -> dict[str, Any]:
        item = await _listed(w, admin, answer.run_id)
        return item if len(item["labels"]) == 3 else {}

    item = await eventually(all_three, description="the three labels to be listed")
    assert item["effective"] == {"label": "correct", "labeler_kind": "person"}
    assert sorted(lb["labeler_kind"] for lb in item["labels"]) == [
        "automation",
        "judge",
        "person",
    ]
    wrong = await list_answers(w.client, admin, w.org, w.home, labels=["wrong"])
    assert wrong.status_code == 200, wrong.text[:400]
    assert answer.run_id not in {i["run_id"] for i in wrong.json()["items"]}


# Labels of one run, each (labeler, kind, label), in the order they were stored.
_MIXES: list[list[tuple[str, str, str]]] = [
    [("ada", "person", "correct"), ("bot", "automation", "wrong"), ("judge", "judge", "wrong")],
    [("ada", "person", "correct"), ("bo", "person", "wrong")],
    [("bot", "automation", "partly_correct"), ("ada", "person", "retracted")],
    [("judge", "judge", "unsure")],
    [("bot", "automation", "wrong"), ("judge", "judge", "correct")],
]


async def test_every_listed_answer_counts_the_label_the_domain_counts(
    world: World, ch_client: Any
) -> None:
    """Each run is listed with the label `effective_label` gives on its seeded labels, and
    each `labels` and `labeler_kind` filter, which the page's statement applies to the label
    it computes, keeps exactly the runs whose label that is."""
    w = world
    answers, labels, counted = [], [], {}
    for i in range(20):
        row = answer_row_of(finished_answer(w.org, w.home), asker=w.asker, ago=timedelta(minutes=i))
        answers.append(row)
        seeded = [
            label_of(row, name, label, labeler_kind=kind, after=timedelta(seconds=j + 1))
            for j, (name, kind, label) in enumerate(_MIXES[i % len(_MIXES)])
        ]
        labels += seeded
        effective = effective_label([_label_row(r) for r in seeded])
        assert effective is not None
        counted[row["run_id"]] = {"label": effective.label, "labeler_kind": effective.labeler_kind}
    seed_rows(ch_client, answers)
    seed_rows(ch_client, labels)
    admin = w.person(_email("admin"), [w.home], role="admin")

    async def listed(**body: Any) -> dict[str, dict[str, str]]:
        r = await list_answers(w.client, admin, w.org, w.home, **body)
        assert r.status_code == 200, r.text[:400]
        return {i["run_id"]: i["effective"] for i in r.json()["items"]}

    async def every_run() -> dict[str, dict[str, str]]:
        runs = await listed()
        return runs if len(runs) == 20 else {}

    assert await eventually(every_run, description="the twenty runs to be listed") == counted
    for label in ("correct", "partly_correct", "wrong", "unsure"):
        kept = {run for run, e in counted.items() if e["label"] == label}
        assert set(await listed(labels=[label])) == kept, label
    for kind in ("person", "automation", "judge"):
        kept = {run for run, e in counted.items() if e["labeler_kind"] == kind}
        assert set(await listed(labeler_kind=kind)) == kept, kind


async def test_only_an_admin_of_the_namespace_lists_it(world: World, ch_client: Any) -> None:
    w = world
    answer = finished_answer(w.org, w.home)
    seed_rows(
        ch_client, [label_of(seed_answer(ch_client, answer, asker=w.asker), w.asker, "wrong")]
    )
    viewer = await list_answers(w.client, w.person(_email("viewer"), [w.home]), w.org, w.home)
    assert viewer.status_code == 403, viewer.text[:400]
    other = unique_org("answer-feedback-other")
    foreign = w.person(_email("admin"), [w.home], role="admin", org=other)
    elsewhere = await list_answers(w.client, foreign, w.org, w.home)
    assert elsewhere.status_code == 403, elsewhere.text[:400]
    assert answer.run_id not in viewer.text + elsewhere.text


async def test_a_long_list_pages_without_a_repeat(world: World, ch_client: Any) -> None:
    w = world
    answers = [
        answer_row_of(finished_answer(w.org, w.home), asker=w.asker, ago=timedelta(seconds=i))
        for i in range(120)
    ]
    seed_rows(ch_client, answers)
    seed_rows(ch_client, [label_of(row, w.asker, "unsure") for row in answers])
    admin = w.person(_email("admin"), [w.home], role="admin")

    async def pages() -> list[list[str]]:
        out, cursor = [], ""
        while True:
            r = await list_answers(w.client, admin, w.org, w.home, limit=50, cursor=cursor)
            assert r.status_code == 200, r.text[:400]
            out.append([i["run_id"] for i in r.json()["items"]])
            cursor = r.json()["next_cursor"]
            if not cursor:
                return out if sum(map(len, out)) == 120 else []

    got = await eventually(pages, description="the 120 runs to be listed")
    assert [len(p) for p in got] == [50, 50, 20]
    assert [run for p in got for run in p] == [row["run_id"] for row in answers]


async def test_an_older_answer_is_found_by_its_run_alone(world: World, ch_client: Any) -> None:
    """A run answered 40 days ago is past the default window and inside the retention: the
    list leaves it out, and a list of its run id finds it."""
    w = world
    answer = finished_answer(w.org, w.home)
    row = seed_answer(ch_client, answer, asker=w.asker, ago=timedelta(days=40))
    seed_rows(ch_client, [label_of(row, w.asker, "wrong")])
    admin = w.person(_email("admin"), [w.home], role="admin")
    found = await _listed(w, admin, answer.run_id, run_id=answer.run_id)
    assert found["effective"] == {"label": "wrong", "labeler_kind": "person"}
    default = await list_answers(w.client, admin, w.org, w.home)
    assert default.status_code == 200, default.text[:400]
    assert answer.run_id not in {i["run_id"] for i in default.json()["items"]}


async def test_a_token_bound_to_an_audience_is_refused(
    control_plane_url: str, mint_test_token: Callable[..., str], ch_client: Any
) -> None:
    """The collections' maker administers P, which everyone reads, and reads S, which no
    one else reads. On an answer of P that read S, her own token sees the note; her token
    bound to the audience everyone is refused 403 `audience_unsupported`, and the refusal
    names neither the run nor the note."""
    if not await auth_on(control_plane_url):
        pytest.skip("an audience narrows a token's reads: needs a server with auth on")
    a = audience_world(control_plane_url, mint_test_token, ch_client)
    answer = finished_answer(a.org, a.p, read=[a.s])
    row = seed_answer(ch_client, answer, asker=_email("asker"))
    seed_rows(ch_client, [label_of(row, row["user_id"], "wrong", note=NOTE)])
    async with httpx.AsyncClient(base_url=control_plane_url, timeout=60.0) as client:
        w = World(control_plane_url, a.org, a.p, a.s, "", mint_test_token, client)
        own = await _listed(w, a.token, answer.run_id, run_id=answer.run_id, include_notes=True)
        assert (own["labels"][0]["note"], own["labels"][0]["note_withheld"]) == (NOTE, False)
        bound = person_token(mint_test_token, a.org, aud_principal="everyone")
        refused = await list_answers(
            client, bound, a.org, a.p, run_id=answer.run_id, include_notes=True
        )
    assert refused.status_code == 403, refused.text[:400]
    assert refused.json()["detail"]["reason"] == "audience_unsupported"
    assert answer.run_id not in refused.text and NOTE not in refused.text


async def test_assistant_feedback_list_out_of_reach_answers_as_missing(
    world: World, ch_client: Any
) -> None:
    """An admin of another namespace listing the home namespace is refused as for a
    namespace that holds no answer, and the refusal names no run; the home namespace's
    admin lists it."""
    w = world
    answer = finished_answer(w.org, w.home)
    seed_rows(
        ch_client, [label_of(seed_answer(ch_client, answer, asker=w.asker), w.asker, "wrong")]
    )
    theirs_admin = w.person(_email("b-admin"), [w.read], role="admin")
    theirs = await list_answers(w.client, theirs_admin, w.org, w.home)
    empty = f"empty-{uuid.uuid4().hex[:6]}"
    absent = await list_answers(w.client, theirs_admin, w.org, empty)
    assert theirs.status_code == absent.status_code == 403, theirs.text[:400]

    def refusal(r: httpx.Response, namespace: str) -> tuple[str, str]:
        detail = r.json()["detail"]
        return detail["code"], detail["message"].replace(namespace, "<ns>")

    assert refusal(theirs, w.home) == refusal(absent, empty)
    assert answer.run_id not in theirs.text
    own = w.person(_email("admin"), [w.home], role="admin")
    assert (await _listed(w, own, answer.run_id))["effective"]["label"] == "wrong"


async def _call(w: World, token: str, op: str, /, **body: Any) -> dict[str, Any]:
    """`op` on the home namespace, as `token`; it must answer 200."""
    sent = {"org": w.org, "namespace": w.home, **body}
    headers = {"Authorization": f"Bearer {token}"}
    r = await past_rate_limit(lambda: w.client.post(f"/v1/{op}", json=sent, headers=headers))
    assert r.status_code == 200, f"{op}: {r.status_code} {r.text[:400]}"
    return dict(r.json())


async def _document(w: World, token: str, uri: str) -> CitedItem:
    """A document written at `uri` in the home namespace, cited as a verified read of it."""
    await _call(w, token, "knowledge.add", source_uri=uri, title="Refunds", content=NOTE)
    doc = await _call(w, token, "knowledge.get", source_uri=uri)
    return CitedItem("document", w.home, uri, doc["revision"], -1, True, doc["doc_id"])


_DRAFT_COLUMNS = (
    "namespace, target_kind, target_key, target_version, kind, state, reporter, actor,"
    " source_class, run_id"
)


async def _drafts(ch_client: Any, w: World, count: int) -> list[tuple[Any, ...]]:
    """The org's reports, in every namespace, once it holds at least `count`."""

    async def filed() -> list[tuple[Any, ...]]:
        rows = await _knowledge_reports.held(ch_client, w.org, _DRAFT_COLUMNS)
        return rows if len(rows) >= count else []

    return await eventually(filed, description=f"{count} reports to be held")


async def test_a_persons_wrong_files_a_draft_on_each_cited_item_still_at_its_version(
    world: World, ch_client: Any
) -> None:
    """Of a verified document, a verified memory, an unverified memory, a version the
    memory is not at, a document revised since the answer cited it and a memory in a
    namespace the asker does not read, a person's `wrong` files the first two as open
    drafts under the server's own actor with the labeler as reporter; a repeat files
    nothing new, and automation's `wrong` files none."""
    w = world
    writer = w.person(_email("writer"), [w.home, w.read], role="writer")
    document = await _document(w, writer, f"kb://acme/refunds-{uuid.uuid4().hex[:6]}.md")
    revised = await _document(w, writer, f"kb://acme/billing-{uuid.uuid4().hex[:6]}.md")
    await _call(
        w, writer, "knowledge.add", source_uri=revised.item_key, title="Refunds", content="Revised."
    )
    key = "refunds/window"
    await _call(w, writer, "memory.set", agent="support", memory_key=key, value=NOTE)
    fact = await _call(w, writer, "memory.get", agent="support", memory_key=key)
    memory = CitedItem("memory", w.home, key, fact["version"], -1, True)
    unverified = CitedItem("memory", w.home, "refunds/annual", 1, -1, False)
    moved = CitedItem("memory", w.home, key, fact["version"] + 1, -1, True)
    there = {"namespace": w.read, "agent": "support", "memory_key": key}
    await _call(w, writer, "memory.set", **there, value=NOTE)
    elsewhere = await _call(w, writer, "memory.get", **there)
    unread = CitedItem("memory", w.read, key, elsewhere["version"], -1, True)
    cited = [document, memory, unverified, moved, revised, unread]
    answer = finished_answer(w.org, w.home, read=[w.read], citations=cited)
    seed_answer(ch_client, answer, asker=w.asker)
    asker = w.person(w.asker, [w.home])

    first = await submit_label(w.client, asker, w.org, answer.run_id, "wrong")
    assert first.status_code == 200, first.text[:400]
    assert (first.json()["drafts_opened"], first.json()["answer_report"]) == (2, False)
    draft = ("incorrect", "open", w.asker, ANSWER_FEEDBACK_ACTOR, "derived", answer.run_id)
    # Nothing on the revised document, and nothing in the namespace the asker does not read.
    expected = [
        (w.home, "document", document.item_key, document.version, *draft),
        (w.home, "memory", key, memory.version, *draft),
    ]
    assert await _drafts(ch_client, w, 2) == expected

    again = await submit_label(w.client, asker, w.org, answer.run_id, "wrong", NOTE)
    assert again.status_code == 200, again.text[:400]
    assert (again.json()["drafts_opened"], again.json()["answer_report"]) == (2, True)
    bot = w.mint(org=w.org, namespaces=[w.home, w.read], roles=["viewer"], subject="triage-bot")
    automation = await submit_label(w.client, bot, w.org, answer.run_id, "wrong", NOTE)
    assert automation.status_code == 200, automation.text[:400]
    assert (automation.json()["drafts_opened"], automation.json()["answer_report"]) == (0, False)
    assert await _drafts(ch_client, w, 2) == expected


async def test_a_wrong_on_an_answer_citing_the_most_items_stays_in_its_budget(
    world: World, ch_client: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """A person's `wrong` on an answer that cited sixteen items, eight documents and eight
    memories, files sixteen drafts inside the submit's `drafts` budget: twenty labels, each
    on a run of its own so each files all sixteen, the slowest of them the p99. Two labels
    sent first are not timed: they warm the caches a first call pays for, which would
    otherwise decide the slowest of twenty. The timings print on a pass too, so a run's
    log holds the figure the drafts' cap is judged by."""
    w = world
    writer = w.person(_email("writer"), [w.home], role="writer")
    cited = [await _document(w, writer, f"kb://acme/page-{i}.md") for i in range(8)]
    for i in range(8):
        key = f"refunds/rule-{i}"
        await _call(w, writer, "memory.set", agent="support", memory_key=key, value=NOTE)
        fact = await _call(w, writer, "memory.get", agent="support", memory_key=key)
        cited.append(CitedItem("memory", w.home, key, fact["version"], -1, True))
    asker = w.person(w.asker, [w.home])
    warm_up, measured = 2, 20
    taken = []
    for n in range(warm_up + measured):
        answer = finished_answer(w.org, w.home, citations=cited)
        seed_answer(ch_client, answer, asker=w.asker)
        body = {"org": w.org, "run_id": answer.run_id, "label": "wrong"}
        # Only the send that was served is timed: a rate limit's wait is not the op's.
        r, ms = await timed_post(w.client, asker, "assistant.feedback.submit", body)
        assert r.status_code == 200, r.text[:400]
        assert r.json()["drafts_opened"] == 16, r.json()
        if n >= warm_up:
            taken.append(ms)
    drafts_ms = OP_SHAPE_BUDGETS_P99_MS["assistant.feedback.submit"]["drafts"]
    with capsys.disabled():
        print(f"\na wrong filing 16 drafts took {sorted(round(t) for t in taken)} ms")
    assert max(taken) <= drafts_ms * settings.latency_budget_multiplier, taken


def _waiting(body: dict[str, Any]) -> list[tuple[str, str, str]]:
    """The answer reports a worklist answer lists, each (run id, labeler, label)."""
    return [
        (e["target_key"], e["ref"], e["label"])
        for e in body["entries"]
        if e["kind"] == "answer_report"
    ]


async def _worklist(w: World, token: str, want: int, **body: Any) -> dict[str, Any]:
    """The home namespace's answer reports, once `want` of them wait."""

    async def read() -> dict[str, Any] | None:
        r = await answer_reports(w.client, token, w.org, w.home, **body)
        assert r.status_code == 200, r.text[:400]
        [kind] = r.json()["kinds"]
        return r.json() if kind["total"] == want else None

    return await eventually(read, description=f"{want} answer reports to wait")


async def test_a_thumbs_down_with_a_note_waits_until_an_admin_closes_it(
    world: World, ch_client: Any
) -> None:
    w = world
    answer = finished_answer(w.org, w.home, read=[w.read])
    seed_answer(ch_client, answer, asker=w.asker)
    asker = w.person(w.asker, [w.home])
    sent = await submit_label(w.client, asker, w.org, answer.run_id, "partly_correct", NOTE)
    assert sent.status_code == 200, sent.text[:400]
    assert (sent.json()["drafts_opened"], sent.json()["answer_report"]) == (0, True)

    admin = w.person(_email("admin"), [w.home, w.read], role="admin")
    listed = await _worklist(w, admin, 1)
    assert _waiting(listed) == [(answer.run_id, w.asker, "partly_correct")]
    [kind] = (await _worklist(w, admin, 1, count_only=True))["kinds"]
    assert (kind["settle_op"], kind["listing_role"]) == ("assistant.feedback.close", "admin")
    item = await _listed(w, admin, answer.run_id, open_only=True)
    assert item["labels"][0]["waiting"] is True

    opened = stored_label(ch_client, w.org, answer.run_id, w.asker)
    assert opened is not None
    closed = await close_label(w.client, admin, w.org, answer.run_id, w.asker)
    assert closed.status_code == 200, closed.text[:400]
    assert closed.json() == {"closed": True}
    assert _waiting(await _worklist(w, admin, 0)) == []

    async def closed_copy() -> dict[str, Any] | None:
        row = stored_label(ch_client, w.org, answer.run_id, w.asker)
        return row if row is not None and row["version"] != opened["version"] else None

    # The close copies every column of the label, its `ts` too, at the next version.
    copy = await eventually(closed_copy, description="the closed copy to be stored")
    changed = ("closed_at", "version")
    assert {k: v for k, v in copy.items() if k not in changed} == {
        k: v for k, v in opened.items() if k not in changed
    }
    assert copy["version"] == opened["version"] + 1
    assert copy["closed_at"] > opened["closed_at"]
    twice = await close_label(w.client, admin, w.org, answer.run_id, w.asker)
    assert (twice.status_code, twice.json()) == (200, {"closed": False})
    item = await _listed(w, admin, answer.run_id, run_id=answer.run_id)
    assert (item["labels"][0]["closed"], item["labels"][0]["waiting"]) == (True, False)
    page = await list_answers(w.client, admin, w.org, w.home, open_only=True)
    assert page.status_code == 200, page.text[:400]
    assert answer.run_id not in {i["run_id"] for i in page.json()["items"]}

    relabel = await submit_label(w.client, asker, w.org, answer.run_id, "unsure", "Not sure.")
    assert relabel.status_code == 200, relabel.text[:400]
    assert _waiting(await _worklist(w, admin, 1)) == [(answer.run_id, w.asker, "unsure")]


async def test_a_waiting_answer_is_listed_past_the_default_window(
    world: World, ch_client: Any
) -> None:
    """A thumbs-down with a note on a run answered 40 days ago is listed by the waiting
    answers, and by the worklist, and not by the default list."""
    w = world
    answer = finished_answer(w.org, w.home)
    row = seed_answer(ch_client, answer, asker=w.asker, ago=timedelta(days=40))
    seed_rows(ch_client, [label_of(row, w.asker, "wrong", note=NOTE)])
    admin = w.person(_email("admin"), [w.home], role="admin")
    assert (await _listed(w, admin, answer.run_id, open_only=True))["labels"][0]["waiting"]
    assert _waiting(await _worklist(w, admin, 1)) == [(answer.run_id, w.asker, "wrong")]
    default = await list_answers(w.client, admin, w.org, w.home)
    assert default.status_code == 200, default.text[:400]
    assert answer.run_id not in {i["run_id"] for i in default.json()["items"]}


async def test_a_user_erasure_of_the_labeler_takes_their_answer_reports(
    world: World, ch_client: Any
) -> None:
    """After a user erasure of the labeler, none of their answer reports waits, and the
    census counts none of their rows, the closed copy of a label included."""
    w = world
    labeler = _email("labeler")
    waiting, closed = (finished_answer(w.org, w.home) for _ in range(2))
    for answer in (waiting, closed):
        row = seed_answer(ch_client, answer, asker=w.asker)
        seed_rows(ch_client, [label_of(row, labeler, "unsure", note=NOTE)])
    admin = w.person(_email("admin"), [w.home], role="admin")
    assert len(_waiting(await _worklist(w, admin, 2))) == 2
    shut = await close_label(w.client, admin, w.org, closed.run_id, labeler)
    assert (shut.status_code, shut.json()) == (200, {"closed": True}), shut.text[:400]
    assert _waiting(await _worklist(w, admin, 1)) == [(waiting.run_id, labeler, "unsure")]

    ops = w.mint(org=w.org, namespaces=["*"], roles=["org_admin", "admin"], subject="ops")
    erased = await past_rate_limit(
        lambda: w.client.post(
            "/v1/erasure.request",
            json={
                "org": w.org,
                "scope_type": "user_id",
                "scope_value": labeler,
                "requester": "ops@example.com",
            },
            headers={"Authorization": f"Bearer {ops}"},
            timeout=180.0,
        )
    )
    assert erased.status_code == 200, erased.text[:400]
    receipt = erased.json()
    assert receipt["status"] == "completed", receipt
    assert receipt["census"]["loom.answer_feedback"] == 0, receipt["census"]
    assert _waiting(await _worklist(w, admin, 0)) == []
    for answer in (waiting, closed):
        assert [r["kind"] for r in rows_of(ch_client, w.org, answer.run_id)] == ["answer"]


async def _cli_close(
    w: World,
    token: str,
    run_id: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, str]:
    """`loom call assistant.feedback.close` on the asker's label of `run_id` as `token`,
    naming no namespace: its exit code and what it printed on standard error."""
    from loom import cli

    monkeypatch.setenv("LOOM_API_KEY", token)
    capsys.readouterr()
    argv = ["call", "assistant.feedback.close", f"run_id={run_id}", f"labeler={w.asker}"]
    # The CLI runs its own event loop.
    code = await asyncio.to_thread(cli.main, [*argv, "--org", w.org, "--server", w.url])
    return code, capsys.readouterr().err


def _said(response: httpx.Response) -> str:
    """The line `loom call` prints for the refusal `response` answers."""
    detail = response.json()["detail"]
    return f"[{detail['code']}] {detail['message']}"


async def test_a_close_needs_admin_of_the_home_namespace_and_the_notes_reach(
    world: World,
    ch_client: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A viewer of every namespace the answer read, who holds admin on none, is refused by
    the op's role gate with the same 403 for this run and for one that never ran. An admin
    of the home namespace who does not read the other one is refused without the other
    namespace's name, and a labeler with no label on the run answers as missing; an admin
    of both closes it. `loom call`, which names no namespace, is answered as HTTP is. The
    admins of another namespace or org are answered as missing in
    test_cross_principal_leakage.py."""
    w = world
    answer = finished_answer(w.org, w.home, read=[w.read])
    row = seed_answer(ch_client, answer, asker=w.asker)
    seed_rows(ch_client, [label_of(row, w.asker, "wrong", note=NOTE)])
    absent = f"assistant-{uuid.uuid4().hex}"

    viewer = w.person(_email("viewer"), [w.home, w.read])
    theirs = await close_label(w.client, viewer, w.org, answer.run_id, w.asker)
    nobody = await close_label(w.client, viewer, w.org, absent, w.asker)
    assert _missing(theirs, answer.run_id)[:2] == (403, "AUTH_INSUFFICIENT"), theirs.text[:400]
    assert _missing(theirs, answer.run_id) == _missing(nobody, absent)

    home_admin = w.person(_email("a-admin"), [w.home], role="admin")
    refused = await close_label(w.client, home_admin, w.org, answer.run_id, w.asker)
    assert refused.status_code == 403, refused.text[:400]
    assert refused.json()["detail"]["reason"] == "note_unreadable"
    assert w.read not in refused.text and NOTE not in refused.text
    code, err = await _cli_close(w, home_admin, answer.run_id, monkeypatch, capsys)
    assert code == 1 and _said(refused) in err and "reason: note_unreadable" in err, err
    assert w.read not in err and NOTE not in err
    no_label = await close_label(w.client, home_admin, w.org, answer.run_id, _email("nobody"))
    assert no_label.status_code == 404, no_label.text[:400]

    both = w.person(_email("admin"), [w.home, w.read], role="admin")
    assert _waiting(await _worklist(w, both, 1)) == [(answer.run_id, w.asker, "wrong")]
    closed = await close_label(w.client, both, w.org, answer.run_id, w.asker)
    assert (closed.status_code, closed.json()) == (200, {"closed": True}), closed.text[:400]
