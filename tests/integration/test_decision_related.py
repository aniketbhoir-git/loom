"""`memory.related` serves decisions on the real schema. A decision mined from a meeting is
written with the entities the call that mined it read in its quotes, and the entity
extractor spends no call on it; a note naming one of them, tagged by the extractor's pass,
finds the decision through `memory.related` with the trust fields the point read serves.
A decision an agent recorded has no entities: the extractor's pass tags it at a new
version that changes nothing else, so its content hash, attestation and confirmation
stand. A decision a person marked wrong, or one a later decision superseded, keeps its
entities and is retired: `memory.related` does not return it, and the pass does not tag it.
Nor does `memory.related` on a decision return a note past its validity or its expiry. An
outcome keeps the names a mined decision's quotes write.

A defect these fail on: a mined decision written without its entities, or with a name no
quote writes; an extractor that skips decision rows, reads a mined decision's text
again, or spends a call on a superseded one; a tagged version that moves the content
hash, drops the attestation or reopens the review; a related hit served without its
origin or confirmation, or one that is a retired decision or a note search no longer
serves; an outcome that drops a name only a quote writes.

The meeting, its mining and the extractor's pass run in-process; the pass's model answer
is fixed (`_FakeExtractor`), and its fresh-row read is the one it makes (the walk over
older rows is `test_repair_walk.py`'s). The reads a client makes go to the server. CI runs
the file under either memory authority (the ClickHouse parts and `integration-postgres`).
Skips without LOOM_BASE_URL and LOOM_CH_HOST.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from server.memory.domain.lineage import EXTRACTOR_AGENT
from tests.integration import _lineage as lineage
from tests.integration._resources import unique_org

pytestmark = pytest.mark.asyncio

AGENT = "planner"
NOTE = "export-owner"
NOTE_TEXT = "Ben owns the export job."
ANA = "ana@loom.test"
# What the fixed model answer names, where a value names it.
NAMES = ("ben", "friday")
# The columns a tagged version may change.
TAGGED = {"entities", "version"}

Call = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]


class _FakeExtractor:
    """The entity extractor's pass with its model answer fixed: each name of NAMES a value
    holds as a word. `sent` keeps every value the pass sent to the model."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from server.memory.workers import entity_extractor

        self.sent: list[str] = []
        self._worker = entity_extractor

        async def extract(value: str) -> entity_extractor.Named:
            self.sent.append(value)
            return entity_extractor.Named(
                [n for n in NAMES if re.search(rf"\b{n}\b", value, re.I)], {}
            )

        async def extract_batch(
            values: list[str], types: Any = ()
        ) -> list[entity_extractor.Named | None]:
            return [await extract(v) for v in values]

        async def no_walk(*_args: Any) -> None:
            return None

        monkeypatch.setattr(entity_extractor, "_extract", extract)
        monkeypatch.setattr(entity_extractor, "_extract_batch", extract_batch)
        monkeypatch.setattr(entity_extractor, "_fill_backlog", no_walk)
        # The heal re-emits mirror rows of every org: the pass stays inside the test's.
        monkeypatch.setattr(entity_extractor, "_heal_due", lambda now=None: False)

    async def run(self, org: str, namespace: str) -> None:
        """One pass over the namespace; it writes what it extracted, with no failure. Under
        the Postgres authority the pass reads, and the reads after it serve, ClickHouse's
        copy of memory: each waits until it holds every revision the namespace committed."""
        cfg = self._worker.EntityExtractorConfig(org_filter=org, namespace_filter=namespace)
        await lineage.projected(org, namespace)
        result = await self._worker.run_pass(cfg)
        assert not result.failures and not result.parse_failures, result
        await lineage.projected(org, namespace)


@pytest.fixture
async def org(ch_client: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    """A fresh org, with this process's client connected and the fake model chosen on
    purpose (the decision extractor refuses one it fell back to)."""
    from server.core.ch import get_client
    from server.settings import Settings, settings

    await get_client().connect()
    monkeypatch.setattr(settings, "llm_provider", "fake")
    monkeypatch.setattr(Settings, "llm_provider_inferred", lambda self: False)
    return unique_org("decision-related")


@pytest.fixture
def extractor(monkeypatch: pytest.MonkeyPatch) -> _FakeExtractor:
    return _FakeExtractor(monkeypatch)


@asynccontextmanager
async def _caller(base: str, token: str, org: str) -> AsyncIterator[Call]:
    """A call of an op over HTTP as `token`, inside the org; it asserts a 200."""
    async with httpx.AsyncClient(
        base_url=base, headers={"Authorization": f"Bearer {token}"}, timeout=120
    ) as client:

        async def call(op: str, body: dict[str, Any]) -> dict[str, Any]:
            r = await client.post(f"/v1/{op}", json={"org": org, **body})
            assert r.status_code == 200, f"{op}: {r.status_code} {r.text[:500]}"
            out: dict[str, Any] = r.json()
            return out

        yield call


def _person(org: str, namespace: str, subject: str) -> str:
    """A signed-in person's token: their memory.verify confirms a decision."""
    from server.auth.jwt import mint_token

    return mint_token(
        subject=subject,
        org=org,
        namespaces=[namespace],
        roles=["writer"],
        ttl_seconds=600,
        is_service_account=False,
    )


async def _head(org: str, namespace: str, agent: str, key: str) -> dict[str, Any]:
    """The key's head as ClickHouse holds it, every column, once it holds every revision
    the namespace committed."""
    from server.core.ch import get_client

    await lineage.projected(org, namespace)
    row = await get_client().query_one(
        """SELECT * FROM loom.memory FINAL
        WHERE org = {org:String} AND namespace = {ns:String} AND agent = {agent:String}
          AND user_id = '-' AND session_id = '-' AND memory_key = {key:String}""",
        {"org": org, "ns": namespace, "agent": agent, "key": key},
    )
    assert row is not None, key
    return dict(row)


def _trust(row: dict[str, Any]) -> dict[str, Any]:
    return {k: row[k] for k in ("origin", "confirmation", "check_flags")}


async def _record(call: Call, namespace: str, scenario: str, **body: Any) -> str:
    """decision.record of the export's ship day, naming Ben and Friday; its key."""
    out = await call(
        "decision.record",
        {
            "namespace": namespace,
            "agent": AGENT,
            "category": "release",
            "scenario": scenario,
            "reasoning": "Ben needs a day of soak before the customer demo.",
            "outcome": "ship the export on Friday",
            **body,
        },
    )
    return str(out["memory_key"])


async def _write_note(
    call: Call, namespace: str, key: str = NOTE, value: str = NOTE_TEXT, **body: Any
) -> None:
    await call(
        "memory.set",
        {
            "namespace": namespace,
            "agent": AGENT,
            "memory_key": key,
            "value": value,
            "memory_type": "semantic",
            **body,
        },
    )


async def test_related_on_a_name_a_meeting_decision_quotes_returns_the_decision(
    org: str,
    extractor: _FakeExtractor,
    control_plane_url: str,
    mint_test_token: Callable[..., str],
) -> None:
    """Fails when the mined meeting decision is not written with the names its quotes
    write, when the extractor's pass reads its text again or writes a version of it, or
    when `memory.related` on a note naming Ben does not return it with its origin,
    confirmation and check flags as `memory.get_by_id` serves them."""
    ns = "meetings"
    uri = await lineage.add_meeting(org, ns)
    (key,) = await lineage.mine(org, ns, uri)
    mined = await _head(org, ns, EXTRACTOR_AGENT, key)
    assert mined["entities"] == ["ben", "friday", "ana ruiz", "monday"], mined["entities"]

    token = mint_test_token(org=org, namespaces=[ns], roles=["writer"])
    async with _caller(control_plane_url, token, org) as call:
        await _write_note(call, ns)
        await extractor.run(org, ns)
        related = await call(
            "memory.related", {"namespace": ns, "agent": AGENT, "memory_key": NOTE}
        )
        by_id = await call("memory.get_by_id", {"memory_id": str(mined["memory_id"])})

    # The stored value, JSON text, is what the pass sends.
    assert extractor.sent == [(await _head(org, ns, AGENT, NOTE))["value"]]
    assert await _head(org, ns, EXTRACTOR_AGENT, key) == mined
    assert (related["source_entities"], related["reason"]) == (["ben"], ""), related
    (hit,) = related["results"]
    assert (hit["memory_key"], hit["memory_type"]) == (key, "decision"), hit
    assert (hit["shared_entities"], hit["overlap_count"]) == (["ben"], 1), hit
    assert hit["origin"] == "meeting" and hit["confirmation"]["state"] == "unconfirmed", hit
    assert _trust(hit) == _trust(by_id)


async def test_a_recorded_decision_is_tagged_with_its_review_standing(
    org: str,
    extractor: _FakeExtractor,
    control_plane_url: str,
    mint_test_token: Callable[..., str],
) -> None:
    """Fails when the extractor's pass leaves a recorded decision untagged, or when the
    version it writes changes anything but the entities and the version (the content
    hash, the attestation Ana made, the value, the writer), or when her confirmation does
    not stand on the tagged version and on its `memory.related` hit."""
    ns = "recorded"
    token = mint_test_token(org=org, namespaces=[ns], roles=["writer"])
    async with (
        _caller(control_plane_url, token, org) as call,
        _caller(control_plane_url, _person(org, ns, ANA), org) as ana,
    ):
        key = await _record(call, ns, "which day the export ships")
        got = await call("memory.get", {"namespace": ns, "agent": AGENT, "memory_key": key})
        await ana(
            "memory.verify",
            {
                "namespace": ns,
                "memory_id": got["memory_id"],
                "if_match_sha256": got["content_sha256"],
            },
        )
        reviewed = await _head(org, ns, AGENT, key)
        before = await call("memory.get_by_id", {"memory_id": got["memory_id"]})
        await _write_note(call, ns)
        await extractor.run(org, ns)
        after = await call("memory.get_by_id", {"memory_id": got["memory_id"]})
        related = await call(
            "memory.related", {"namespace": ns, "agent": AGENT, "memory_key": NOTE}
        )

    assert reviewed["entities"] == [] and reviewed["verified_by"] == f"human:{ANA}", reviewed
    assert before["confirmation"]["state"] == "confirmed", before
    note = await _head(org, ns, AGENT, NOTE)
    assert sorted(extractor.sent) == sorted([note["value"], reviewed["value"]])
    tagged = await _head(org, ns, AGENT, key)
    assert tagged["entities"] == ["ben", "friday"] and tagged["version"] > reviewed["version"]
    assert {k: v for k, v in tagged.items() if k not in TAGGED} == {
        k: v for k, v in reviewed.items() if k not in TAGGED
    }
    assert after["verification"] == "human", after
    assert {k: after[k] for k in ("content_sha256", "verified_by", "confirmation")} == {
        k: before[k] for k in ("content_sha256", "verified_by", "confirmation")
    }
    (hit,) = related["results"]
    assert (hit["memory_key"], hit["shared_entities"]) == (key, ["ben"]), hit
    assert hit["origin"] == "recorded" and _trust(hit) == _trust(after), hit


async def test_a_decision_marked_wrong_or_superseded_is_neither_related_nor_tagged(
    org: str,
    extractor: _FakeExtractor,
    control_plane_url: str,
    mint_test_token: Callable[..., str],
) -> None:
    """Fails when `memory.related` on a note naming Ben returns the meeting decision a
    person marked wrong or a decision a later one superseded, though both still hold
    `ben`, or when the extractor's pass sends a decision superseded before it was tagged.
    A live tagged decision is returned until it too is superseded."""
    ns = "retired"
    uri = await lineage.add_meeting(org, ns)
    (mined_key,) = await lineage.mine(org, ns, uri)
    mined_id = str((await _head(org, ns, EXTRACTOR_AGENT, mined_key))["memory_id"])
    token = mint_test_token(org=org, namespaces=[ns], roles=["writer"])
    async with (
        _caller(control_plane_url, token, org) as call,
        _caller(control_plane_url, _person(org, ns, ANA), org) as ana,
    ):
        got = await call("memory.get_by_id", {"memory_id": mined_id})
        await ana(
            "decision.review",
            {
                "namespace": ns,
                "memory_id": mined_id,
                "action": "reject",
                "if_match_sha256": got["content_sha256"],
            },
        )
        untagged = await _record(call, ns, "which day the export ships")
        live = await _record(call, ns, "when the export ships", supersedes=[untagged])
        await _write_note(call, ns)
        await extractor.run(org, ns)
        while_live = await call(
            "memory.related", {"namespace": ns, "agent": AGENT, "memory_key": NOTE}
        )
        await _record(call, ns, "how the export ships", supersedes=[live])
        after = await call("memory.related", {"namespace": ns, "agent": AGENT, "memory_key": NOTE})

    rejected = await _head(org, ns, EXTRACTOR_AGENT, mined_key)
    assert rejected["status"] == "rejected" and "ben" in rejected["entities"], rejected
    retired = await _head(org, ns, AGENT, untagged)
    assert (retired["status"], retired["entities"]) == ("superseded", []), retired
    superseded = await _head(org, ns, AGENT, live)
    assert (superseded["status"], superseded["entities"]) == ("superseded", ["ben", "friday"])
    note = await _head(org, ns, AGENT, NOTE)
    assert sorted(extractor.sent) == sorted([note["value"], superseded["value"]])
    assert [h["memory_key"] for h in while_live["results"]] == [live], while_live
    assert (after["source_entities"], after["results"]) == (["ben"], []), after


async def test_related_on_a_decision_leaves_out_a_note_past_its_validity_or_expiry(
    org: str,
    extractor: _FakeExtractor,
    control_plane_url: str,
    mint_test_token: Callable[..., str],
) -> None:
    """Fails when `memory.related` on a tagged decision returns a note naming Ben whose
    stated validity ended, or one whose expiry passed before a sweep removed it: a search
    serves neither. The current note naming Ben is returned."""
    ns = "lapsed"
    token = mint_test_token(org=org, namespaces=[ns], roles=["writer"])
    async with _caller(control_plane_url, token, org) as call:
        # Background workers are off here, so no sweep removes the lapsed note.
        await _write_note(
            call,
            ns,
            "rota",
            "Ben is on call for the export tonight.",
            entities=["ben"],
            ttl_seconds=1,
        )
        await _write_note(
            call,
            ns,
            "former-owner",
            "Ben ran the export job until last year.",
            entities=["ben"],
            valid_to=(datetime.now(UTC) - timedelta(days=1)).isoformat(),
        )
        await _write_note(call, ns)
        key = await _record(call, ns, "which day the export ships")
        await extractor.run(org, ns)
        await asyncio.sleep(2)
        related = await call("memory.related", {"namespace": ns, "agent": AGENT, "memory_key": key})

    lapsed, ended = [await _head(org, ns, AGENT, k) for k in ("rota", "former-owner")]
    for note in (lapsed, ended):
        assert (note["status"], note["entities"], note["tombstoned_at"]) == (
            "active",
            ["ben"],
            None,
        )
    assert lapsed["expires_at"] is not None and ended["valid_to"] is not None
    assert (await _head(org, ns, AGENT, key))["entities"] == ["ben", "friday"]
    assert [(h["memory_key"], h["shared_entities"]) for h in related["results"]] == [
        (NOTE, ["ben"])
    ], related


async def test_an_outcome_keeps_the_name_only_a_quote_of_the_decision_writes(
    org: str,
    extractor: _FakeExtractor,
    control_plane_url: str,
    mint_test_token: Callable[..., str],
) -> None:
    """Fails when decision.outcome on a mined meeting decision drops a name its quotes
    write, such as Ana Ruiz's speaker label, so `memory.related` on a note naming her no
    longer returns the decision, or when the extractor's pass reads the new text."""
    ns = "outcome"
    uri = await lineage.add_meeting(org, ns)
    (key,) = await lineage.mine(org, ns, uri)
    mined = await _head(org, ns, EXTRACTOR_AGENT, key)
    await lineage.freeze(org, ns, key, str(mined["memory_id"]), "outcome")
    token = mint_test_token(org=org, namespaces=[ns], roles=["writer"])
    async with _caller(control_plane_url, token, org) as call:
        await _write_note(
            call, ns, "demo-owner", "Ana Ruiz runs the customer demo.", entities=["ana ruiz"]
        )
        await extractor.run(org, ns)
        related = await call(
            "memory.related", {"namespace": ns, "agent": AGENT, "memory_key": "demo-owner"}
        )

    realized = await _head(org, ns, EXTRACTOR_AGENT, key)
    assert "Realized: Prices stayed fresh" in realized["value"], realized["value"]
    assert realized["entities"] == mined["entities"] and extractor.sent == []
    assert [(h["memory_key"], h["shared_entities"]) for h in related["results"]] == [
        (key, ["ana ruiz"])
    ], related
