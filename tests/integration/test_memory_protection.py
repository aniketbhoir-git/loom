"""A memory a person pinned or verified, in a namespace whose `memory_protection` is `people`,
against a running server that requires sign-in: every change of it an agent may not make is
refused with 423 at the commit and leaves the row as it was, whether the agent holds a
service account's token or calls over MCP with the person's own; the person's own HTTP call
makes it. A pin or a confirmation an agent makes keeps the person's, and one made with the
person's token is marked as an agent's and protects nothing until the person confirms it.

An operation or a worker that changes many memories leaves such a row, counts it and goes on;
erasure, redaction and expiry take it. The person turns the rule on and off; the other tests
write it to the registry row, which waits for no replica's heartbeat. Runs under both
authorities (the `integration-postgres` job names the file). Skips without LOOM_BASE_URL and
LOOM_CH_HOST.
"""

from __future__ import annotations

import functools
import json
import time
import uuid
from collections.abc import Awaitable, Callable, Iterator
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from server.auth.context import set_current_auth
from server.auth.jwt import AuthInfo
from server.core import pg
from server.core.ch import get_client
from server.core.datetimes import naive_utc_now
from server.core.hashing import sha256_value
from server.identity.api.models import NamespaceRollbackInput, NamespaceSnapshotOutput
from server.identity.app.namespace_rollback import handle_namespace_rollback
from server.memory.api.models_bulk import MemoryBulkSetInput
from server.memory.api.models_crud import MemoryTouchInput
from server.memory.api.models_import import MemoryImportInput
from server.memory.app import (
    blacklist_sweep,
    bulk_set,
    conflicts,
    decision_review,
    handlers,
    key_supersession,
    memory_import,
    pipeline,
    run_retention,
    snapshot_rows,
)
from server.memory.app.pipeline_state import WorkflowState
from server.memory.domain import protection
from server.memory.store import MemoryRow, lifecycle, pg_memory, protection_gate, reads
from server.memory.store.inserts import insert_memory_versions
from server.memory.store.rows import build_memory_version_row, next_version
from server.observability import metrics
from server.operations.base import Role
from server.settings import settings
from tests.integration import _in_process
from tests.integration._eventually import wait_until
from tests.integration._publisher_wait import publisher_wait_s
from tests.integration._resources import protect_from_agents, unique_org
from tests.integration._spawn import loom_server

NS, AGENT = "team", "notes"
ANN = "ann@loom.test"
KEY = "refund-window"
TEXT, OTHER = "Refunds take five days.", "Refunds take ten days."
DECISION = {
    "agent": AGENT,
    "category": "billing",
    "scenario": "how long a refund takes",
    "reasoning": "The bank settles in five days.",
    "outcome": "Refunds take five days.",
}


@pytest.fixture(scope="module")
def signed_in(control_plane_url: str) -> Iterator[str]:
    """A second server on the same store that requires sign-in: without it no call can be
    told from a person's, and the rule judges nothing."""
    posture = {"LOOM_AUTH_REQUIRED": "true", "LOOM_BACKGROUND_WORKERS": "off"}
    with loom_server("memory-protection", posture) as url:
        yield url


class _Team:
    """A namespace only people change protected memories in; `ann` calls as a person, `bot`
    as a service account, and `ann_mcp` is an agent that holds ann's own token."""

    def __init__(self, url: str, mint: Callable[..., str], ch: Any) -> None:
        self.ch = ch
        self.org = unique_org("memory-protection")
        self.http = httpx.Client(base_url=url, timeout=60 + 2 * publisher_wait_s())  # an erasure
        person = mint(org=self.org, roles=["admin"], subject=ANN, is_service_account=False)
        bot = mint(org=self.org, roles=["admin"], subject="release-bot", is_service_account=True)
        ops = mint(org=self.org, roles=["org_admin"], subject="ops-bot", is_service_account=True)
        self.tokens = {"ann": person, "bot": bot, "ops": ops}
        self.base = {"org": self.org, "namespace": NS}
        protect_from_agents(ch, self.org, NS)

    def post(self, who: str, op: str, **body: Any) -> httpx.Response:
        if who == "bot" and op in ("memory.pin", "memory.set"):
            body = {"labels": [], **body}  # a bot that read nothing says where its text is from
        return self.http.post(
            f"/v1/{op}",
            json={**self.base, **body},
            headers={"Authorization": f"Bearer {self.tokens[who]}"},
        )

    def call(self, who: str, op: str, **body: Any) -> dict[str, Any]:
        r = self.post(who, op, **body)
        assert r.status_code == 200, f"{op}: {r.status_code} {r.text[:400]}"
        return dict(r.json())

    def mcp(self, op: str, **body: Any) -> dict[str, Any]:
        """`op` called over MCP with ann's token: its answer, or its refusal."""
        call = {"name": "loom_op", "arguments": {"op": op, "arguments": {**self.base, **body}}}
        r = self.http.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": call},
            headers={
                "Authorization": f"Bearer {self.tokens['ann']}",
                "Accept": "application/json, text/event-stream",
            },
        )
        assert r.status_code == 200, r.text[:400]
        return dict(r.json()["result"]["structuredContent"])

    def set(self, who: str, value: str = TEXT, **more: Any) -> dict[str, Any]:
        return self.call(who, "memory.set", **_note(value, **more))

    def expired_pin(self, **more: Any) -> str:
        """The id of a memory ann pinned, past its expiry and not swept: no worker runs."""
        mid = str(self.set("ann", pinned=True, ttl_seconds=1, **more)["memory_id"])
        expires_at = self.head(mid).expires_at
        assert expires_at is not None
        while naive_utc_now() < expires_at:
            time.sleep(0.05)
        return mid

    def head(self, memory_id: str) -> MemoryRow:
        """The stored row, with the marks no read serves."""

        async def read() -> MemoryRow:
            return (await reads.heads_by_ids(self.org, NS, [memory_id]))[memory_id]

        return _in_process.run(read)

    def refused(self, memory_id: str, action: str, r: httpx.Response) -> None:
        """`r` is the 423 of `action` on the memory, which it names."""
        assert r.status_code == 423, f"{r.status_code} {r.text[:400]}"
        said = r.json()
        said = said.get("detail", said)
        named = {k: said[k] for k in ("code", "reason", "refused_action", "memory_id")}
        assert named == {
            "code": "LOCKED",
            "reason": "memory_protected",
            "refused_action": action,
            "memory_id": memory_id,
        }
        assert "is protected and was not changed" in said["message"], said


def _note(value: str = TEXT, **more: Any) -> dict[str, Any]:
    return {"agent": AGENT, "memory_key": KEY, "value": value, "memory_type": "semantic"} | more


@pytest.fixture
def team(signed_in: str, mint_test_token: Callable[..., str], ch_client: Any) -> Iterator[_Team]:
    made = _Team(signed_in, mint_test_token, ch_client)
    try:
        yield made
    finally:
        made.http.close()


def test_agent_cannot_change_a_pinned_text(team: _Team) -> None:
    """Every line of what only a person may change, each by an op that makes it."""
    mid = team.set("ann", pinned=True)["memory_id"]
    before = team.head(mid)
    assert (before.pinned, before.pinned_by) == (True, "")
    by_key = {"agent": AGENT, "memory_key": KEY}
    changes: list[tuple[str, str, dict[str, Any]]] = [
        ("text", "memory.set", _note(OTHER, pinned=True)),
        ("text", "memory.pin", _note(OTHER)),
        ("text", "memory.update", {"memory_key": KEY, "value": OTHER}),
        ("text", "memory.update_by_id", {"memory_id": mid, "value": OTHER}),
        ("delete", "memory.delete", by_key),
        ("reject", "memory.reject", by_key),
        ("unpin", "memory.unpin", by_key),
        ("expire", "memory.set", _note(ttl_seconds=60)),
        ("retire", "memory.update", {"memory_key": KEY, "tags": ["scope:person", "person:ann"]}),
        ("retire", "memory.set", _note(sensitivity="high")),  # no search would serve it
    ]
    for action, op, body in changes:
        team.refused(mid, action, team.post("bot", op, **body))
    for change in (
        {"action": "expire", "expire": {"ttl_seconds": 60}},
        {"action": "demote", "demote": {"confidence_factor": 0.5}},
    ):
        out = team.call(
            "bot",
            "memory.apply",
            agent=AGENT,
            target={"rows": [{"memory_key": KEY, "version": before.version}]},
            reason="out of date",
            dry_run=False,
            **change,
        )
        assert [row["status"] for row in out["rows"]] == ["refused"], out
    assert team.head(mid) == before
    # A restatement and another tag are no change of it.
    team.set("bot")
    team.call("bot", "memory.update", memory_key=KEY, tags=["billing"])
    after = team.head(mid)
    assert (after.value, after.pinned, after.tags) == (TEXT, True, ["billing"])


def test_a_restatement_never_weakens(team: _Team) -> None:
    """An agent that sends the text again with a lower confidence, another type, no pin and
    no sensitivity is answered, and the memory keeps what the person gave it."""
    mid = team.set("ann", pinned=True, confidence=0.9, sensitivity="medium")["memory_id"]
    said = team.set("bot", confidence=0.3, memory_type="episodic")
    assert not [a for a in said["advisories"] if a.startswith("not_searchable")]  # it kept its type
    kept = team.head(mid)
    assert (kept.pinned, kept.expires_at, kept.memory_type) == (True, None, "semantic")
    assert kept.sensitivity == "medium"
    assert kept.confidence == pytest.approx(0.9)


def test_agent_repin_keeps_the_persons_mark(team: _Team) -> None:
    mid = team.set("ann", pinned=True)["memory_id"]
    team.call("bot", "memory.pin", **_note())
    assert team.head(mid).pinned_by == ""
    # An agent's own pin protects nothing, and becomes the person's when they pin it.
    team.call("ann", "memory.unpin", agent=AGENT, memory_key=KEY)
    team.call("bot", "memory.pin", **_note())
    assert team.head(mid).pinned_by == "agent"
    team.set("ann")
    assert team.head(mid).pinned_by == "agent"
    team.call("bot", "memory.pin", **_note(OTHER))
    team.call("ann", "memory.pin", **_note(OTHER))
    assert team.head(mid).pinned_by == ""
    team.refused(mid, "text", team.post("bot", "memory.pin", **_note(TEXT)))


def test_agent_verify_keeps_the_persons_verification(team: _Team) -> None:
    mid = team.set("ann")["memory_id"]
    team.call("ann", "memory.verify", memory_id=mid)
    before = team.head(mid)
    assert (before.verified_by, before.verified_via) == (f"human:{ANN}", "")
    said = team.call("bot", "memory.verify", memory_id=mid)
    assert said["verified_by"] == f"human:{ANN}"
    assert team.mcp("memory.verify", memory_id=mid)["verified_by"] == f"human:{ANN}"
    kept = team.head(mid)
    held = (kept.verified_by, kept.verified_via, kept.verified_at, kept.verified_sha256)
    assert held == (before.verified_by, "", before.verified_at, before.verified_sha256)
    assert kept.confirmed_at is not None  # the agent's word is kept as a confirmation
    team.refused(mid, "unverify", team.post("bot", "memory.verify", memory_id=mid, revoke=True))
    team.refused(mid, "text", team.post("bot", "memory.set", **_note(OTHER)))
    assert team.call("ann", "memory.verify", memory_id=mid, revoke=True)["changed"]


def test_agent_cannot_set_aside_a_protected_decision(team: _Team) -> None:
    key = team.call("ann", "decision.record", **DECISION)["memory_key"]
    row = team.call("ann", "memory.get", agent=AGENT, memory_key=key)
    mid, read = row["memory_id"], {"if_match_sha256": row["content_sha256"]}
    team.call("ann", "decision.review", memory_id=mid, action="confirm", **read)
    aside = {"agent": AGENT, "memory_key": key, "reason": "scope"}
    team.refused(mid, "retire", team.post("bot", "memory.set_aside", **aside))
    team.refused(mid, "reject", team.post("bot", "memory.reject", agent=AGENT, memory_key=key))
    assert team.head(mid).status == "active"
    team.call("ann", "memory.set_aside", **aside)
    assert any(t.startswith("set-aside:") for t in team.head(mid).tags)


def test_person_over_http_changes_it(team: _Team) -> None:
    mid = team.set("ann", pinned=True)["memory_id"]
    team.call("ann", "memory.update", memory_key=KEY, value=OTHER)
    assert team.head(mid).value == OTHER
    team.call("ann", "memory.unpin", agent=AGENT, memory_key=KEY)
    team.call("bot", "memory.update", memory_key=KEY, value=TEXT)  # nobody stands behind it
    assert team.head(mid).value == TEXT
    team.set("ann", pinned=True)
    assert team.call("ann", "memory.delete", agent=AGENT, memory_key=KEY)["tombstoned"]


@pytest.mark.parametrize("op", ["memory.set", "memory.update", "memory.bulk_set"])
def test_a_persons_edit_keeps_it_verified(team: _Team, op: str) -> None:
    mid = team.set("ann")["memory_id"]
    team.call("ann", "memory.verify", memory_id=mid)
    if op == "memory.bulk_set":
        entry = {k: v for k, v in _note(OTHER).items() if k != "agent"}
        team.call("ann", op, agent=AGENT, entries=[entry])
    elif op == "memory.set":
        team.set("ann", OTHER)
    else:
        team.call("ann", op, memory_key=KEY, value=OTHER)
    edited = team.head(mid)
    assert (edited.value, edited.verified_by, edited.verified_via) == (OTHER, f"human:{ANN}", "")
    assert edited.verified_sha256 == edited.content_sha256
    team.refused(mid, "text", team.post("bot", "memory.set", **_note(TEXT)))


def test_persons_token_over_mcp_is_refused(team: _Team) -> None:
    mid = team.set("ann", pinned=True)["memory_id"]
    refused = team.mcp("memory.update", memory_key=KEY, value=OTHER)
    assert (refused["code"], refused["reason"]) == ("LOCKED", "memory_protected")
    assert (refused["refused_action"], refused["held_by"]) == ("text", "pin")
    assert team.head(mid).value == TEXT


def test_restate_update_then_pin_beside_a_persons_pin_is_refused(team: _Team) -> None:
    """An agent's row under another identity holds the text the person pinned. A pin over it,
    or a new text under a pin it already has, would rank above the person's version."""
    mid = team.set("ann", pinned=True)["memory_id"]
    team.set("bot", agent="other")  # the same text beside the pin
    team.refused(mid, "text", team.post("bot", "memory.pin", **_note(agent="other")))
    r = team.post("bot", "memory.update", memory_key=KEY, agent="other", value=OTHER)
    assert r.status_code == 409, r.text[:400]
    team.refused(mid, "text", team.post("bot", "memory.pin", **_note(OTHER, agent="other")))
    out = team.call("bot", "memory.bulk_set", agent="other", entries=[_pinned_entry(OTHER)])
    assert (out["skipped_protected"], out["skipped_pinned"]) == ([KEY], []), out
    # The person pins it there themselves.
    team.call("ann", "memory.pin", **_note(OTHER, agent="other"))


def test_a_new_text_under_an_agents_own_pin_beside_a_persons_is_refused(team: _Team) -> None:
    """The agent's row was pinned first: its text may stay, and take no other."""
    own = team.set("bot", agent="other", pinned=True)["memory_id"]
    mid = team.set("ann", pinned=True)["memory_id"]
    for op in ("memory.set", "memory.pin"):
        body = _note(OTHER, agent="other", pinned=True)
        team.refused(mid, "text", team.post("bot", op, **body))
        team.call("bot", op, **{**body, "value": TEXT})
    for value, skipped in ((OTHER, [KEY]), (TEXT, [])):
        entries = [_pinned_entry(value)]
        out = team.call("bot", "memory.bulk_set", agent="other", entries=entries)
        assert (out["skipped_protected"], out["skipped_pinned"]) == (skipped, []), out
    kept = team.head(own)
    assert (kept.value, kept.pinned, kept.pinned_by) == (TEXT, True, "agent")


def _pinned_entry(value: str) -> dict[str, Any]:
    return _entry(value, pinned=True)


def _entry(value: str, **more: Any) -> dict[str, Any]:
    more = {"labels": [], **more}  # as `_Team.post` declares for a bot's single write
    return {k: v for k, v in _note(value, **more).items() if k != "agent"}


@pytest.mark.parametrize(
    ("op", "body", "text"),
    [
        ("memory.set", _note(OTHER, pinned=True), OTHER),
        ("memory.set", _note(), TEXT),
        ("memory.bulk_set", {"agent": AGENT, "entries": [_pinned_entry(OTHER)]}, OTHER),
        ("memory.bulk_set", {"agent": AGENT, "entries": [_entry(TEXT, ttl_seconds=3600)]}, TEXT),
        ("memory.update", {"memory_key": KEY, "value": OTHER, "revive": True}, OTHER),
    ],
    ids=["set", "set-again", "bulk_set", "bulk_set-again", "update"],
)
def test_an_agent_that_writes_over_an_expired_pin_pins_for_itself(
    team: _Team, op: str, body: dict[str, Any], text: str
) -> None:
    """The person's pin ended with the row, which the sweep has not removed yet."""
    mid = team.expired_pin()
    team.call("bot", op, **body)
    head = team.head(mid)
    assert (head.value, head.pinned, head.pinned_by) == (text, True, "agent")
    team.call("bot", "memory.delete", agent=AGENT, memory_key=KEY)  # it protects nothing


def test_a_new_text_that_revives_an_expired_pin_beside_a_persons_is_refused(team: _Team) -> None:
    team.expired_pin(agent="other")
    mid = team.set("ann", pinned=True)["memory_id"]
    revived = {"agent": "other", "memory_key": KEY, "value": OTHER, "revive": True}
    team.refused(mid, "text", team.post("bot", "memory.update", **revived))


@pytest.mark.parametrize(("pins", "moves", "mark"), [("ann", "bot", ""), ("bot", "ann", "agent")])
def test_a_rename_keeps_who_made_the_pin(team: _Team, pins: str, moves: str, mark: str) -> None:
    """With the rule off, under which an agent may move a person's memory too."""
    protect_from_agents(team.ch, team.org, NS, on=False)
    team.set(pins, pinned=True)
    renamed = {"agent": AGENT, "from_key": KEY, "to_key": "refunds"}
    mid = team.call(moves, "memory.move", **renamed)["memory_id"]
    head = team.head(mid)
    assert (head.memory_key, head.pinned, head.pinned_by) == ("refunds", True, mark)
    # A new text is its writer's to pin.
    renamed = {"agent": AGENT, "from_key": "refunds", "to_key": "returns", "value": OTHER}
    mid = team.call(moves, "memory.move", **renamed)["memory_id"]
    assert team.head(mid).pinned_by == ("" if moves == "ann" else "agent")


def test_an_outcome_a_person_records_keeps_the_agents_pin(team: _Team) -> None:
    """They were asked for the outcome, not for the pin."""
    key = team.call("bot", "decision.record", **DECISION)["memory_key"]
    row = team.call("bot", "memory.get", agent=AGENT, memory_key=key)
    pin = {k: row[k] for k in ("value", "memory_type", "tags")}
    mid = team.call("bot", "memory.pin", agent=AGENT, memory_key=key, **pin)["memory_id"]
    team.call("ann", "decision.outcome", memory_key=key, realized_outcome="It took five days.")
    head = team.head(mid)
    assert head.version > row["version"] and (head.pinned, head.pinned_by) == (True, "agent")


def test_agent_verify_then_dashboard_confirm_protects_a_decision(team: _Team) -> None:
    """The mark is on the review record, so the review worker's replay keeps it."""
    key = team.call("bot", "decision.record", **DECISION)["memory_key"]
    row = team.call("ann", "memory.get", agent=AGENT, memory_key=key)
    mid, read = row["memory_id"], {"if_match_sha256": row["content_sha256"]}

    def replayed() -> tuple[str, str]:
        _in_process.run(
            lambda: decision_review.review_records_leg(team.org, (), stop_at=time.monotonic() + 60)
        )
        head = team.head(mid)
        return head.verified_by, head.verified_via

    team.mcp("memory.verify", memory_id=mid, **read)
    assert replayed() == (f"human:{ANN}", "agent")
    offered = team.call("ann", "memory.get_by_id", memory_id=mid, include_reviews=True)
    assert "as_agent" not in str(offered)
    assert team.call("ann", "decision.review", memory_id=mid, action="confirm", **read)["changed"]
    assert replayed() == (f"human:{ANN}", "")
    changed = {**DECISION, "outcome": "Refunds take ten days."}
    team.refused(mid, "text", team.post("bot", "decision.record", **changed))


# ---- operations and workers that change many memories ----------------------------------

PLAIN = "office-dog"


@pytest.fixture
def pair(team: _Team) -> tuple[str, str]:
    """The ids of a memory ann pinned and of one nobody stands behind."""
    plain = team.set("bot", "The office dog is Mog.", memory_key=PLAIN)
    return team.set("ann", pinned=True)["memory_id"], plain["memory_id"]


def _gone(team: _Team, memory_id: str) -> bool:
    return not team.call("ann", "memory.get_by_id", memory_id=memory_id)["found"]


@pytest.fixture
def as_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    """A call in this process is an agent's, on a server that requires sign-in."""
    monkeypatch.setattr(settings, "auth_required", True)
    monkeypatch.setattr(settings, "identity_provider", "")


@pytest.mark.parametrize("dry_run", [True, False], ids=["preview", "applied"])
def test_apply_skips_and_counts(team: _Team, pair: tuple[str, str], dry_run: bool) -> None:
    pinned, plain = pair
    keys = {PLAIN: team.head(plain).version, KEY: team.head(pinned).version}
    rows = [{"memory_key": k, "version": v} for k, v in keys.items()]
    body = {"action": "delete", "target": {"rows": rows}, "reason": "clean-up"}
    out = team.call("bot", "memory.apply", agent=AGENT, dry_run=dry_run, **body)
    answered = {r["memory_key"]: (r["status"], r["detail"]) for r in out["rows"]}
    assert answered[KEY] == ("refused", "memory_protected"), out
    assert answered[PLAIN][0] != "refused", out
    assert out["skipped_protected"] == 1
    assert (_gone(team, pinned), _gone(team, plain)) == (False, not dry_run)


def test_apply_ends_a_protected_row_later_and_never_sooner(
    team: _Team, pair: tuple[str, str]
) -> None:
    """The preview and the commit agree on each end, the one the row has included."""
    pinned, _ = pair
    team.call("ann", "memory.touch", agent=AGENT, memory_key=KEY, ttl_seconds=3600)

    def expire(dry_run: bool, **end: Any) -> tuple[str, int]:
        rows = [{"memory_key": KEY, "version": team.head(pinned).version}]
        body = {"action": "expire", "expire": end, "target": {"rows": rows}, "reason": "r"}
        out = team.call("bot", "memory.apply", agent=AGENT, dry_run=dry_run, **body)
        return out["rows"][0]["status"], out["skipped_protected"]

    ends = team.head(pinned).expires_at
    assert ends is not None
    same = {"until": ends.replace(tzinfo=UTC).isoformat()}
    assert [expire(dry, ttl_seconds=60) for dry in (True, False)] == [("refused", 1)] * 2
    assert team.head(pinned).expires_at == ends
    assert [expire(dry, **same) for dry in (True, False)] == [("would_apply", 0), ("applied", 0)]
    later = [expire(dry, ttl_seconds=7200) for dry in (True, False)]
    assert later == [("would_apply", 0), ("applied", 0)]
    moved = team.head(pinned)
    assert moved.pinned and moved.expires_at is not None and moved.expires_at > ends


def test_clear_leaves_protected_rows_and_their_vectors(
    team: _Team, pair: tuple[str, str], ch_client: Any
) -> None:
    pinned, plain = pair

    def vectors() -> set[str]:
        rows = ch_client.query(
            "SELECT memory_key FROM loom.memory_embeddings FINAL WHERE org = {org:String} "
            "AND tombstoned_at IS NULL AND embedding_dim > 0",
            parameters={"org": team.org},
        ).result_rows
        return {str(key) for (key,) in rows}

    wait_until(lambda: vectors() == {KEY, PLAIN}, max_wait=60, description="both vectors")
    scope = {"agent": AGENT, "confirm_subject": AGENT}
    out = team.call("bot", "memory.clear", **scope)
    assert (out["skipped_protected"], out["locked_skipped"]) == (1, 0), out
    assert (_gone(team, pinned), _gone(team, plain)) == (False, True)
    wait_until(lambda: vectors() == {KEY}, max_wait=60, description="the plain row's vector gone")
    # The person's own clear takes it.
    assert team.call("ann", "memory.clear", **scope)["skipped_protected"] == 0
    assert _gone(team, pinned)


def test_blacklist_sweep_skips(team: _Team, pair: tuple[str, str]) -> None:
    pinned, plain = pair
    team.call("bot", "memory.update", memory_key=PLAIN, value="Refunds are slow.")
    out = team.call("bot", "blacklist.add", pattern="refunds", sweep=True)
    assert (out["swept"], out["skipped_protected"]) == (1, 1), out
    assert (_gone(team, pinned), _gone(team, plain)) == (False, True)
    again = team.call("bot", "blacklist.sweep", pattern_id=out["pattern_id"])
    assert again["skipped_protected"] == 1, again
    assert not _gone(team, pinned)


@pytest.mark.usefixtures("as_agent")
def test_a_sweep_reaches_the_rows_past_a_page_of_protected_ones(
    team: _Team, pair: tuple[str, str]
) -> None:
    """The pinned memory comes first in the table's order, and the page holds one row."""
    pinned, _ = pair
    plain = team.set("bot", SLOW, memory_key="slow-refunds")["memory_id"]

    async def matches() -> list[Any]:
        found = "SELECT count() AS n FROM loom.memory FINAL WHERE org = {org:String}"
        return await get_client().query_all(found, params={"org": team.org})

    wait_until(
        lambda: _in_process.run(matches)[0]["n"] == 3, max_wait=60, description="the three rows"
    )
    swept = _in_process.run(lambda: _swept(team, limit=1))
    assert (swept.tombstoned, swept.truncated) == (1, True)
    assert (_gone(team, pinned), _gone(team, plain)) == (False, True)


@pytest.mark.usefixtures("as_agent")
def test_a_sweep_leaves_a_row_rewritten_since_its_match(
    team: _Team, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a sweep tombstones a row for the text its writer has replaced between the
    match and the tombstone."""
    rewritten = team.set("bot", SLOW, memory_key="rewritten")["memory_id"]
    matched = team.set("bot", SLOW, memory_key="matched")["memory_id"]
    skipper = protection_gate.skipper

    async def late(*args: Any, **more: Any) -> Callable[[Any], bool]:
        team.call("bot", "memory.update", memory_key="rewritten", value="Payouts take a day.")
        return await skipper(*args, **more)

    monkeypatch.setattr(protection_gate, "skipper", late)
    swept = _in_process.run(lambda: _swept(team))
    assert (swept.error, swept.matched, swept.tombstoned) == ("", 2, 1)
    assert (_gone(team, rewritten), _gone(team, matched)) == (False, True)


@pytest.mark.usefixtures("as_agent")
def test_forget_request_over_a_protected_row_keeps_the_capture(
    team: _Team, pair: tuple[str, str]
) -> None:
    pinned, plain = pair
    state = WorkflowState(org=team.org, namespace=NS, agent=AGENT)
    assert _in_process.run(lambda: pipeline._retire_forgotten(state, {KEY, PLAIN})) == 1
    assert state.skipped_protected == [KEY]
    assert (_gone(team, pinned), _gone(team, plain)) == (False, True)

    # The delete that landed leaves the org's one `memory.delete` audit row, and the
    # protected key, which stayed, leaves none. No principal stands behind this call, made
    # in this process outside a request: the row names Loom's own process.
    def audited() -> list[tuple[str, dict[str, Any]]]:
        rows = team.call("ann", "audit.list", event_type="memory.delete")["rows"]
        return [(row["actor"], json.loads(row["subject"])) for row in rows]

    removed = {
        **team.base,
        "agent": "*",
        "user_id": "-",
        "session_id": "-",
        "run_id": "-",
        "memory_key": PLAIN,
        "via": "memory.set_from_messages",
    }
    rows = wait_until(audited, max_wait=30, description="the audit row of the forgotten key")
    assert rows == [("process:loom", removed)]


def test_consolidation_keeps_a_protected_member(team: _Team) -> None:
    """The rows a merge may take, which a dry run counts without asking a model."""
    for n in range(3):
        text = f"Refunds take five days to settle, says bank {n}."
        team.set("bot", text, memory_key=f"k{n}", wait_for_verdict=True)
    row = team.call("ann", "memory.get", agent=AGENT, memory_key="k0")
    team.call("ann", "memory.verify", memory_id=row["memory_id"])

    def read(who: str) -> tuple[int, int]:
        body = {"agent": AGENT, "dry_run": True, "min_age_seconds": 0}
        out = team.call(who, "memory.consolidate", **body)
        return out["examined"], out["skipped_protected"]

    wait_until(lambda: read("ann") == (3, 0), max_wait=60, description="three rows to merge")
    assert read("bot") == (2, 1)


def test_move_refused_before_the_new_key_exists(team: _Team, pair: tuple[str, str]) -> None:
    pinned, _ = pair
    move = {"agent": AGENT, "from_key": KEY, "to_key": "refund-days"}
    team.refused(pinned, "move", team.post("bot", "memory.move", **move))
    assert not team.call("ann", "memory.get", agent=AGENT, memory_key="refund-days")["found"]
    assert team.head(pinned).status == "active"


def test_redact_erase_and_expiry_still_work(team: _Team, pair: tuple[str, str]) -> None:
    pinned, _ = pair

    def in_clickhouse(memory_id: str) -> bool:
        stored = (
            "SELECT count() FROM loom.memory WHERE org = {org:String} AND memory_id = {id:UUID}"
        )
        found = team.ch.query(stored, parameters={"org": team.org, "id": memory_id})
        return bool(found.result_rows[0][0])

    mine = {"pinned": True, "memory_key": "mine", "user_id": "u1"}
    private = team.set("ann", "Ann is away on Fridays.", **mine)["memory_id"]
    first = team.head(pinned).version
    team.call("ann", "memory.update", memory_key=KEY, value=OTHER)
    team.call("bot", "memory.redact", memory_id=pinned, version=str(first), reason="a secret")
    assert team.head(pinned).value == OTHER
    expired = team.expired_pin(memory_key="old")
    # A pass takes its candidates from ClickHouse, which may lag the write.
    wait_until(
        lambda: team.call("bot", "memory.sweep_expired")["tombstoned"] == 1,
        max_wait=60,
        description="the sweep to end the expired row",
    )
    assert _gone(team, expired)
    # An erasure waits out the lease of a row still on its way to ClickHouse.
    wait_until(lambda: in_clickhouse(private), max_wait=60, description="the private row")
    scope = {"scope_type": "user_id", "scope_value": "u1", "requester": "ops"}
    assert team.call("ops", "erasure.request", **scope)["status"] == "completed"
    assert _gone(team, private)


@pytest.mark.usefixtures("as_agent")
def test_rule_turned_on_during_a_bulk_write(
    team: _Team, pair: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The batch read the rule off, and its commit reads it on: the protected key is left
    and the rest of the batch is written."""
    pinned, plain = pair

    async def off(*_: Any, **__: Any) -> protection.Protection:
        return protection.NONE

    monkeypatch.setattr(protection_gate, "of", off)
    batch = MemoryBulkSetInput(
        org=team.org,
        namespace=NS,
        agent=AGENT,
        entries=[_pinned_entry(OTHER), _entry(OTHER, memory_key=PLAIN)],
    )
    out = _in_process.run(lambda: bulk_set.handle_memory_bulk_set(batch))
    assert out.skipped_protected == [KEY]
    assert [w.conflict_verdict for w in out.written if w.memory_key == KEY] == ["memory_protected"]
    assert (team.head(pinned).value, team.head(plain).value) == (TEXT, OTHER)


SLOW = "Refunds are slow."


def _edit_both(team: _Team) -> None:
    """Each memory of `pair` gets another text, the pinned one from the person who pinned it."""
    team.call("ann", "memory.update", memory_key=KEY, value=OTHER)
    team.call("bot", "memory.update", memory_key=PLAIN, value=SLOW)


def test_rollback_keeps_and_counts_a_protected_key(team: _Team, pair: tuple[str, str]) -> None:
    pinned, plain = pair
    back = {"as_of": datetime.now(UTC).isoformat(), "dry_run": False}
    _edit_both(team)
    # A page of one is not short for the key it could not change.
    plan = team.call("bot", "namespace.rollback", **{**back, "dry_run": True, "max_keys": 1})
    assert (plan["reinstate"], plan["skipped_protected"], plan["truncated"]) == (1, 1, False)
    out = team.call("bot", "namespace.rollback", **back)
    assert (out["reinstate"], out["skipped_protected"]) == (1, 1), out
    assert (team.head(pinned).value, team.head(plain).value) == (OTHER, "The office dog is Mog.")
    out = team.call("ann", "namespace.rollback", **back)
    assert out["skipped_protected"] == 0, out
    assert team.head(pinned).value == TEXT


def test_restore_keeps_and_counts_a_protected_key(team: _Team, pair: tuple[str, str]) -> None:
    pinned, plain = pair
    payload = team.call("bot", "namespace.snapshot")
    _edit_both(team)
    out = team.call("bot", "namespace.restore", target_namespace=NS, payload=payload)
    assert (out["restored"], out["counts"]["skipped_protected"]) == (True, 1), out
    assert (team.head(pinned).value, team.head(plain).value) == (OTHER, "The office dog is Mog.")


@pytest.mark.usefixtures("as_agent")
def test_import_lists_a_key_a_person_pinned_after_it_read_the_keys(
    team: _Team, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A key that held a memory at that read is skipped as `revised` and never written."""
    entries = [{"value": TEXT}]
    [first] = team.call("bot", "memory.import", agent=AGENT, entries=entries)["results"]
    team.call("ann", "memory.pin", **_note(OTHER, memory_key=first["key"]))
    entries.append({"value": SLOW})
    monkeypatch.setattr(memory_import, "skip_reasons", lambda *_: {})
    batch = MemoryImportInput(org=team.org, namespace=NS, agent=AGENT, entries=entries)
    out = _in_process.run(lambda: memory_import.handle_memory_import(batch))
    assert out.skipped_protected == [first["key"]]
    assert [(r.outcome, r.reason) for r in out.results] == [
        ("refused", "memory_protected"),
        ("written", ""),
    ]


def test_curated_import_keeps_and_counts_a_protected_section(team: _Team) -> None:
    def doc(refunds: str, dog: str) -> str:
        return f"## Refunds\n\n{refunds}\n\n## Dog\n\n{dog}\n"

    def verdicts(who: str, content: str) -> tuple[dict[str, str], list[str]]:
        out = team.call(who, "memory.import_curated", content=content)
        return {r["memory_key"]: r["verdict"] for r in out["rows"]}, out["skipped_protected"]

    written = {"refunds": "written", "dog": "written"}
    assert verdicts("bot", doc(TEXT, "The dog is Mog.")) == (written, [])
    row = team.call("ann", "memory.get", agent="-", memory_key="refunds")
    pin = {k: row[k] for k in ("value", "memory_type", "tags")}
    team.call("ann", "memory.pin", agent="-", memory_key="refunds", **pin)
    kept = {"refunds": "rejected_protected", "dog": "written"}
    assert verdicts("bot", doc(OTHER, "The dog is Rex.")) == (kept, ["refunds"])
    assert team.head(row["memory_id"]).value == TEXT


def test_touch_of_many_keys_keeps_and_lists_a_protected_one(
    team: _Team, pair: tuple[str, str]
) -> None:
    pinned, plain = pair
    ends = {"agent": AGENT, "ttl_seconds": 3600}
    out = team.call("bot", "memory.touch", memory_keys=[KEY, PLAIN], **ends)
    assert {r["memory_key"]: r["touched"] for r in out["results"]} == {KEY: False, PLAIN: True}
    assert out["skipped_protected"] == [KEY], out
    assert team.head(pinned).expires_at is None and team.head(plain).expires_at is not None
    team.refused(pinned, "expire", team.post("bot", "memory.touch", memory_key=KEY, **ends))


@pytest.fixture
def turned_on_late(as_agent: None, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The rule reads off to each operation until a commit refuses one: a person turned it on
    between that read and the commit. Holds the refused actions."""
    refused: list[str] = []
    of, record = protection_gate.of, metrics.record_memory_protected

    async def late(*args: Any, **more: Any) -> protection.Protection:
        return await of(*args, **more) if refused else protection.NONE

    def recorded(*, op: str, action: str, outcome: str, n: int = 1) -> None:
        if outcome == "refused":
            refused.append(action)
        record(op=op, action=action, outcome=outcome, n=n)

    monkeypatch.setattr(protection_gate, "of", late)
    monkeypatch.setattr(metrics, "record_memory_protected", recorded)
    return refused


async def _swept(team: _Team, *, limit: int | None = None) -> blacklist_sweep.SweepResult:
    return await blacklist_sweep.sweep_pattern(
        org=team.org,
        namespace=NS,
        pattern_id="late",
        pattern="refunds",
        pattern_type="substring",
        scope="namespace",
        limit=limit,
    )


async def _sweep(team: _Team, _: datetime, __: NamespaceSnapshotOutput) -> int:
    swept = await _swept(team)
    assert (swept.error, swept.tombstoned) == ("", 1)
    return swept.protected


async def _clear(team: _Team, _: datetime, __: NamespaceSnapshotOutput) -> int:
    cleared = await lifecycle.bulk_tombstone_scope(org=team.org, namespace=NS, agent=AGENT)
    return cleared["skipped_protected"]


async def _rollback(team: _Team, as_of: datetime, _: NamespaceSnapshotOutput) -> int:
    bot = AuthInfo(
        subject="release-bot",
        org=team.org,
        namespaces=(NS,),
        roles=(Role.ADMIN,),
        is_service_account=True,
    )
    set_current_auth(bot)  # the audit row names the caller
    back = NamespaceRollbackInput(org=team.org, namespace=NS, as_of=as_of, dry_run=False)
    out = await handle_namespace_rollback(back)
    assert (out.reinstate, out.skipped_no_head) == (1, 0)
    return out.skipped_protected


async def _restore(team: _Team, _: datetime, taken: NamespaceSnapshotOutput) -> int:
    rows = snapshot_rows.restore_rows(
        taken.memories,
        org=team.org,
        target_namespace=NS,
        rebind_agent=None,
        version_base=time.time_ns(),
        actor="",
    )
    _pending, left = await snapshot_rows.insert_version_rows(
        snapshot_rows.checked_rows(rows), ch=get_client()
    )
    return left


async def _touch(team: _Team, _: datetime, __: NamespaceSnapshotOutput) -> int:
    keys = MemoryTouchInput(
        org=team.org, namespace=NS, agent=AGENT, memory_keys=[KEY, PLAIN], ttl_seconds=3600
    )
    return len((await handlers.handle_memory_touch(keys)).skipped_protected)


@pytest.mark.parametrize("change", [_sweep, _clear, _rollback, _restore, _touch])
def test_rule_turned_on_before_a_bulk_commit(
    team: _Team,
    pair: tuple[str, str],
    turned_on_late: list[str],
    change: Callable[[_Team, datetime, NamespaceSnapshotOutput], Awaitable[int]],
) -> None:
    """The commit refuses the whole batch for the pinned memory. The batch is judged again
    without it, and the other memory is changed."""
    pinned, plain = pair
    as_of = datetime.now(UTC)
    taken = NamespaceSnapshotOutput(**team.call("bot", "namespace.snapshot"))
    _edit_both(team)
    before = team.head(pinned), team.head(plain)
    assert _in_process.run(lambda: change(team, as_of, taken)) == 1
    assert len(turned_on_late) == 1
    assert team.head(pinned) == before[0]
    assert _gone(team, plain) or team.head(plain).version > before[1].version


SHADOW = f"{NS}~derived"


def _stored(team: _Team, namespace: str, memory_key: str = KEY) -> MemoryRow:
    """The row stored at a key under `namespace`, whoever may read it."""
    key = (team.org, namespace, AGENT, "-", "-", memory_key)
    read = functools.partial(reads.memory_rows_by_identity_keys, [key], sequential=True)
    return _in_process.run(read)[key]


def _from_elsewhere(team: _Team, value: str) -> str:
    """The id of the memory ann writes at KEY from what she read in another namespace, which
    the derived shadow holds."""
    team.call("ann", "memory.set", **_note(SLOW), namespace="elsewhere")
    mine = team.set("ann", value, labels=["elsewhere"])
    assert mine["input_namespaces"] == ["elsewhere"], mine
    return str(mine["memory_id"])


async def _batch(team: _Team, _: datetime, __: NamespaceSnapshotOutput) -> int:
    """As an extraction writes, which labels no entry."""
    entries = [_entry("No refund is paid.", memory_key=KEY), _entry(TEXT, memory_key=PLAIN)]
    batch = MemoryBulkSetInput(org=team.org, namespace=NS, agent=AGENT, entries=entries)
    return len((await bulk_set.handle_memory_bulk_set(batch)).skipped_protected)


@pytest.mark.usefixtures("as_agent")
@pytest.mark.parametrize("change", [_batch, _rollback, _restore])
def test_a_bulk_change_leaves_a_key_its_shadow_holds_protected(
    team: _Team,
    change: Callable[[_Team, datetime, NamespaceSnapshotOutput], Awaitable[int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ann replaced a memory from what she read elsewhere, and verified it: a row in the
    target would take its place. The rest of the batch is changed, with one round too."""
    monkeypatch.setattr(settings, "pg_admission_rounds", 1)
    team.set("bot")
    plain = team.set("bot", memory_key=PLAIN)["memory_id"]
    as_of = datetime.now(UTC)
    taken = NamespaceSnapshotOutput(**team.call("bot", "namespace.snapshot"))
    mine = _from_elsewhere(team, OTHER)
    team.call("ann", "memory.verify", memory_id=mine)
    team.call("bot", "memory.update", memory_key=PLAIN, value=SLOW)
    before = _stored(team, SHADOW), team.head(plain).version
    assert _in_process.run(lambda: change(team, as_of, taken)) == 1
    assert _stored(team, SHADOW) == before[0]
    assert team.call("ann", "memory.get", agent=AGENT, memory_key=KEY)["value"] == OTHER
    assert team.head(plain).version > before[1]


def _held_apart(team: _Team, **more: Any) -> tuple[MemoryRow, MemoryRow]:
    """A live row at KEY in the target beside the newer memory of the shadow that ann
    verified, as a restore of the target alone leaves them: the row, which holds `more`,
    and the memory."""
    team.set("bot", **more)
    old = _stored(team, NS)
    team.call("ann", "memory.verify", memory_id=_from_elsewhere(team, OTHER))
    memory = _stored(team, SHADOW)
    back = build_memory_version_row(old, version=memory.version - 1)

    async def restore() -> None:
        with protection.exempt("restore"):
            await insert_memory_versions([back])

    _in_process.run(restore)
    return _stored(team, NS), memory


@pytest.mark.usefixtures("as_agent")
def test_a_touch_of_many_keys_leaves_one_its_shadow_holds_protected(team: _Team) -> None:
    """This process reads no shadow, as an agent that may not read the memory does."""
    plain = team.set("bot", memory_key=PLAIN)["memory_id"]
    apart = _held_apart(team)
    now = datetime.now(UTC)
    taken = NamespaceSnapshotOutput(**team.call("bot", "namespace.snapshot"))
    assert _in_process.run(lambda: _touch(team, now, taken)) == 1
    assert team.head(plain).expires_at is not None
    assert (_stored(team, NS), _stored(team, SHADOW)) == apart


@pytest.mark.usefixtures("as_agent")
def test_a_conflict_mark_leaves_a_peer_its_shadow_holds_protected(team: _Team) -> None:
    """The write whose verdict names the peer has landed: its call is not refused."""
    new = team.set("bot", SLOW, memory_key=PLAIN)["memory_id"]
    apart = _held_apart(team)
    marked = conflicts.mark_peers_conflicted(
        org=team.org, namespace=NS, new_memory_id=new, peer_ids=[str(apart[0].memory_id)]
    )
    assert _in_process.run(lambda: marked) == "conflict"
    assert team.head(new).status == "conflicted"
    assert (_stored(team, NS), _stored(team, SHADOW)) == apart


@pytest.mark.usefixtures("as_agent")
@pytest.mark.parametrize("apart", [False, True], ids=["itself", "under the other name"])
def test_a_late_verdict_leaves_a_memory_a_person_stands_behind_by_now(
    team: _Team, apart: bool
) -> None:
    """Ann verified the stored row before the check of its write ended, or the memory its key
    holds in the shadow: no duplicate of another is made of it."""
    plain = team.set("bot", SLOW, memory_key=PLAIN)["memory_id"]
    if apart:
        _held_apart(team)
    else:
        team.call("ann", "memory.verify", memory_id=team.set("bot")["memory_id"])
    row = _stored(team, NS)
    landed = conflicts.mark_judged_write(
        org=team.org,
        namespace=NS,
        memory_id=str(row.memory_id),
        expected_sha256=row.content_sha256,
        update=lambda _row: {"status": "duplicate", "duplicate_of": plain},
    )
    assert not _in_process.run(lambda: landed)
    assert _stored(team, NS) == row


@pytest.mark.usefixtures("as_agent")
@pytest.mark.parametrize("status", ["conflicted", "duplicate"])
def test_a_late_verdict_flags_a_row_verified_since_its_read_and_retires_none(
    team: _Team, status: str
) -> None:
    """Ann verifies the stored row between the verdict's read of it and its commit."""
    team.set("bot")
    row = _stored(team, NS)
    verify = functools.partial(team.call, "ann", "memory.verify", memory_id=str(row.memory_id))
    once = functools.cache(verify)

    def verdict(_row: Any) -> dict[str, Any]:
        once()
        return {"status": status}

    landed = conflicts.mark_judged_write(
        org=team.org,
        namespace=NS,
        memory_id=str(row.memory_id),
        expected_sha256=row.content_sha256,
        update=verdict,
    )
    flagged = status == "conflicted"
    assert _in_process.run(lambda: landed) == flagged
    now = _stored(team, NS)
    assert (now.status, now.verified_by) == (status if flagged else "active", f"human:{ANN}")


@pytest.mark.usefixtures("as_agent")
@pytest.mark.parametrize("apart", [False, True], ids=["itself", "under the other name"])
def test_a_runs_retention_leaves_a_memory_a_person_stands_behind_by_now(
    team: _Team, apart: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ann verified a row of the run after the retention read it, or the memory its key holds
    in the shadow. The run's other row is demoted."""
    run = {"run_id": f"run-{uuid.uuid4().hex[:8]}"}
    plain = team.set("bot", memory_key=PLAIN, **run)["memory_id"]
    if apart:
        _held_apart(team, **run)
    else:
        team.set("bot", **run)
    row = _stored(team, NS)
    ch, scope = get_client(), {"org": team.org, "namespace": NS, **run}
    wait_until(
        lambda: (
            len(_in_process.run(lambda: run_retention.load_run_rows(ch, limit=9, **scope))) == 2
        ),
        max_wait=15 + publisher_wait_s(),
        description="the run's rows to reach ClickHouse",
    )

    async def none_promoted(_ch: Any, **_: Any) -> set[str]:
        if not apart:
            team.call("ann", "memory.verify", memory_id=str(row.memory_id))
        return set()

    monkeypatch.setattr(run_retention, "promoted_keys_of", none_promoted)
    retained = run_retention.apply(
        ch=ch,
        mode="demote",
        demote_factor=0.5,
        demote_floor=0.05,
        expire_days=7,
        source_operation="run.complete",
        **scope,
    )
    counts = _in_process.run(lambda: retained)
    assert (counts.retained, counts.demoted) == (1, 1)
    assert _stored(team, NS).confidence == row.confidence
    assert team.head(plain).confidence == pytest.approx(row.confidence / 2)


def test_an_experiment_lands_beside_a_hypothesis_its_shadow_holds_protected(
    team: _Team,
) -> None:
    """The held hypothesis keeps its tags, and the other one takes its status."""
    claim = {"agent": AGENT, "name": "office dog", "claim": SLOW}
    team.call("bot", "hypothesis.record", memory_key=PLAIN, **claim)
    apart = _held_apart(team, memory_type="hypothesis")
    out = team.call(
        "bot",
        "experiment.record",
        agent=AGENT,
        name="a week of refunds",
        tried="Timed each refund of one week.",
        result="Each took two days.",
        status="done",
        tests=[{"key": key, "outcome": "refutes"} for key in (KEY, PLAIN)],
    )
    assert [(s["memory_key"], s["status"]) for s in out["status_set"]] == [(PLAIN, "refuted")]
    assert (_stored(team, NS), _stored(team, SHADOW)) == apart


def test_a_refusal_over_a_memory_stored_apart_offers_no_request(team: _Team) -> None:
    """`memory.suggest_change` finds no memory in the derived shadow."""
    plain = team.set("ann", memory_key=PLAIN)["memory_id"]
    team.call("ann", "memory.verify", memory_id=plain)

    def refused(memory_id: str, key: str) -> dict[str, Any]:
        r = team.post("bot", "memory.set", **_note(SLOW, memory_key=key))
        team.refused(memory_id, "text", r)
        said = r.json()
        return dict(said.get("detail", said))

    wait_until(
        lambda: "next" in refused(plain, PLAIN), max_wait=60, description="requests to be held"
    )
    mine = _from_elsewhere(team, TEXT)
    team.call("ann", "memory.verify", memory_id=mine)
    assert "next" not in refused(mine, KEY)


@pytest.mark.skipif(not pg.enabled(), reason="on ClickHouse both names' fences are held")
@pytest.mark.usefixtures("as_agent")
def test_a_memory_pinned_under_the_other_name_between_the_judgement_and_the_write_is_held(
    team: _Team, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The key has no head under either name when the agent's commit judges it, so there is
    none to lock."""
    team.call("ann", "memory.set", **_note(SLOW), namespace="elsewhere")
    team.set("ann", memory_key=PLAIN, labels=["elsewhere"])
    model = _stored(team, SHADOW, PLAIN)

    def first_row(**over: Any) -> dict[str, Any]:
        fresh = {"memory_key": KEY, "memory_id": str(uuid.uuid4()), "version": next_version()}
        return build_memory_version_row(model, **fresh, **over)

    persons, sent = first_row(pinned=1), []
    write = pg_memory._write

    async def late(conn: Any, **args: Any) -> bool:
        if not sent:
            sent.append(persons)
            with protection.exempt("restore"):
                await insert_memory_versions([persons])
        return await write(conn, **args)

    monkeypatch.setattr(pg_memory, "_write", late)
    agents = first_row(namespace=NS, input_namespaces=[], label_set_id=0)
    with pytest.raises(protection.MemoryProtectedError):
        _in_process.run(lambda: insert_memory_versions([agents]))
    assert sent and str(_stored(team, SHADOW).memory_id) == persons["memory_id"]
    with pytest.raises(KeyError):
        _stored(team, NS)


@pytest.mark.usefixtures("as_agent")
@pytest.mark.parametrize("holds", [NS, SHADOW])
def test_a_memory_verified_after_a_write_read_it_is_held_at_the_commit(
    team: _Team, holds: str
) -> None:
    """The write goes under the other of the key's two names than the memory's, where its
    commit finds no head to judge it against."""
    if holds == SHADOW:
        mine, other = _from_elsewhere(team, TEXT), {"namespace": NS, "input_namespaces": []}
    else:
        mine = team.set("bot")["memory_id"]
        other = {"namespace": SHADOW, "input_namespaces": ["elsewhere"]}
    read = _stored(team, holds)
    team.call("ann", "memory.verify", memory_id=mine)
    version = build_memory_version_row(
        read, version=next_version(), value=OTHER, content_sha256=sha256_value(OTHER), **other
    )
    with pytest.raises(protection.MemoryProtectedError):
        _in_process.run(lambda: insert_memory_versions([version]))
    assert _stored(team, holds).value == TEXT


def test_a_row_verified_before_a_supersession_commits_is_left_and_the_rest_retire(
    team: _Team, turned_on_late: list[str]
) -> None:
    """Two older rows of one key hold what an outside source said, so the newer row outranks
    both, the one ann verified too."""
    outside = {"source_class": "external"}
    verified, plain = (
        team.set("bot", session_id=s, **outside)["memory_id"] for s in ("first", "second")
    )
    team.call("ann", "memory.verify", memory_id=verified)
    new = team.set("bot", OTHER, session_id="third")["memory_id"]
    row = {"memory_id": new, "memory_key": KEY, "user_id": "-", "source_class": "asserted"}

    async def supersede() -> int:
        return await key_supersession.supersede_same_key_rows(
            org=team.org,
            namespace=NS,
            new_rows=[row],
            ch=get_client(),
            follows=[],
            policy="newest_wins",
        )

    assert (_in_process.run(supersede), turned_on_late) == (1, ["retire"])
    assert [team.head(m).status for m in (verified, plain)] == ["active", "superseded"]


def test_a_pinned_summary_whose_sources_are_gone_is_flagged(
    team: _Team, turned_on_late: list[str]
) -> None:
    built = {"tags": ["consolidated", "src:gone"]}
    pinned = team.set("ann", pinned=True, **built)["memory_id"]
    plain = team.set("bot", SLOW, memory_key=PLAIN, **built)["memory_id"]
    judged = _in_process.run(
        lambda: lifecycle.downgrade_consolidated_dependents(team.org, NS, "gone")
    )
    assert (judged, turned_on_late) == ((1, 1), ["delete"])
    assert _gone(team, plain)
    assert team.head(pinned).status == "conflicted"


def test_rows_say_protected(team: _Team, pair: tuple[str, str]) -> None:
    """Whoever reads, on the rows the rule covers alone: a pin and a verification that agents
    made cover none."""
    agents = str(
        team.set("bot", "The agents' note.", memory_key="agents", pinned=True)["memory_id"]
    )
    assert team.mcp("memory.verify", memory_id=agents)["verified_by"] == f"human:{ANN}"
    keys = (KEY, PLAIN, "agents")
    for who in ("bot", "ann"):
        bulk = team.call(who, "memory.bulk_get", agent=AGENT, memory_keys=keys)
        reads_ = {
            "get": [team.call(who, "memory.get", agent=AGENT, memory_key=k) for k in keys],
            "bulk_get": list(bulk["results"].values()),
            "list": team.call(who, "memory.list", agent=AGENT)["entries"],
            "score": team.call(who, "memory.list", agent=AGENT, sort_by="score")["entries"],
        }
        for read, rows in reads_.items():
            marks = {r["value"]: r.get("protected") for r in rows}
            unmarked = {"The office dog is Mog.": None, "The agents' note.": None}
            assert marks == {TEXT: True} | unmarked, (read, rows)

    def hits() -> dict[str, Any]:
        found = team.call(
            "bot", "memory.search", agent=AGENT, query="refunds, the office dog, the agents' note"
        )
        return {h["memory_key"]: h.get("protected") for h in found["results"]}

    expected = {KEY: True, PLAIN: None, "agents": None}
    wait_until(lambda: hits() == expected, max_wait=60, description="the three hits")


def test_agent_pin_answer_names_the_step(team: _Team) -> None:
    said = team.call("bot", "memory.pin", **_note())["next"]
    assert said == protection.AGENTS_PIN
    assert team.call("ann", "memory.pin", **_note(OTHER))["next"] == ""
    protect_from_agents(team.ch, team.org, NS, on=False)
    assert team.call("bot", "memory.pin", **_note(memory_key=PLAIN))["next"] == ""


def test_a_person_turns_it_on_and_off(team: _Team, pair: tuple[str, str]) -> None:
    pinned, _ = pair
    row = team.call("ann", "namespace.get")
    register = {"owner_email": row["owner_email"], "tags": row["tags"]}
    off = {**register, "memory_protection": "off"}
    refused = team.post("bot", "namespace.register", **off)
    assert refused.status_code == 403, refused.text[:400]
    assert team.call("ann", "namespace.register", **off)["memory_protection"] == "off"
    team.call("bot", "memory.unpin", agent=AGENT, memory_key=KEY)
    team.set("ann", pinned=True)
    # On waits for the heartbeat of every replica to say it runs this build.
    on = {**register, "memory_protection": "people"}
    wait_until(
        lambda: team.post("ann", "namespace.register", **on).status_code == 200,
        max_wait=60,
        interval=1,
        description="every replica to report this build",
    )
    team.refused(pinned, "unpin", team.post("bot", "memory.unpin", agent=AGENT, memory_key=KEY))
    # A register that leaves it out keeps it.
    assert team.call("ann", "namespace.register", **register)["memory_protection"] == "people"
    counts = {"protected_counts": True}
    wait_until(
        lambda: (
            team.call("ann", "namespace.get", **counts)["protected_counts"]
            == {"pinned": 1, "verified": 0}
        ),
        max_wait=90,
        interval=5,
        description="the pinned memory to be counted",
    )
