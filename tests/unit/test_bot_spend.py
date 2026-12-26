"""A bot's daily cost bound (`server.observability.budget.admit_bot`): read from the spend
rollup's bot rows and the ledger rows its last refresh has not folded, per (org, bot), from
one process entry; at or past the bound the call answers 429 `bot_daily_cost`, and a spend
that cannot be read answers 503 `bot_spend_unread` rather than letting the call through."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterator
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from server.core.bot_quota import BotQuota
from server.core.errors import BackendUnavailableError, RateLimitedError
from server.core.log_every import LogEvery
from server.core.ratelimit import Limiter
from server.observability import budget, metrics
from server.settings import settings
from tests.unit.bot_auth_shapes import ORG, auth_shapes, person
from tests.unit.clock_fake import ManualClock


class _CH:
    """Answers the bot spend statement with `spent` per bot; `down` fails it."""

    def __init__(self) -> None:
        self.spent: dict[str, float] = {}
        self.reads: list[tuple[str, dict[str, Any]]] = []
        self.down = False

    async def query_one(self, sql: str, params: dict[str, Any]) -> dict[str, Any]:
        self.reads.append((sql, params))
        if self.down:
            raise RuntimeError("ch down")
        return {"spent": self.spent.get(params["bot"], 0.0)}


@pytest.fixture
def ch(monkeypatch: pytest.MonkeyPatch) -> Iterator[_CH]:
    client = _CH()
    limiter = Limiter()
    monkeypatch.setattr("server.core.ch.get_client", lambda: client)
    monkeypatch.setattr("server.core.ratelimit.get_limiter", lambda: limiter)
    monkeypatch.setattr(settings, "budget_spend_cache_seconds", 60.0)
    monkeypatch.setattr(settings, "budget_spend_stale_seconds", 600.0)
    monkeypatch.setattr(budget, "_bot_unread", LogEvery(60.0))
    limiter.set_bot_quota(ORG, "b1", BotQuota(daily_cost_usd=20.0))
    budget._bot_spends.clear()
    budget._bot_failed_at.clear()
    yield client
    budget._bot_spends.clear()
    budget._bot_failed_at.clear()


def _age(bot: str, seconds: float) -> None:
    entry = budget._bot_spends.get((ORG, bot))
    assert entry is not None
    budget._bot_spends.put((ORG, bot), replace(entry, read_at=entry.read_at - seconds))


def test_the_statement_reads_the_bot_rows_and_the_ledger_rows_naming_the_bot() -> None:
    sql = " ".join(budget.BOT_SPEND_SQL.split())
    assert "namespace = '' AND scope = 'b' AND user_id = {bot:String}" in sql
    assert "bot = {bot:String}" in sql and "ingested_at > mark" in sql
    assert "org = {org:String}" in sql


def test_under_the_bound_the_call_passes_and_at_it_answers_429(ch: _CH) -> None:
    ch.spent["b1"] = 19.99
    asyncio.run(budget.admit_bot(ORG, "b1"))
    budget._bot_spends.clear()
    ch.spent["b1"] = 20.0
    with pytest.raises(RateLimitedError) as caught:
        asyncio.run(budget.admit_bot(ORG, "b1"))
    detail = caught.value.to_detail()
    assert (detail["reason"], detail["bot"], detail["limit_usd"]) == ("bot_daily_cost", "b1", 20.0)
    assert ch.reads[-1][1] == {"org": ORG, "bot": "b1"}


def test_a_fresh_entry_answers_with_no_read(ch: _CH) -> None:
    for _ in range(3):
        asyncio.run(budget.admit_bot(ORG, "b1"))
    assert len(ch.reads) == 1


def test_an_unread_spend_refuses_and_a_stale_entry_still_answers(ch: _CH) -> None:
    ch.down = True
    with pytest.raises(BackendUnavailableError) as caught:
        asyncio.run(budget.admit_bot(ORG, "b1"))
    assert caught.value.to_detail()["reason"] == "bot_spend_unread"
    assert caught.value.to_detail()["retry_after_s"] == 5
    ch.down = False
    budget._bot_failed_at.clear()  # past the backoff
    ch.spent["b1"] = 25.0
    with pytest.raises(RateLimitedError):
        asyncio.run(budget.admit_bot(ORG, "b1"))
    # Past the fresh window, within the stale one: the entry answers while a read runs.
    _age("b1", 120.0)
    ch.down = True

    async def stale_answer() -> None:
        with pytest.raises(RateLimitedError):
            await budget.admit_bot(ORG, "b1")
        await asyncio.sleep(0)

    asyncio.run(stale_answer())


def test_a_bot_with_no_cost_bound_reads_nothing(ch: _CH) -> None:
    asyncio.run(budget.admit_bot(ORG, "b2"))
    asyncio.run(budget.admit_bot("other", "b1"))
    assert ch.reads == []


def test_forgetting_an_org_drops_its_bots_entries(ch: _CH) -> None:
    asyncio.run(budget.admit_bot(ORG, "b1"))
    assert (ORG, "b1") in budget._bot_spends
    budget.forget_org(ORG)
    assert (ORG, "b1") not in budget._bot_spends


def test_a_failed_read_backs_off_and_is_logged_once_a_minute(
    ch: _CH, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = ManualClock(t=1000.0)
    monkeypatch.setattr(budget.time, "monotonic", clock.monotonic)
    ch.down = True
    with caplog.at_level(logging.WARNING, logger="server.observability.budget"):
        for _ in range(3):
            with pytest.raises(BackendUnavailableError) as caught:
                asyncio.run(budget.admit_bot(ORG, "b1"))
            assert caught.value.to_detail()["reason"] == "bot_spend_unread"
            clock.advance(0.3)
        # Within a second of the failure, a check refuses without a read.
        assert len(ch.reads) == 1
        clock.advance(budget._INLINE_RETRY_S)
        with pytest.raises(BackendUnavailableError):
            asyncio.run(budget.admit_bot(ORG, "b1"))
    # Past it, the next check reads again.
    assert len(ch.reads) == 2
    lines = [r.getMessage() for r in caplog.records]
    assert lines == ["budget: 1 bot spend read(s) failed since the last line; latest RuntimeError"]


def test_a_stale_entry_of_a_backed_off_bot_starts_no_read_and_is_counted(
    ch: _CH, monkeypatch: pytest.MonkeyPatch
) -> None:
    served: list[None] = []
    monkeypatch.setattr(metrics, "record_budget_backoff_served", lambda: served.append(None))
    asyncio.run(budget.admit_bot(ORG, "b1"))
    budget._back_off((ORG, "b1"), budget._bot_failed_at)
    asyncio.run(budget.admit_bot(ORG, "b1"))  # a fresh entry is no stale answer
    _age("b1", 120.0)

    async def stale_answers() -> None:
        await budget.admit_bot(ORG, "b1")
        await asyncio.sleep(0)

    asyncio.run(stale_answers())
    assert len(ch.reads) == 1
    assert len(served) == 1


def test_admit_bot_of_reads_the_bot_behind_the_call(ch: _CH) -> None:
    ch.spent["b1"] = 20.0
    for auth in auth_shapes("b1").values():
        budget._bot_spends.clear()
        with pytest.raises(RateLimitedError):
            asyncio.run(budget.admit_bot_of(auth, ORG))
    reads = len(ch.reads)
    asyncio.run(budget.admit_bot_of(person(), ORG))
    asyncio.run(budget.admit_bot_of(None, ORG))
    assert len(ch.reads) == reads


def test_a_ledger_row_names_the_bot_its_quota_reads(
    ch: _CH, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when the ledger row of a request a bot is behind spells the bot otherwise than
    its quota reads it: the spend statement matches the ledger's `bot` column, and the
    rollup's scope 'b' rows it folds from that column, on the one name `admit_bot_of`
    reads, so the bound would never count the bot's own spend."""
    from server.auth import reach
    from server.observability import events, ledger

    captured: list[events.AgentEvent] = []
    monkeypatch.setattr(ledger, "get_emitter", lambda: SimpleNamespace(emit=captured.append))
    for auth in auth_shapes("b1").values():
        bound = reach.for_token(auth, ORG)
        with reach.bound(bound):
            ledger.emit_agent_event(
                op_name="memory.search",
                identity={
                    "org": ORG,
                    "namespace": "team",
                    "agent": "a",
                    "user_id": "-",
                    "session_id": "-",
                },
                request_id="r",
                latency_ms=1,
                success=True,
                error_code="",
            )
        budget._bot_spends.clear()
        asyncio.run(budget.admit_bot_of(auth, ORG))
    assert [e.bot for e in captured] == [p["bot"] for _, p in ch.reads] == ["b1"] * 4


def test_the_chat_route_s_row_names_the_bot_its_quota_reads(
    ch: _CH, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The chat route's one ledger row carries the answer's model spend and is written
    outside any op's bound reach (a streamed answer writes it once the route returned):
    it names the bot behind the call itself, by the name `admit_bot_of` reads."""
    from server.assistant.app import routes
    from server.observability import events, invocation, ledger

    captured: list[events.AgentEvent] = []
    monkeypatch.setattr(ledger, "get_emitter", lambda: SimpleNamespace(emit=captured.append))
    for auth in [*auth_shapes("b1").values(), person()]:
        # With a call root that traces nothing.
        routes._Row(auth, ORG, "team", "r", invocation.OpenCall(None, None, {})).write(None)
        budget._bot_spends.clear()
        asyncio.run(budget.admit_bot_of(auth, ORG))
    assert [e.bot for e in captured] == ["b1"] * 4 + [""]
    assert [p["bot"] for _, p in ch.reads] == ["b1"] * 4
