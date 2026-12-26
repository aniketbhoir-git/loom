"""The live broker runs every leg at once under its own deadline, breaker and in-flight
share, and leaves one audit row per leg; a leg's failure is its own result, never the
request's."""

from __future__ import annotations

import ast
import asyncio
import inspect
import json
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from server.core import request_work
from server.core.diagnostics import private_work
from server.core.read_envelope import LEG_REASONS
from server.knowledge.app import live_search
from server.live.app import broker
from server.live.domain import outcomes
from server.live.domain.model import CANCEL_WAIT_S, EngineAnswer, Leg, LegContext
from server.settings import settings
from tests.fixtures.live.audit import audit_rows, drained
from tests.fixtures.live.engine import Answer, Fail, Hang, RateLimit, ScriptedEngine
from tests.fixtures.live.registrations import leg, operation, reach, registration
from tests.unit.clock_fake import ManualClock


@pytest.fixture
def engine() -> ScriptedEngine:
    return ScriptedEngine()


@pytest.fixture
def rows(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    return audit_rows(monkeypatch)


def _states(results: list[Any]) -> list[tuple[str, str | None]]:
    return [(r.state, r.reason) for r in results]


async def test_a_hung_leg_is_cut_and_the_reply_leaves_within_its_bound(
    engine: ScriptedEngine,
) -> None:
    legs = [leg(registration(name), engine) for name in ("a", "b", "c")]
    engine.script("live:b", Hang())
    began = time.monotonic()
    results = await broker.run(legs, began + 0.6, reach())
    assert _states(results) == [("searched", None), ("cut_off", "deadline"), ("searched", None)]
    assert time.monotonic() - began <= 0.6 + 0.25
    assert "live:b" in engine.cancelled


async def test_four_legs_start_together(engine: ScriptedEngine) -> None:
    legs = [leg(registration(f"r{n}"), engine) for n in range(4)]
    for one in legs:
        engine.script(one.id, Answer(delay_s=0.4))
    results = await broker.run(legs, time.monotonic() + 5, reach())
    assert {r.state for r in results} == {"searched"}
    # Every call had started before any ended. The order of the calls is the broker's;
    # how far apart two starts fall on the clock is the machine's.
    assert max(engine.started_at.values()) < min(engine.ended_at.values())


def test_no_sequential_loop_over_sources_is_left() -> None:
    """A `for` over the sources that awaits each one would run them one after another."""
    tree = ast.parse(inspect.getsource(live_search))
    names = {"search", "_search_named", "_run_legs"}
    functions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef) and node.name in names
    ]
    assert {f.name for f in functions} == names
    for function in functions:
        for loop in (n for n in ast.walk(function) if isinstance(n, ast.For | ast.AsyncFor)):
            awaits = [n for n in ast.walk(loop) if isinstance(n, ast.Await)]
            assert not awaits, f"{function.name} awaits inside a loop at line {loop.lineno}"


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> ManualClock:
    """The breakers' clock, which the test moves."""
    from server.tracker.domain import source_circuit

    manual = ManualClock(t=1000.0)
    monkeypatch.setattr(source_circuit, "time", SimpleNamespace(monotonic=manual.monotonic))
    return manual


async def test_the_breaker_opens_after_three_failures_and_probes_once(
    engine: ScriptedEngine, clock: ManualClock
) -> None:
    reg = registration()
    engine.script("live:docs", Fail())
    for _ in range(3):
        [failed] = await broker.run([leg(reg, engine)], time.monotonic() + 2, reach())
        assert (failed.state, failed.reason) == ("unavailable", "upstream_error")
    [refused] = await broker.run([leg(reg, engine)], time.monotonic() + 2, reach())
    assert (refused.state, refused.reason) == ("unavailable", "breaker_open")
    assert refused.retry_after_s == pytest.approx(settings.live_breaker_cooldown_s)
    assert engine.calls["live:docs"] == 3
    clock.advance(settings.live_breaker_cooldown_s + 1)
    # After the cooldown one leg probes; a leg beside it is refused while it runs.
    engine.script("probe", Answer(delay_s=0.1))
    probe, beside = await broker.run(
        [leg(reg, engine, leg_id="probe"), leg(reg, engine, leg_id="beside")],
        time.monotonic() + 2,
        reach(),
    )
    assert (probe.state, beside.state, beside.reason) == ("searched", "unavailable", "breaker_open")
    assert beside.retry_after_s == 1.0 and engine.calls["beside"] == 0
    [closed] = await broker.run([leg(reg, engine, leg_id="after")], time.monotonic() + 2, reach())
    assert closed.state == "searched"


async def test_breaker_transitions_are_audited_and_counted(
    engine: ScriptedEngine, rows: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    counted: list[dict[str, str]] = []
    monkeypatch.setattr(
        broker.metrics, "record_live_breaker_transition", lambda **kw: counted.append(kw)
    )
    reg = registration()
    engine.script("live:docs", Fail())
    for _ in range(3):
        await broker.run([leg(reg, engine)], time.monotonic() + 2, reach())
    await drained()
    [transition] = [r for r in rows if r["event"] == "live.breaker"]
    assert transition["subject"] == {
        "source_id": reg.source_id,
        "source_name": "docs",
        "engine": "native",
        "from": "closed",
        "to": "open",
    }
    assert transition["actor"] == "system:live"
    assert counted == [{"kind": "native", "state": "open"}]


async def test_a_breaker_transition_names_the_source_as_it_is_now(
    engine: ScriptedEngine, rows: list[dict[str, Any]]
) -> None:
    """Fails when a breaker reports its transitions under the name and namespace its
    first leg gave, after the source was renamed or moved."""
    first = registration()
    moved = replace(first, namespace="other", source_name="renamed")
    engine.script("live:docs", Fail())
    engine.script("live:renamed", Fail())
    await broker.run([leg(first, engine)], time.monotonic() + 2, reach())
    for _ in range(2):
        await broker.run([leg(moved, engine)], time.monotonic() + 2, reach())
    await drained()
    [transition] = [r for r in rows if r["event"] == "live.breaker"]
    assert transition["namespace"] == "other"
    assert transition["subject"]["source_name"] == "renamed"


async def test_an_open_breaker_carries_the_cooldown_left(
    engine: ScriptedEngine, clock: ManualClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "live_breaker_cooldown_s", 60.0)
    reg = registration()
    engine.script("live:docs", Fail())
    for _ in range(3):
        await broker.run([leg(reg, engine)], time.monotonic() + 2, reach())
    clock.advance(20)
    [refused] = await broker.run([leg(reg, engine)], time.monotonic() + 2, reach())
    assert (refused.reason, refused.retry_after_s) == ("breaker_open", pytest.approx(40.0))


@pytest.mark.parametrize("cls", ["unknown_identifier", "limit", "access_denied"])
async def test_errors_of_the_request_never_open_the_breaker(
    engine: ScriptedEngine, cls: str
) -> None:
    reg = registration()
    engine.script("live:docs", *([Fail(cls)] * 5), Answer(items=1))
    results = [
        (await broker.run([leg(reg, engine)], time.monotonic() + 2, reach()))[0] for _ in range(6)
    ]
    assert [r.reason for r in results[:5]] == ["upstream_error"] * 5
    assert results[5].state == "searched" and engine.calls["live:docs"] == 6


async def test_a_returned_refusal_frees_the_probe_and_a_returned_failure_counts(
    engine: ScriptedEngine, clock: ManualClock
) -> None:
    reg = registration()
    failing = Answer(state="unavailable", reason="upstream_error")
    engine.script(
        "live:docs", failing, failing, failing, Answer(state="refused", reason="param_invalid")
    )
    for _ in range(3):
        await broker.run([leg(reg, engine)], time.monotonic() + 2, reach())
    [refused] = await broker.run([leg(reg, engine)], time.monotonic() + 2, reach())
    assert refused.reason == "breaker_open"
    clock.advance(settings.live_breaker_cooldown_s + 1)
    [probe] = await broker.run([leg(reg, engine)], time.monotonic() + 2, reach())
    assert (probe.state, probe.reason) == ("refused", "param_invalid")
    # The refusal said nothing of the upstream: the next leg probes again.
    assert broker._breaker(reg).state == "HALF_OPEN"
    engine.script("live:docs", Answer(items=1))
    [answered] = await broker.run([leg(reg, engine)], time.monotonic() + 2, reach())
    assert answered.state == "searched" and broker._breaker(reg).state == "CLOSED"


@pytest.mark.parametrize(
    ("state", "reason", "cls", "verdict"),
    [
        ("searched", None, "", "ok"),
        ("partial", "hits", "", "ok"),
        ("cut_off", "bytes", "", "ok"),
        ("cut_off", "deadline", "", "fail"),
        ("unavailable", "upstream_error", "", "fail"),
        ("unavailable", "upstream_error", "timeout", "fail"),
        ("unavailable", "upstream_error", "other", "fail"),
        ("unavailable", "upstream_error", "unknown_identifier", "none"),
        ("unavailable", "upstream_error", "access_denied", "none"),
        ("unavailable", "upstream_error", "limit", "none"),
        ("unavailable", "reach_unverified", "", "none"),
        ("rate_limited", None, "", "none"),
        ("refused", "param_invalid", "", "none"),
        ("skipped", "budget", "", "none"),
        ("not_found", None, "", "none"),
    ],
)
def test_the_breaker_verdict_of_each_outcome(
    state: str, reason: str | None, cls: str, verdict: str
) -> None:
    assert outcomes.breaker_verdict(state, reason, cls) == verdict


async def test_a_rate_limited_leg_carries_its_wait_and_leaves_the_breaker_closed(
    engine: ScriptedEngine,
) -> None:
    reg = registration()
    engine.script("live:docs", RateLimit(12.0))
    for _ in range(4):
        [limited] = await broker.run([leg(reg, engine)], time.monotonic() + 2, reach())
        assert (limited.state, limited.retry_after_s) == ("rate_limited", 12.0)
    assert broker._breaker(reg).state == "CLOSED"
    # The first leg's 429 paused the budget: the later legs sent nothing.
    assert engine.calls["live:docs"] == 1


async def test_an_unreadable_reach_sends_nothing(engine: ScriptedEngine) -> None:
    legs = [leg(registration(name), engine) for name in ("a", "b")]
    for unreadable in (reach(unreadable=True), broker.request_reach(None)):
        results = await broker.run(legs, time.monotonic() + 2, unreadable)
        assert _states(results) == [("unavailable", "reach_unverified")] * 2
    assert sum(engine.calls.values()) == 0


async def test_a_namespace_the_caller_cannot_read_reads_not_found(
    engine: ScriptedEngine,
) -> None:
    legs = [leg(registration("a", namespace="theirs"), engine), leg(registration("b"), engine)]
    results = await broker.run(legs, time.monotonic() + 2, reach(theirs=False))
    assert _states(results) == [("not_found", None), ("searched", None)]
    assert engine.calls["live:a"] == 0


async def test_a_registration_of_another_org_reads_not_found(engine: ScriptedEngine) -> None:
    other = leg(registration(org="globex"), engine)
    [result] = await broker.run([other], time.monotonic() + 2, reach())
    assert (result.state, engine.calls["live:docs"]) == ("not_found", 0)


async def test_a_leg_on_another_orgs_registration_is_audited_in_the_callers_org_alone(
    engine: ScriptedEngine, rows: list[dict[str, Any]]
) -> None:
    theirs = leg(registration("theirs", org="globex"), engine, op=operation())
    legs = [theirs, leg(registration("ours"), engine)]
    # Every field that names the registration or an operation of its spec.
    named = ("source_id", "source_name", "engine", "credential_mode", "operation_id", "digest")
    for caller in (reach(), reach(unreadable=True)):
        rows.clear()
        await broker.run(legs, time.monotonic() + 2, caller)
        await drained()
        assert {row["org"] for row in rows} == {"acme"}
        foreign, own = rows
        assert foreign["namespace"] == ""
        assert {k: foreign["subject"][k] for k in named} == dict.fromkeys(named, "")
        assert (own["namespace"], own["subject"]["source_name"]) == ("team", "ours")


async def test_an_audience_admits_only_its_members(engine: ScriptedEngine) -> None:
    reg = registration()
    ops = [
        leg(reg, engine, leg_id="open", op=operation()),
        leg(reg, engine, leg_id="mine", op=operation(audience=("subject:alice@example.com",))),
        leg(reg, engine, leg_id="theirs", op=operation(audience=("subject:bob@example.com",))),
    ]
    results = await broker.run(ops, time.monotonic() + 2, reach())
    assert _states(results) == [("searched", None), ("searched", None), ("not_found", None)]


async def test_a_headless_caller_skips_a_connected_leg_by_identity(
    engine: ScriptedEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    counted: list[dict[str, Any]] = []
    monkeypatch.setattr(broker.metrics, "record_live_leg", lambda **kw: counted.append(kw))
    connected = leg(registration(credential_mode="connected", owner="alice"), engine)
    bot = reach(subject="sa:bot", person="", acting_bot="bot")
    [result] = await broker.run([connected], time.monotonic() + 2, bot)
    assert (result.state, result.reason) == ("skipped", "identity")
    assert engine.calls["live:docs"] == 0
    assert [(c["state"], c["reason"]) for c in counted] == [("skipped", "identity")]


async def test_a_registration_that_failed_its_checks_is_refused(engine: ScriptedEngine) -> None:
    [result] = await broker.run(
        [leg(registration(state="refused"), engine)], time.monotonic() + 2, reach()
    )
    assert (result.state, result.reason) == ("unavailable", "registration_refused")


def test_the_leg_metric_reason_is_a_closed_set() -> None:
    for reason in LEG_REASONS | outcomes.REFUSAL_REASONS:
        assert outcomes.metric_reason(reason) == reason
    assert outcomes.metric_reason(None) == ""
    assert outcomes.metric_reason("a driver's own words") == "other"
    # An engine's own bound is a leg reason, so the counter keeps it, as the ceiling alert reads.
    assert outcomes._OWN_BOUNDS <= LEG_REASONS


async def test_the_org_share_is_divided_across_processes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("server.core.ratelimit.effective_divisor", lambda shared=False: 2)
    monkeypatch.setattr(settings, "live_legs_in_flight_per_org", 8)
    assert broker.org_cap() == 4
    processes = [broker._Caps(), broker._Caps()]
    reg = registration(max_in_flight=100)
    running = 0
    peak = 0
    release = asyncio.Event()

    async def one(caps: broker._Caps) -> bool:
        nonlocal running, peak
        if not await caps.take(reg, until=time.monotonic() + 0.3):
            return False
        running += 1
        peak = max(peak, running)
        await release.wait()
        caps.give(reg)
        return True

    tasks = [asyncio.create_task(one(caps)) for caps in processes for _ in range(10)]
    await asyncio.sleep(0.4)
    release.set()
    taken = await asyncio.gather(*tasks)
    assert peak == 8 and taken.count(False) == 12


async def test_a_request_keeps_its_fan_out_when_processes_outnumber_the_cap(
    engine: ScriptedEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At 24 processes the default cap shares out under one leg a process, yet a request's
    legs still run `ORG_FLOOR` at once, and a fifth waits for a slot rather than refusing."""
    monkeypatch.setattr("server.core.ratelimit.effective_divisor", lambda shared=False: 24)
    assert broker.org_cap() == broker.ORG_FLOOR == 4
    legs = [leg(registration(f"r{n}"), engine) for n in range(5)]
    for one in legs:
        engine.script(one.id, Answer(delay_s=0.3))
    results = await broker.run(legs, time.monotonic() + 5, reach())
    assert _states(results) == [("searched", None)] * 5
    # By the order of the calls: the first four had all started before any of them ended,
    # and the fifth started only once one had.
    started = [engine.started_at[f"live:r{n}"] for n in range(5)]
    freed = min(engine.ended_at[f"live:r{n}"] for n in range(4))
    assert max(started[:4]) < freed <= started[4]
    # A cap under the floor stays the cap.
    monkeypatch.setattr(settings, "live_legs_in_flight_per_org", 2)
    assert broker.org_cap() == 2


async def test_legs_past_the_share_wait_in_arrival_order(
    engine: ScriptedEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "live_legs_in_flight_per_org", 1)
    legs = [leg(registration(f"r{n}"), engine) for n in range(3)]
    for one in legs:
        engine.script(one.id, Answer(delay_s=0.05))
    results = await broker.run(legs, time.monotonic() + 3, reach())
    assert {r.state for r in results} == {"searched"}
    order = sorted(engine.started_at, key=engine.started_at.__getitem__)
    assert order == ["live:r0", "live:r1", "live:r2"]
    assert engine.started_at["live:r1"] >= engine.ended_at["live:r0"]


async def test_a_leg_left_waiting_past_its_deadline_reads_budget(
    engine: ScriptedEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "live_legs_in_flight_per_org", 1)
    legs = [leg(registration("hung"), engine), leg(registration("waiting"), engine)]
    engine.script("live:hung", Hang())
    began = time.monotonic()
    results = await broker.run(legs, began + 0.6, reach())
    assert _states(results) == [("cut_off", "deadline"), ("skipped", "budget")]
    assert engine.calls["live:waiting"] == 0
    # It gave up once less than `live_leg_min_ms` was left.
    assert results[1].stats is not None
    assert results[1].stats.elapsed_ms / 1000 == pytest.approx(
        0.6 - 0.05 - settings.live_leg_min_ms / 1000, abs=0.1
    )


async def test_a_cancelled_waiter_leaves_the_queue_and_a_granted_one_hands_its_slot_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "live_legs_in_flight_per_org", 1)
    caps = broker._Caps()
    reg = registration()
    assert await caps.take(reg, until=time.monotonic() + 1)
    first = asyncio.create_task(caps.take(reg, until=time.monotonic() + 1))
    second = asyncio.create_task(caps.take(reg, until=time.monotonic() + 1))
    await asyncio.sleep(0)
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)
    caps.give(reg)
    assert await second
    # A waiter granted and then cut hands the slot to the one behind it.
    third = asyncio.create_task(caps.take(reg, until=time.monotonic() + 1))
    fourth = asyncio.create_task(caps.take(reg, until=time.monotonic() + 1))
    await asyncio.sleep(0)
    caps.give(reg)
    third.cancel()
    await asyncio.gather(third, return_exceptions=True)
    assert await fourth
    assert caps._org == {"acme": 1} and caps._reg == {("acme", reg.source_id): 1}
    assert not caps._waiting


async def test_every_classification_reads_before_any_leg_starts(
    engine: ScriptedEngine,
) -> None:
    read_done: list[float] = []

    class SlowReach(type(reach())):  # type: ignore[misc]
        async def admits(self, namespace: str, role: Any = None) -> bool | None:
            if namespace != "known":
                await asyncio.sleep(0.05)
            read_done.append(time.monotonic())
            return True

    slow = SlowReach(org="acme", subject="alice@example.com", principal="p")
    legs = [leg(registration(f"r{n}", namespace=f"ns{n}"), engine) for n in range(3)]
    legs.append(leg(registration("k", namespace="known"), engine))
    await broker.run(legs, time.monotonic() + 3, slow)
    starts = engine.started_at.values()
    assert min(starts) >= max(read_done)


async def test_unplaceable_items_are_withheld_and_counted(engine: ScriptedEngine) -> None:
    engine.script("live:docs", Answer(items=3, unplaceable=2))
    [result] = await broker.run([leg(registration(), engine)], time.monotonic() + 2, reach())
    assert result.withheld == {"unplaceable": 2} and result.rows == 3
    assert result.locators == ("team/docs/item-0", "team/docs/item-1", "team/docs/item-2")


_SUBJECT_KEYS = {
    "source_id",
    "source_name",
    "engine",
    "credential_mode",
    "operation_id",
    "digest",
    "params_digest",
    "state",
    "reason",
    "rows",
    "bytes",
    "rows_read",
    "bytes_read",
    "remote_query_id",
    "elapsed_ms",
    "from_cache",
    "estimate",
}


async def test_one_audit_row_per_leg_holds_no_value(
    engine: ScriptedEngine, rows: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "live_legs_in_flight_per_org", 1)
    tripped = registration("tripped")
    breaker = broker._breaker(tripped)
    for _ in range(3):
        breaker.record(False)
    params = {"customer": "value-only-in-the-params"}
    legs = [
        leg(tripped, engine),
        leg(registration("answers"), engine, op=operation(), params=params),
        leg(registration("hangs"), engine),
        leg(registration("waits"), engine),
        leg(registration("hidden", namespace="theirs"), engine),
    ]
    engine.script("live:hangs", Hang())
    await broker.run(legs, time.monotonic() + 0.6, reach(theirs=False))
    await drained()
    subjects = [r["subject"] for r in rows if r["event"] == "live.leg"]
    assert [(s["source_name"], s["state"], s["reason"]) for s in subjects] == [
        ("tripped", "unavailable", "breaker_open"),
        ("answers", "searched", ""),
        ("hangs", "cut_off", "deadline"),
        ("waits", "skipped", "budget"),
        ("hidden", "not_found", ""),
    ]
    assert all(set(s) == _SUBJECT_KEYS for s in subjects)
    text = json.dumps(subjects)
    assert "value-only-in-the-params" not in text and "question" not in text
    assert subjects[1]["operation_id"] == "recent" and len(subjects[1]["digest"]) == 64


async def test_a_private_leg_leaves_a_row_that_names_its_source_and_nothing_it_read(
    engine: ScriptedEngine, rows: list[dict[str, Any]]
) -> None:
    """Fails when a leg run under private work writes its state, reason, counts or time,
    or its breaker's transitions, to the audit log, where every reader of the source's
    namespace lists them: they say what a person's own account answered."""
    answers = registration("answers", credential_mode="connected", owner="alice@example.com")
    fails = registration("fails", credential_mode="connected", owner="alice@example.com")
    engine.script("live:answers", Answer(items=2))
    engine.script("live:fails", Fail())
    with private_work():
        for _ in range(3):
            legs = [leg(answers, engine), leg(fails, engine)]
            owner = reach(reader="alice@example.com")
            results = await broker.run(legs, time.monotonic() + 2, owner)
    await drained()
    assert [(r.state, r.rows) for r in results] == [("searched", 2), ("unavailable", 0)]
    assert broker._breaker(fails).state == "OPEN"
    assert [r["event"] for r in rows] == ["live.leg"] * 6
    assert [r["subject"] for r in rows[-2:]] == [
        {
            "source_id": reg.source_id,
            "source_name": reg.source_name,
            "engine": "native",
            "credential_mode": "connected",
            "operation_id": "",
            "digest": "",
            "private": True,
        }
        for reg in (answers, fails)
    ]
    assert {r["namespace"] for r in rows} == {"team"}


async def test_a_leg_with_an_audit_namespace_files_its_row_there_with_its_outcome(
    engine: ScriptedEngine, rows: list[dict[str, Any]]
) -> None:
    """Fails when a leg that names an audit namespace (a permission recheck's, under the
    copy's mirror) is filed under its registration's namespace, where a reader of the
    collection lists it, names its item, or loses its outcome codes under private work,
    which the recheck gauge reads; and when a leg without one leaves its registration's
    namespace."""
    mirror = "acl-" + "0" * 24
    rechecked = replace(
        leg(registration("rechecked"), engine),
        kind="verify",
        locator="doc://item",
        audit_namespace=mirror,
    )
    plain = leg(registration("plain"), engine)
    engine.script(rechecked.id, Fail())
    with private_work():
        await broker.run([rechecked, plain], time.monotonic() + 2, reach())
    await drained()
    filed = {r["subject"]["source_name"]: r for r in rows if r["event"] == "live.leg"}
    assert filed["rechecked"]["namespace"] == mirror
    assert filed["plain"]["namespace"] == "team"
    subject = filed["rechecked"]["subject"]
    assert (subject["state"], subject["reason"]) == ("unavailable", "upstream_error")
    assert "locators" not in subject and "doc://item" not in json.dumps(subject)
    assert "state" not in filed["plain"]["subject"]


async def test_service_legs_are_audited_as_service_runs_and_kept_out_of_the_request(
    engine: ScriptedEngine, rows: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kept out of the leg metrics too, whose shares the leg alerts read for callers."""
    counted: list[dict[str, Any]] = []
    monkeypatch.setattr(broker.metrics, "record_live_leg", lambda **kw: counted.append(kw))
    work = request_work.RequestWork()
    with request_work.bind(work):
        await broker.run_service_legs([leg(registration(), engine)], time.monotonic() + 2)
        assert broker.request_legs() == ()
    await drained()
    [row] = rows
    assert (row["event"], row["actor"]) == ("live.service_run", "system:live")
    assert engine.contexts["live:docs"].principal == "service"
    assert counted == []
    await broker.run([leg(registration(), engine)], time.monotonic() + 2, reach())
    assert [c["state"] for c in counted] == ["searched"]


async def test_the_request_record_gains_each_run_in_order(engine: ScriptedEngine) -> None:
    work = request_work.RequestWork()
    with request_work.bind(work):
        first = await broker.run([leg(registration("a"), engine)], time.monotonic() + 2, reach())
        second = await broker.run(
            [leg(registration("b"), engine), leg(registration("c"), engine)],
            time.monotonic() + 2,
            reach(),
        )
        assert broker.request_legs() == (*first, *second)
    assert broker.request_legs() == ()


async def test_a_leg_with_too_little_time_left_is_not_started(engine: ScriptedEngine) -> None:
    deadline = time.monotonic() + settings.live_leg_min_ms / 1000 / 2
    [result] = await broker.run([leg(registration(), engine)], deadline, reach())
    assert (result.state, result.reason) == ("cut_off", "deadline")
    assert engine.calls["live:docs"] == 0


async def test_a_clickhouse_leg_keeps_a_cancel_window(engine: ScriptedEngine) -> None:
    deadline = time.monotonic() + 5
    cut = deadline - broker._RESERVE_S
    native = leg(registration("n"), engine)
    clickhouse = leg(registration("c", engine="clickhouse"), engine)
    await broker.run([native, clickhouse], deadline, reach())
    ch = engine.contexts["live:c"]
    assert ch.request_deadline == pytest.approx(cut, abs=0.01)
    assert ch.deadline == pytest.approx(cut - CANCEL_WAIT_S, abs=0.01)
    plain = engine.contexts["live:n"]
    assert plain.deadline == plain.request_deadline == pytest.approx(cut, abs=0.01)
    # With one second left the window is half of it. The broker reads the clock after
    # `began` and before the engine records its start, so half of what was left at each
    # bounds the window, however long the machine took between them.
    began = time.monotonic()
    cut = began + 1 - broker._RESERVE_S
    await broker.run([leg(registration("c", engine="clickhouse"), engine)], began + 1, reach())
    ch = engine.contexts["live:c"]
    window = ch.request_deadline - ch.deadline
    assert (cut - engine.started_at["live:c"]) / 2 <= window <= (cut - began) / 2


async def test_a_registration_limit_shortens_the_leg_deadline(engine: ScriptedEngine) -> None:
    short = leg(registration(max_execution_s=0.3), engine)
    engine.script("live:docs", Hang())
    began = time.monotonic()
    [result] = await broker.run([short], began + 5, reach())
    assert (result.state, result.reason) == ("cut_off", "deadline")
    assert time.monotonic() - began < 1.0


async def test_a_runner_that_ignores_its_cancel_is_left_behind(engine: ScriptedEngine) -> None:
    cancels = 0

    async def stubborn(one: Leg, ctx: LegContext) -> EngineAnswer:
        nonlocal cancels
        while True:
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancels += 1
                if cancels > 1:
                    raise

    began = time.monotonic()
    [result] = await broker.run([leg(registration(), stubborn)], began + 0.6, reach())
    assert (result.state, result.reason) == ("cut_off", "deadline")
    assert time.monotonic() - began <= 0.6 + 0.25
    await asyncio.sleep(0)
    assert cancels == 2


async def test_each_leg_is_in_flight_against_the_runs_deadline_under_its_callers_transport(
    engine: ScriptedEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from server.observability import inflight, invocation

    monkeypatch.setattr(inflight, "_entries", set())
    engine.script("live:a", Answer(delay_s=0.3))
    began = time.monotonic()
    with invocation.bind({"transport": "mcp"}):
        run = asyncio.create_task(broker.run([leg(registration("a"), engine)], began + 2, reach()))
    await asyncio.sleep(0.1)
    (entry,) = inflight._entries
    assert (entry.kind, entry.transport) == ("live_leg", "mcp")
    assert entry.budget_s is not None and 1.5 < entry.budget_s <= 2
    [result] = await run
    assert result.state == "searched" and inflight._entries == set()


async def test_a_cancelled_run_cancels_its_legs_and_audits_each(
    engine: ScriptedEngine, rows: list[dict[str, Any]]
) -> None:
    legs = [leg(registration(name), engine) for name in ("done", "slow", "slower")]
    engine.script("live:slow", Answer(delay_s=10))
    engine.script("live:slower", Answer(delay_s=10))
    task = asyncio.create_task(broker.run(legs, time.monotonic() + 30, reach()))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0)
    assert engine.cancelled == {"live:slow", "live:slower"}
    await drained()
    assert [(r["subject"]["source_name"], r["subject"]["state"]) for r in rows] == [
        ("done", "searched"),
        ("slow", "cut_off"),
        ("slower", "cut_off"),
    ]


async def test_a_cancel_while_the_rows_are_masked_still_audits_every_leg(
    engine: ScriptedEngine, rows: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The legs that ran queried their upstreams: a caller's cancel that lands while
    their field-class masking reads leaves an audit row for each."""
    from server.knowledge.app import field_masking

    masking = asyncio.Event()

    async def slow(found: Any) -> Any:
        masking.set()
        await asyncio.sleep(30)
        return [r for _, r in found]

    monkeypatch.setattr(field_masking, "mask_live_results", slow)
    legs = [leg(registration(name), engine) for name in ("a", "b")]
    task = asyncio.create_task(broker.run(legs, time.monotonic() + 5, reach()))
    await asyncio.wait_for(masking.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await drained()
    assert [(r["subject"]["source_name"], r["subject"]["state"]) for r in rows] == [
        ("a", "searched"),
        ("b", "searched"),
    ]


async def test_a_cancel_during_the_audit_insert_still_writes_every_row(
    engine: ScriptedEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    written: list[str] = []
    gate = asyncio.Event()

    async def slow_emit(
        event: str, org: str, namespace: str, actor: str, subjects: Any, *a: Any
    ) -> None:
        await gate.wait()
        written.extend(s["source_name"] for s in subjects)

    monkeypatch.setattr(broker, "_emit", slow_emit)
    legs = [leg(registration(name), engine) for name in ("a", "b")]
    task = asyncio.create_task(broker.run(legs, time.monotonic() + 5, reach()))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    gate.set()
    await drained()
    assert sorted(written) == ["a", "b"]


async def test_each_leg_context_draws_its_own_nonce(engine: ScriptedEngine) -> None:
    from server.core.logging_config import request_id_var

    await asyncio.gather(
        broker.run_service_legs([leg(registration("a"), engine)], time.monotonic() + 2),
        broker.run_service_legs([leg(registration("b"), engine)], time.monotonic() + 2),
    )
    a, b = engine.contexts["live:a"], engine.contexts["live:b"]
    assert a.request_id == b.request_id == "svc" and a.nonce != b.nonce
    token = request_id_var.set("req-1")
    try:
        await asyncio.gather(
            broker.run([leg(registration("c"), engine)], time.monotonic() + 2, reach()),
            broker.run([leg(registration("d"), engine)], time.monotonic() + 2, reach()),
        )
    finally:
        request_id_var.reset(token)
    c, d = engine.contexts["live:c"], engine.contexts["live:d"]
    assert c.request_id == d.request_id == "req-1" and c.nonce != d.nonce


async def test_a_leg_runs_in_a_span_named_after_it_and_sends_its_traceparent(
    engine: ScriptedEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    real_get_tracer = trace.get_tracer

    def get_tracer(name: str, *a: Any, **kw: Any) -> Any:
        if name == "loom.handlers":
            return provider.get_tracer(name)
        return real_get_tracer(name, *a, **kw)

    monkeypatch.setattr(trace, "get_tracer", get_tracer)
    reg = registration()
    await broker.run(
        [leg(reg, engine), leg(reg, engine, leg_id="op", op=operation())],
        time.monotonic() + 2,
        reach(),
    )
    finished = exporter.get_finished_spans()
    # Each leg runs in a trace of its own, under its `live.leg` root.
    leg_roots = {s.context.span_id: s for s in finished if s.name == "live.leg"}
    spans = {s.name: s for s in finished if s.name != "live.leg"}
    assert len(leg_roots) == 2
    assert set(spans) == {"live search docs", "live recent"}
    assert {s.parent.span_id for s in spans.values()} == set(leg_roots)
    span = spans["live search docs"]
    context = span.get_span_context()
    assert engine.traceparents["live:docs"] == (
        f"00-{context.trace_id:032x}-{context.span_id:016x}-{int(context.trace_flags):02x}"
    )
    assert dict(span.attributes or {}) == {
        "loom.live.engine": "native",
        "loom.live.registration": reg.source_id,
        "loom.live.outcome": "searched",
    }
