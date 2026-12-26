"""Requests, answers and live legs in flight: each one's age against its budget, the three
gauges read from them, and the one warning an entry logs at twice its budget."""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import logging
from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel
from starlette.requests import ClientDisconnect

import server.auth.bearer as bearer_mod
from server.assistant.app import routes, runtime
from server.auth.jwt import AuthInfo
from server.core import request_work
from server.core.diagnostics import private_work
from server.core.logging_config import request_id_var
from server.core.request_work import RequestWork
from server.observability import budgets, inflight, invocation, ledger
from server.observability.budget_shape import note_budget_shape
from server.observability.consumer import set_current_consumer
from server.operations.base import Operation, Role
from server.operations.registry import OPERATIONS_BY_NAME
from server.settings import settings
from server.settings.catalog import OP_BUDGETS_P99_MS, OP_SHAPE_BUDGETS_P99_MS
from server.tasks.api.models_task import MAX_WAIT_SECONDS
from server.transport import gates, mcp_call, mcp_ledger
from tests.unit._mcp_request import handle_request
from tests.unit.clock_fake import ManualClock
from tests.unit.test_assistant_authorization import HEADERS, NS, ORG, QUESTION, ROUTE, _caller
from tests.unit.test_assistant_authorization import _org_slot as org_slot
from tests.unit.test_assistant_authorization import _row as answer_row
from tests.unit.test_assistant_authorization import client as client
from tests.unit.test_assistant_authorization import world as world

T0 = 1000.0


@pytest.fixture(autouse=True)
def registry(monkeypatch: pytest.MonkeyPatch) -> set[inflight.Entry]:
    """An empty registry of this test's own: other tests leave answers open."""
    entries: set[inflight.Entry] = set()
    monkeypatch.setattr(inflight, "_entries", entries)
    return entries


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> ManualClock:
    clock = ManualClock(t=T0)
    monkeypatch.setattr(inflight.time, "perf_counter", clock)
    return clock


def _counts(kind: str) -> dict[str, int]:
    return {t: r.count for (k, t), r in inflight.snapshot().items() if k == kind}


def test_an_answer_at_twice_its_time_to_live_reads_its_age_and_ratio(clock: ManualClock) -> None:
    entry = inflight.open_entry("answer", transport="http", budget_s=600)
    assert entry is not None
    clock.advance(1200)
    assert inflight.snapshot()[("answer", "http")] == inflight.Reading(1, 1200.0, 2.0)
    entry.close()
    entry.close()  # a second close does nothing
    assert inflight.snapshot()[("answer", "http")] == inflight.Reading()


def test_a_requests_age_is_its_loom_time(clock: ManualClock) -> None:
    with inflight.track("request", "mcp") as entry:
        assert entry is not None
        bag = RequestWork(provider_wait_ms=3000.0, gate_wait_ms=1000.0)
        inflight.attach_work(bag)
        clock.advance(10)
        assert entry.age_s(clock.t) == pytest.approx(6.0)
        # A provider call in flight since +4 s counts up to now.
        bag.provider_wait_ms, bag.gate_wait_ms = 0.0, 0.0
        bag.provider_calls, bag.provider_since = 1, T0 + 4
        assert entry.age_s(clock.t) == pytest.approx(4.0)
        assert inflight.snapshot()[("request", "mcp")].oldest_age_s == pytest.approx(4.0)


def test_a_requests_budget_is_the_one_its_op_holds_it_to(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "latency_budget_multiplier", 1.5)
    with inflight.track("request", "http") as entry:
        assert entry is not None and entry.budget_s is None
        inflight.set_budget("tools/call")  # a label that is no op
        assert entry.budget_s is None and entry.op == ""
        inflight.set_budget("assistant.ask")
        assert (entry.op, entry.budget_s) == ("assistant.ask", pytest.approx(30 * 1.5))
        budgets.get_overrides().set("assistant.ask", 4000)
        try:
            inflight.set_budget("assistant.ask")
        finally:
            budgets.get_overrides().clear("assistant.ask")
        assert entry.budget_s == pytest.approx(4 * 1.5)


def test_an_entry_without_a_budget_adds_no_ratio(clock: ManualClock) -> None:
    inflight.open_entry("answer", transport="mcp", budget_s=None)
    inflight.open_entry("answer", transport="mcp", budget_s=0)
    clock.advance(5)
    assert inflight.snapshot()[("answer", "mcp")] == inflight.Reading(2, 5.0, 0.0)


def test_a_requests_budget_is_its_ops_largest_for_its_consumer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "latency_budget_multiplier", 1.0)
    monkeypatch.setattr(settings, "latency_budget_overrides_by_consumer", '{"bench": {"*": "10x"}}')
    largest_s = max(OP_SHAPE_BUDGETS_P99_MS["memory.delete"].values()) / 1000
    assert largest_s > OP_BUDGETS_P99_MS["memory.delete"] / 1000

    def request() -> None:  # in a context of its own: the consumer stays in it
        set_current_consumer("")  # no request in flight: nothing to resolve
        with inflight.track("request", "http") as entry:
            assert entry is not None
            inflight.set_budget("memory.delete")
            assert entry.budget_s == pytest.approx(largest_s)
            set_current_consumer("bench")  # binding the consumer resolves the budget again
            assert entry.budget_s == pytest.approx(largest_s * 10)

    contextvars.copy_context().run(request)


def test_a_refusal_row_leaves_its_calls_entry_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "latency_budget_multiplier", 1.0)
    monkeypatch.setattr(settings, "latency_budget_overrides_by_consumer", '{"bench": {"*": "10x"}}')
    monkeypatch.setattr(ledger, "emit_agent_event", lambda **_: None)
    largest_s = max(OP_SHAPE_BUDGETS_P99_MS["memory.delete"].values()) / 1000
    alice = AuthInfo("alice", "o", ("n",), (Role.WRITER,), False)

    def call() -> None:  # in a context of its own: the consumer stays in it
        set_current_consumer("")
        with inflight.track("request", "mcp") as entry:
            assert entry is not None
            bag = request_work.begin()
            inflight.attach_work(bag)
            # The row binds a fresh bag and the consumer the connection names, in its own
            # context: the call keeps its bag and its budget.
            mcp_ledger.emit_token_refusal(
                "memory.delete", alice, error_code="NAMESPACE_NOT_ACCESSIBLE", consumer="bench"
            )
            assert entry.work is bag
            assert (entry.op, entry.budget_s) == ("memory.delete", pytest.approx(largest_s))

    contextvars.copy_context().run(call)


def test_a_request_whose_shape_is_noted_late_is_not_read_against_its_base_budget(
    clock: ManualClock, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    caplog.set_level(logging.WARNING, logger=inflight.__name__)
    monkeypatch.setattr(settings, "latency_budget_multiplier", 1.0)
    base_s = OP_BUDGETS_P99_MS["code.symbol"] / 1000
    largest_s = max(OP_SHAPE_BUDGETS_P99_MS["code.symbol"].values()) / 1000

    def request() -> None:  # in a context of its own: the shape stays in it
        with inflight.track("request", "mcp") as entry:
            assert entry is not None
            inflight.set_budget("code.symbol")
            clock.advance(2 * base_s)  # its handler notes its shape only after its lookup
            assert inflight.snapshot()[("request", "mcp")].max_ratio < 2
            note_budget_shape("lead")
            assert entry.budget_s == pytest.approx(largest_s)

    contextvars.copy_context().run(request)
    assert caplog.messages == []


def test_a_long_poll_is_read_against_its_ops_budget_which_prices_its_wait(
    clock: ManualClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "latency_budget_multiplier", 1.0)
    with inflight.track("request", "http") as entry:
        assert entry is not None
        inflight.set_budget("task.pull")
        assert entry.budget_s == pytest.approx(MAX_WAIT_SECONDS + 3)
        clock.advance(2 * (MAX_WAIT_SECONDS + 3))
        assert inflight.snapshot()[("request", "http")].max_ratio == pytest.approx(2.0)


def test_private_work_opens_no_entry_and_a_marked_request_is_left_out(
    clock: ManualClock, registry: set[inflight.Entry]
) -> None:
    with private_work():
        assert inflight.open_entry("live_leg", transport="mcp", budget_s=1) is None
        with inflight.track("request", "mcp") as entry:
            assert entry is None
    assert registry == set()
    with inflight.track("request", "http") as entry:
        inflight.attach_work(RequestWork(mirror_marked=True))
        clock.advance(10)
        assert _counts("request") == {"http": 0, "mcp": 0, "other": 0}
        assert entry in registry


def test_a_later_entry_of_a_marked_batch_is_left_out_with_its_answer(
    clock: ManualClock, caplog: pytest.LogCaptureFixture, registry: set[inflight.Entry]
) -> None:
    caplog.set_level(logging.WARNING, logger=inflight.__name__)
    with request_work.http_owner({}):
        with inflight.track("request", "mcp"):
            inflight.attach_work(request_work.begin())
            assert request_work.mark_mirrored()
        with inflight.track("request", "mcp") as later:
            inflight.attach_work(request_work.begin())  # each entry's bag is fresh
            inflight.set_budget("memory.search")
            answer = inflight.open_entry("answer", transport="mcp", budget_s=1)
            clock.advance(1000)
            assert registry == {later, answer}
            assert _counts("request") == _counts("answer") == {"http": 0, "mcp": 0, "other": 0}
            assert caplog.messages == []
    assert answer is not None
    answer.close()


def test_a_mirrored_answer_opens_no_entry(
    world: Any, monkeypatch: pytest.MonkeyPatch, registry: set[inflight.Entry]
) -> None:
    monkeypatch.setattr(runtime, "_mirror_admission", AsyncMock(return_value=True))
    ticket = asyncio.run(runtime.open_answer(_caller(), ORG, NS))
    assert ticket.mirrored and ticket.inflight is None and registry == set()
    ticket.release()


def test_an_answer_whose_response_holds_its_slot_is_in_flight_until_it_gives_it_back(
    world: Any, registry: set[inflight.Entry]
) -> None:
    ticket = asyncio.run(runtime.open_answer(_caller(), ORG, NS))
    assert ticket.inflight in registry
    ticket.slot_held_by_response = True
    ticket.release()
    assert ticket.inflight in registry
    ticket.give_back_slot()
    assert registry == set()


def test_every_kind_and_transport_is_a_series_and_an_unknown_transport_is_other() -> None:
    assert len(inflight.snapshot()) == 9
    inflight.open_entry("live_leg", transport="", budget_s=1)
    inflight.open_entry("live_leg", transport="scim", budget_s=1)
    assert _counts("live_leg") == {"http": 0, "mcp": 0, "other": 2}


def test_a_streamed_chat_answer_is_in_flight_until_it_ends(
    client: Any, monkeypatch: pytest.MonkeyPatch, registry: set[inflight.Entry]
) -> None:
    http, _ = client
    during: list[tuple[dict[str, int], dict[str, int]]] = []
    real = runtime.agent.run

    def run(*args: Any, **kwargs: Any) -> Any:
        during.append((_counts("answer"), _counts("request")))
        return real(*args, **kwargs)

    monkeypatch.setattr(runtime.agent, "run", run)
    r = http.post(ROUTE, headers=HEADERS, json={"stream": True, "messages": QUESTION})
    assert r.status_code == 200 and r.text.rstrip().endswith("data: [DONE]")
    # The chat route has no request entry: its answer is the call.
    assert during == [
        ({"http": 1, "mcp": 0, "other": 0}, {"http": 0, "mcp": 0, "other": 0}),
    ]
    assert registry == set()


def test_an_answer_whose_client_left_is_no_longer_in_flight(
    world: Any, monkeypatch: pytest.MonkeyPatch, registry: set[inflight.Entry]
) -> None:
    monkeypatch.setattr(routes, "emit_agent_event", lambda **_: None)

    async def body() -> Any:
        yield b"data: {}\n\n"

    async def run() -> None:
        ticket = await runtime.open_answer(_caller(), ORG, NS)
        assert ticket.inflight in registry
        response = routes._AnswerStream(
            body(), routes._Held(ticket, answer_row(), org_slot(ORG), [])
        )

        async def send(message: dict[str, Any]) -> None:
            raise OSError("the client's socket closed")

        async def receive() -> dict[str, Any]:
            return {"type": "http.disconnect"}

        with pytest.raises(ClientDisconnect):
            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)

    asyncio.run(run())
    assert registry == set()


def test_a_chat_answer_refused_before_admission_opens_no_entry(
    client: Any, world: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[Any] = []
    real = inflight.open_entry

    def spy(*args: Any, **kwargs: Any) -> Any:
        opened.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(inflight, "open_entry", spy)
    http, _ = client
    world.denied = True
    assert http.post(ROUTE, headers=HEADERS, json={"messages": QUESTION}).status_code == 403
    assert opened == []


def test_an_assistant_ask_call_is_tracked_by_its_answer(
    world: Any, monkeypatch: pytest.MonkeyPatch, registry: set[inflight.Entry]
) -> None:
    during: list[list[tuple[str, str]]] = []
    real = runtime.agent.run

    def run(*args: Any, **kwargs: Any) -> Any:
        during.append(sorted((e.kind, e.transport) for e in registry))
        return real(*args, **kwargs)

    monkeypatch.setattr(runtime.agent, "run", run)

    async def ask() -> None:
        with invocation.http_call({}, runtime.ASSISTANT_OP):
            request_work.begin()
            await runtime.ask(_caller(), ORG, NS, QUESTION)

    asyncio.run(ask())
    assert during == [[("answer", "http")]]
    assert registry == set()


def test_a_cancelled_call_is_no_longer_in_flight(registry: set[inflight.Entry]) -> None:
    async def run() -> None:
        started = asyncio.Event()

        async def call() -> None:
            with invocation.http_call({}, "memory.search"):
                started.set()
                await asyncio.Event().wait()  # until cancelled

        task = asyncio.create_task(call())
        await started.wait()
        assert [(e.kind, e.op) for e in registry] == [("request", "memory.search")]
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert registry == set()


@pytest.fixture
def op_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, list[Any]]]:
    """POST /v1/memory.unlock as alice, its gates admitting, with a handler that records the
    request's entry and raises when its key says so."""
    from server.transport import http as http_mod

    base = OPERATIONS_BY_NAME["memory.unlock"]
    seen: list[Any] = []

    async def handler(inp: Any) -> Any:
        (entry,) = inflight._entries
        seen.append((dataclasses.replace(entry), entry.work is request_work.current()))
        if inp.memory_key == "fails":
            raise RuntimeError("the handler failed")
        return base.output_model.model_construct(unlocked=True)

    async def admit(_op: Any, _response: Any, call: Any, _payload: Any) -> gates.Target:
        call.identity.update(org="o", namespace="n")
        return gates.Target(org="o", namespace="n", named_namespace="n", register_namespace="n")

    async def nothing(*_: Any, **__: Any) -> None:
        return None

    alice = AuthInfo("alice", "o", ("n",), (Role.WRITER,), False)
    monkeypatch.setattr(http_mod, "ALL_OPERATIONS", [dataclasses.replace(base, handler=handler)])
    monkeypatch.setattr(type(settings), "auth_actually_required", lambda self: True)
    monkeypatch.setattr(bearer_mod, "authenticate_token", AsyncMock(return_value=alice))
    monkeypatch.setattr(http_mod, "_authorize", admit)
    monkeypatch.setattr(http_mod, "_rate_limit", lambda *a, **k: None)
    monkeypatch.setattr(http_mod, "_emit_event", lambda *a, **k: None)
    monkeypatch.setattr("server.transport._common.emit_op_audit", nothing)
    monkeypatch.setattr("server.transport._common.emit_budget_violation", nothing)
    app = FastAPI()
    app.include_router(http_mod.build_router())
    with TestClient(app, raise_server_exceptions=False) as http:
        yield http, seen


@pytest.mark.parametrize("key", ["k", "fails"])
def test_an_http_op_is_in_flight_under_its_consumers_budget_until_it_answers(
    op_client: tuple[TestClient, list[Any]],
    registry: set[inflight.Entry],
    monkeypatch: pytest.MonkeyPatch,
    key: str,
) -> None:
    http, seen = op_client
    # alice's token falls back to its subject class.
    monkeypatch.setattr(settings, "latency_budget_overrides_by_consumer", '{"user": {"*": "3x"}}')
    body = {"org": "o", "namespace": "n", "agent": "a", "memory_key": key, "reason": "t"}
    headers = {"Authorization": "Bearer t", "X-Request-Id": "req-7"}
    r = http.post("/v1/memory.unlock", json=body, headers=headers)
    assert r.status_code == (200 if key == "k" else 500)
    ((entry, bag_attached),) = seen
    op = OPERATIONS_BY_NAME["memory.unlock"]
    budget_s = op.budget_p99_ms * 3 * settings.latency_budget_multiplier / 1000
    assert (entry.kind, entry.transport, entry.op) == ("request", "http", "memory.unlock")
    assert entry.budget_s == pytest.approx(budget_s)
    assert entry.request_id == "req-7" and bag_attached
    assert registry == set()


class _ProbeIn(BaseModel):
    text: str = ""


class _ProbeOut(BaseModel):
    text: str = ""


def test_an_mcp_tool_call_is_in_flight_under_its_budget_with_its_request_id(
    monkeypatch: pytest.MonkeyPatch, registry: set[inflight.Entry]
) -> None:
    seen: list[tuple[Any, ...]] = []

    async def handler(inp: _ProbeIn) -> _ProbeOut:
        (entry,) = registry
        rid = request_id_var.get()
        seen.append((entry.kind, entry.transport, entry.op, entry.request_id, rid))
        seen.append((entry.budget_s, entry.work is request_work.current()))
        return _ProbeOut(text=inp.text)

    async def no_defaults(*_: Any, **__: Any) -> None:
        return None

    op = Operation(
        name="test.inflight_probe",
        input_model=_ProbeIn,
        output_model=_ProbeOut,
        handler=handler,
        idempotent=True,
        required_role=Role.VIEWER,
    )
    monkeypatch.setitem(OP_BUDGETS_P99_MS, op.name, 1500)
    monkeypatch.setitem(OP_SHAPE_BUDGETS_P99_MS, op.name, {"deep": 6000})
    # A call with no token is the anonymous class's.
    monkeypatch.setattr(
        settings, "latency_budget_overrides_by_consumer", '{"anonymous": {"*": "3x"}}'
    )
    monkeypatch.setitem(OPERATIONS_BY_NAME, op.name, op)
    monkeypatch.setitem(mcp_call.TOOLS_BY_NAME, "loom_test_inflight_probe", op)
    monkeypatch.setattr(mcp_call, "_caller_defaults", no_defaults)
    params = {"name": "loom_test_inflight_probe", "arguments": {"text": "x"}}
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}
    answer = asyncio.run(handle_request(call))
    assert answer is not None and answer["result"]["isError"] is False
    (kind, transport, op_name, entry_rid, bound_rid), (budget_s, bag_attached) = seen
    assert (kind, transport, op_name) == ("request", "mcp", op.name)
    # Its largest shape's budget, for its consumer.
    assert budget_s == pytest.approx(6 * 3 * settings.latency_budget_multiplier)
    assert entry_rid == bound_rid and entry_rid and bag_attached
    assert registry == set()


def _gauges() -> dict[str, Any]:
    made: dict[str, Any] = {}

    class Meter:
        def create_observable_gauge(self, name: str, *, callbacks: list[Any], **_: Any) -> None:
            (made[name],) = callbacks

    inflight.register(Meter())
    return made


def _points(gauge: Any) -> dict[tuple[str, str], float]:
    return {(o.attributes["kind"], o.attributes["loom.transport"]): o.value for o in gauge(None)}


def test_the_gauges_of_one_export_read_one_snapshot_and_survive_a_corrupt_entry(
    clock: ManualClock,
) -> None:
    gauges = _gauges()
    assert list(gauges) == [
        "loom.inflight.oldest_age_s",
        "loom.inflight.count",
        "loom.inflight.oldest_budget_ratio",
    ]
    age, count, ratio = gauges.values()
    inflight.open_entry("live_leg", transport="mcp", budget_s=4)
    clock.advance(2)
    first = _points(age)
    assert len(first) == 9
    # Work that opens and time that passes while an export runs show in the next one.
    inflight.open_entry("live_leg", transport="mcp", budget_s=4)
    clock.advance(2)
    exported = [first, _points(count), _points(ratio)]
    assert [p[("live_leg", "mcp")] for p in exported] == [2.0, 1, pytest.approx(0.5)]
    exported = [_points(gauge) for gauge in (age, count, ratio)]
    assert [p[("live_leg", "mcp")] for p in exported] == [4.0, 2, pytest.approx(1.0)]

    class Broken:
        @property
        def mirror_marked(self) -> bool:
            raise RuntimeError("a torn entry")

    broken = inflight.open_entry("request", transport="http", budget_s=1)
    assert broken is not None
    broken.work = Broken()  # type: ignore[assignment]
    assert [list(gauge(None)) for gauge in gauges.values()] == [[], [], []]


def test_an_entry_logs_one_stuck_line_when_it_first_reaches_twice_its_budget(
    clock: ManualClock, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    caplog.set_level(logging.WARNING, logger=inflight.__name__)
    monkeypatch.setattr(settings, "latency_budget_multiplier", 1.0)
    budgets.get_overrides().set("memory.search", 200)
    try:
        with inflight.track("request", "http"):
            inflight.set_budget("memory.search")
            inflight.note_request("r-1")
            clock.advance(0.3)
            inflight.snapshot()
            assert caplog.messages == []
            clock.advance(0.2)
            inflight.snapshot()
            clock.advance(1)
            for _ in range(3):
                inflight.snapshot()
    finally:
        budgets.get_overrides().clear("memory.search")
    assert caplog.messages == [
        "work in flight at 2.5 times its budget: kind=request op=memory.search request=r-1 "
        "age_s=0.500 budget_s=0.200"
    ]
    caplog.clear()
    inflight.open_entry("answer", transport="http", budget_s=10)
    clock.advance(20)
    inflight.snapshot()
    assert caplog.messages == [
        "work in flight at 2.0 times its budget: kind=answer op=- request=- age_s=20.000 "
        "budget_s=10.000"
    ]
