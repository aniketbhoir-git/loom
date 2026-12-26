"""The request metrics: `loom.requests`, `loom.request.duration` and `loom.request.errors`
tick from the ledger rows `sli_minute` counts, with closed attributes only, and the two
refusal counters cover what writes no row (a token that cannot be checked, a process that
refuses before any route runs)."""

from __future__ import annotations

import functools
import re
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel

from server.auth import revocation
from server.auth.jwt import AuthInfo, AuthUnavailable, TokenError, mint_token
from server.core.errors import BackendUnavailableError, ValidationError
from server.observability import invocation, ledger, metrics, otel, otel_exporters
from server.operations.base import OP_BUDGETS_P99_MS, Operation, Role
from server.operations.registry import OPERATIONS_BY_NAME
from server.transport._common import sli_columns
from tests.unit.delegation_tokens import delegation_token

ROOT = Path(__file__).resolve().parents[2]
_DURATION_KEYS = {"loom.operation", "loom.transport", "loom.slo_class", "loom.status_class"}
_REQUEST_KEYS = _DURATION_KEYS | {"loom.over_budget"}
_ERROR_KEYS = {"loom.error_code", "loom.transport", "loom.status_class"}
_IDENTITY = {"org": "acme", "namespace": "shop", "agent": "-", "user_id": "-", "session_id": "-"}


class _Emitter:
    batch_repeats = 0
    dropped_batch_repeat = 0

    def __init__(self) -> None:
        self.rows: list[Any] = []

    def emit(self, event: Any) -> None:
        self.rows.append(event)


@pytest.fixture
def emitter(monkeypatch: pytest.MonkeyPatch) -> _Emitter:
    fake = _Emitter()
    monkeypatch.setattr(ledger, "get_emitter", lambda: fake)
    monkeypatch.setattr("server.observability.events.get_emitter", lambda: fake)
    return fake


@pytest.fixture
def reader(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The request and refusal instruments on an in-memory meter."""
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    # The series limit the server's own reader has: the SDK's default of 2000 is below
    # one series per op, transport and status class.
    limits = otel_exporters._metric_reader_kwargs()["cardinality_limits"]
    memory = InMemoryMetricReader(cardinality_limits=limits)
    meter = MeterProvider(metric_readers=[memory]).get_meter("test")
    for name in ("_request_counter", "_request_duration", "_request_errors"):
        monkeypatch.setattr(otel, name, None)
    for name in (
        "_auth_refusals",
        "_agents_provisioned",
        "_process_refusals",
        "_paid_errors",
        "_read_audience",
    ):
        monkeypatch.setattr(metrics, name, None)
    otel.init_request_instruments(meter)
    metrics._init_auth_instruments(meter)
    monkeypatch.setattr(
        metrics, "_paid_errors", meter.create_counter("loom.ops.paid_errors", unit="1")
    )
    return memory


def _points(memory: Any, name: str) -> list[tuple[dict[str, Any], float]]:
    """(attributes, value) of every point of `name` with a non-zero value; a histogram's
    value is its count."""
    data = memory.get_metrics_data()
    out = []
    for rm in data.resource_metrics if data else ():
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                if metric.name != name:
                    continue
                for p in metric.data.data_points:
                    value = p.count if hasattr(p, "count") else p.value
                    if value:
                        out.append((dict(p.attributes), value))
    return out


def _total(memory: Any, name: str, where: dict[str, str] | None = None) -> float:
    where = where or {}
    return sum(v for a, v in _points(memory, name) if all(a.get(k) == x for k, x in where.items()))


def _fault_ratio(memory: Any) -> float:
    """The server-fault ratio as docs/operations/monitoring.md writes it, over the points:
    (S + A + P) / (T + A + P). The request terms read only points that carry a status
    class, so a build that exports none is in neither term."""
    requests = [(a, v) for a, v in _points(memory, "loom.requests") if "loom.status_class" in a]
    s = sum(v for a, v in requests if a["loom.status_class"] == "server")
    t = sum(v for _, v in requests)
    a = sum(
        v
        for x, v in _points(memory, "loom.auth.refusals")
        if x.get("reason") == "unavailable"
        and x.get("loom.surface") == "op"
        and x.get("loom.transport") in ("http", "mcp")
    )
    p = sum(
        v
        for x, v in _points(memory, "loom.process.refusals")
        if x.get("loom.surface") == "op" and x.get("loom.error_code") != "PROCESS_STOPPING"
    )
    return (s + a + p) / (t + a + p)


def _emit(op_name: str, transport: str = "http", **kw: Any) -> None:
    kw.setdefault("success", True)
    kw.setdefault("error_code", "")
    ledger.emit_agent_event(
        op_name=op_name,
        identity=kw.pop("identity", _IDENTITY),
        request_id="r",
        latency_ms=kw.pop("latency_ms", 5),
        **sli_columns(op_name, transport),
        **kw,
    )


# ---------------------------------------------------------------- what ticks


def test_a_row_sli_minute_counts_ticks_once_and_no_other_row_does(
    reader: Any, emitter: _Emitter, monkeypatch: pytest.MonkeyPatch
) -> None:
    _emit("memory.set")
    _emit("memory.search", "mcp", success=False, error_code="VALIDATION_FAILED")
    assert sorted(a["loom.status_class"] for a, _ in _points(reader, "loom.requests")) == [
        "client",
        "ok",
    ]
    before = _total(reader, "loom.requests")
    # A verdict row, a row with no SLO class (no op), a mirror's row, a code store's row:
    # no tick.
    _emit("memory.ask", kind="verdict")
    _emit("mcp.initialize", "mcp")
    _emit("loom_activate", "mcp")
    _emit("prompts.loom", "mcp")
    _emit("memory.set", identity={**_IDENTITY, "namespace": "acl-" + "0" * 24})
    _emit("memory.search", identity={**_IDENTITY, "namespace": "crs-" + "0" * 24})
    # A marked row, whether or not its claim was taken.
    monkeypatch.setattr("server.core.request_work.mirror_marked", lambda: True)
    for claimed in (True, False):
        monkeypatch.setattr(ledger, "_dispatch_event", lambda event, c=claimed: c)
        _emit("memory.set")
        _emit("knowledge.download", success=False, error_code="REQUEST_INTERRUPTED")
    assert _total(reader, "loom.requests") == before == 2
    assert all(set(a) == _REQUEST_KEYS for a, _ in _points(reader, "loom.requests"))
    assert all(set(a) == _DURATION_KEYS for a, _ in _points(reader, "loom.request.duration"))


def test_refusals_before_dispatch_tick_as_their_rows_do(reader: Any, emitter: _Emitter) -> None:
    from server.assistant.app import routes
    from server.transport import mcp_call
    from server.transport.mcp_ledger import emit_token_refusal

    eve = AuthInfo(
        subject="eve",
        org="acme",
        namespaces=("shop",),
        roles=(Role.WRITER,),
        is_service_account=False,
    )
    emit_token_refusal("memory.set", eve, error_code="NAMESPACE_NOT_ACCESSIBLE")
    mcp_call._emit_refused(
        "memory.set",
        {"org": "acme", "namespace": "shop"},
        error_code="UNKNOWN_ARGUMENT",
        request_id="r",
    )
    row = routes._Row(eve, "acme", "shop", "rid-1", invocation.OpenCall(None, None, {}))
    row.write(None)
    assert len(emitter.rows) == 3
    assert sorted(
        (a["loom.operation"], a["loom.transport"], a["loom.status_class"])
        for a, _ in _points(reader, "loom.requests")
    ) == [("assistant.ask", "http", "ok"), ("memory.set", "mcp", "client")]
    assert _total(reader, "loom.requests") == 3


def test_an_unverified_answer_is_a_server_row_with_an_empty_code(
    reader: Any, emitter: _Emitter
) -> None:
    _emit("memory.get", server_fault=True)
    assert [a for a, _ in _points(reader, "loom.requests")] == [
        {
            "loom.operation": "memory.get",
            "loom.transport": "http",
            "loom.slo_class": "read",
            "loom.status_class": "server",
            "loom.over_budget": "false",
        }
    ]
    assert [a for a, _ in _points(reader, "loom.request.errors")] == [
        {"loom.error_code": "", "loom.transport": "http", "loom.status_class": "server"}
    ]
    for name in ("loom.requests", "loom.request.duration", "loom.request.errors"):
        assert not any("success" in a for a, _ in _points(reader, name))


def test_an_ok_call_over_its_budget_carries_loom_over_budget(
    reader: Any, emitter: _Emitter
) -> None:
    """`loom.over_budget` is `sli_minute.slow`'s predicate on the ledger row: an ok call
    whose `latency_ms` passes its `budget_ms`. A refusal over it is "false", and the
    duration histogram keeps its four attributes."""
    budget = sli_columns("memory.get", "http")["budget_ms"]
    _emit("memory.get", latency_ms=budget + 1)
    _emit("memory.get", latency_ms=budget)
    _emit("memory.get", latency_ms=budget + 1, success=False, error_code="VALIDATION_FAILED")
    _emit(
        "memory.get",
        latency_ms=budget + 1,
        success=False,
        error_code="INTERNAL_ERROR",
        error=RuntimeError("x"),
    )
    assert [row.budget_ms for row in emitter.rows] == [budget] * 4
    counts = {
        (a["loom.status_class"], a["loom.over_budget"]): v
        for a, v in _points(reader, "loom.requests")
    }
    assert counts == {
        ("ok", "true"): 1,
        ("ok", "false"): 1,
        ("client", "false"): 1,
        ("server", "false"): 1,
    }
    assert all(set(a) == _DURATION_KEYS for a, _ in _points(reader, "loom.request.duration"))


# ---------------------------------------------------------------- codes


class _In(BaseModel):
    org: str = "acme"
    namespace: str = "shop"


class _Out(BaseModel):
    ok: bool = True


def _coded(status: int, code: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": "no"})


def _chained(status: int, cause: Exception) -> HTTPException:
    """`raise HTTPException(status, "...") from cause`, as a handler writes it."""
    error = HTTPException(status, "backend down")
    error.__cause__ = cause
    return error


def _mcp_failure(error: Exception, op: Operation) -> str:
    """MCP's answer to a handler that raised `error`, as the code the caller reads."""
    from server.transport import mcp_outcome

    try:
        raise error
    except Exception as e:  # noqa: BLE001 — the handler's failure, as MCP catches it
        answer = mcp_outcome._handler_failed(
            e,
            1,
            "loom_probe",
            op,
            {"org": "acme", "namespace": "shop"},
            _In(),
            None,
            "r",
            "",
            rl_ns="shop",
            elapsed_ms=1,
        )
    if "error" in answer:
        return str(answer["error"]["data"]["code"])
    return str(answer["result"]["structuredContent"]["code"])


def _raised_on_both_transports(monkeypatch: pytest.MonkeyPatch, raise_: Any) -> str:
    """One handler failure answered over HTTP and then over MCP, as the code MCP's caller
    reads. `raise_` builds the handler's exception, a new one for each transport."""
    from server.transport import http, mcp_outcome

    async def _handler(_: _In) -> _Out:
        raise raise_()

    op = Operation(
        name="probe.codes",
        input_model=_In,
        output_model=_Out,
        handler=_handler,
        idempotent=False,
        required_role=Role.VIEWER,
    )
    monkeypatch.setitem(OPERATIONS_BY_NAME, op.name, op)
    monkeypatch.setitem(OP_BUDGETS_P99_MS, op.name, 500)
    monkeypatch.setattr(http.settings, "auth_required", False)
    monkeypatch.setattr(type(http.settings), "auth_actually_required", lambda self: False)
    app = FastAPI()
    app.add_api_route(op.http_path, http._make_endpoint(op), methods=["POST"])
    TestClient(app, raise_server_exceptions=False).post(op.http_path, json={})
    monkeypatch.setattr(mcp_outcome, "_span_identity", lambda *a, **k: {})
    return _mcp_failure(raise_(), op)


_RAISED = [
    (lambda: _coded(403, "AUTH_INSUFFICIENT"), "AUTH_INSUFFICIENT", "client", "HANDLER_HTTP_ERROR"),
    (lambda: _coded(404, "NOT_FOUND"), "NOT_FOUND", "client", "HANDLER_HTTP_ERROR"),
    (lambda: HTTPException(404, "gone"), "RESOURCE_NOT_FOUND", "client", "HANDLER_HTTP_ERROR"),
    (lambda: HTTPException(503, "down"), "INTERNAL_ERROR", "server", "HANDLER_HTTP_ERROR"),
    (lambda: _coded(401, "AUTH_INVALID"), "AUTH_INVALID", "client", "HANDLER_HTTP_ERROR"),
    (lambda: HTTPException(401, "who are you"), "INTERNAL_ERROR", "client", "HANDLER_HTTP_ERROR"),
    (
        lambda: _chained(503, BackendUnavailableError("down")),
        "INTERNAL_ERROR",
        "server",
        "HANDLER_HTTP_ERROR",
    ),
    (lambda: ValidationError("bad sha", code="BAD_SHA"), "BAD_SHA", "client", "VALIDATION_FAILED"),
]


@pytest.mark.parametrize(("raise_", "code", "status_class", "row_code"), _RAISED)
def test_both_transports_record_one_code_for_one_failure(
    reader: Any,
    emitter: _Emitter,
    monkeypatch: pytest.MonkeyPatch,
    raise_: Any,
    code: str,
    status_class: str,
    row_code: str,
) -> None:
    assert _raised_on_both_transports(monkeypatch, raise_) == code
    errors = sorted(
        (a["loom.transport"], a["loom.error_code"], a["loom.status_class"])
        for a, _ in _points(reader, "loom.request.errors")
    )
    assert errors == [("http", code, status_class), ("mcp", code, status_class)]
    # The HTTP row keeps the code it is written with; MCP's row is the wire code.
    assert [(e.transport, e.error_code) for e in emitter.rows] == [
        ("http", row_code),
        ("mcp", code),
    ]
    assert not any("loom.error_code" in a for a, _ in _points(reader, "loom.requests"))
    assert not any("loom.error_code" in a for a, _ in _points(reader, "loom.request.duration"))


_KEY = "payroll-2031"
_NOTED = [
    # A dict's other values can be the caller's, as the key this refusal names is.
    (
        {"code": "BLACKLISTED", "message": "the writer's rule refuses it", "memory_key": _KEY},
        "422: BLACKLISTED",
    ),
    # A dict with no code is the status alone, never the dict as printed.
    ({"message": "it's refused", "memory_key": _KEY}, "422:"),
    # Nor is a list printed: its values can be the caller's too.
    ([{"loc": ["body", _KEY], "input": 12345}], "422:"),
    # A string's quoted spans are replaced before any cut, so a long one leaves none open.
    ("x" * 70 + f" '{_KEY}' is locked", "422: " + "x" * 70 + " '…' is locked"),
    # Its lines are joined: a span on a later line is replaced, and so is one that
    # crosses a line break.
    (f"locked\nby '{_KEY}'", "422: locked by '…'"),
    (f"locked '{_KEY}\nmore' now", "422: locked '…' now"),
    # The text is bounded once: an apostrophe before a span pairs with nothing.
    (f'it\'s "{_KEY}" here', "422: it's '…' here"),
]


@pytest.mark.parametrize(("detail", "error"), _NOTED)
def test_both_transports_record_a_handler_s_refusal_by_the_same_text(
    emitter: _Emitter, monkeypatch: pytest.MonkeyPatch, detail: Any, error: str
) -> None:
    """Fails when the ledger row of a handler's refusal reads differently on the two
    transports, holds a value of a dict or a list detail beside its status and code, or
    keeps the quoted span of one of these string details."""
    _raised_on_both_transports(monkeypatch, lambda: HTTPException(422, detail))
    assert [(e.transport, e.args["error_class"], e.args["error"]) for e in emitter.rows] == [
        ("http", "HTTPException", error),
        ("mcp", "HTTPException", error),
    ]


def test_both_transports_record_a_refusal_no_check_verified_as_the_server_s(
    emitter: _Emitter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when the ledger's note of a handler's refusal loses the cause that marks it
    unverified: the row would then count a failed read against the caller."""

    def _refused() -> HTTPException:
        marked = PermissionError("no grant could be read")
        marked.unverified = True  # type: ignore[attr-defined]
        return _chained(403, marked)

    _raised_on_both_transports(monkeypatch, _refused)
    assert [(e.transport, e.status_class) for e in emitter.rows] == [
        ("http", "server"),
        ("mcp", "server"),
    ]


def test_a_paid_failure_counts_by_op_alone(reader: Any) -> None:
    metrics.record_paid_error("memory.ask")
    assert [a for a, _ in _points(reader, "loom.ops.paid_errors")] == [
        {"loom.operation": "memory.ask"}
    ]


# ---------------------------------------------------------------- token refusals


async def test_an_unloaded_revocation_list_refuses_op_calls_as_server_faults(
    reader: Any, monkeypatch: pytest.MonkeyPatch, emitter: _Emitter
) -> None:
    from starlette.requests import Request

    from server.assistant.app import routes
    from server.auth.bearer import verify_bearer_header
    from server.transport import http, mcp_auth, tenancy_gate

    monkeypatch.setattr(revocation, "_loaded", False)
    token = mint_token("sa:bot", "acme", ["shop"], ["writer"])
    headers = [(b"authorization", f"Bearer {token}".encode())]
    request = Request({"type": "http", "headers": headers})
    for refuse in (http._extract_auth, routes._bearer):
        with pytest.raises(HTTPException) as e:
            await refuse(request)
        assert e.value.status_code == 503

    # In cell mode the tenancy gate refuses the assistant route before it runs, and
    # passes an op call through to `_extract_auth` (above).
    monkeypatch.setattr(tenancy_gate.settings, "cell", "c1")
    sent: list[Any] = []

    async def _send(message: Any) -> None:
        sent.append(message)

    async def _never(*a: Any) -> None:
        raise AssertionError("the route ran")

    gate = tenancy_gate.TenancyMiddleware(_never)
    for path in ("/v1/assistant/chat/completions", "/v1/me/namespaces"):
        scope = {"type": "http", "method": "POST", "path": path, "headers": headers}
        await gate(scope, None, _send)  # type: ignore[arg-type]

    class _Resp:
        status_code = 200
        headers: dict[str, str] = {}

    class _Req:
        headers: dict[str, str] = {}

    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "loom_x"}}
    unavailable = AuthUnavailable("revocation list not loaded")
    mcp_auth._token_refused(_Req(), _Resp(), call, unavailable)
    mcp_auth._token_refused(_Req(), _Resp(), [call, call, call], unavailable)
    for method in ("initialize", "tools/list", "ping", "notifications/initialized"):
        mcp_auth._token_refused(_Req(), _Resp(), {"method": method}, unavailable)
    # A /v1/me/* route and a download are not op calls.
    with pytest.raises(HTTPException):
        await verify_bearer_header(f"Bearer {token}")

    unavailable_op = {"reason": "unavailable", "loom.surface": "op"}
    # The op endpoint, the assistant route and the gate before it; MCP's 1 + 3 tools/call.
    assert _total(reader, "loom.auth.refusals", unavailable_op) == 3 + 4
    # A /v1/me/* route twice (through the gate, then the route), MCP's other methods.
    other = {"reason": "unavailable", "loom.surface": "other"}
    assert _total(reader, "loom.auth.refusals", other) == 2 + 4
    assert _total(reader, "loom.requests") == 0
    assert emitter.rows == []
    assert _fault_ratio(reader) == 1.0

    # A caller's bad token is in neither term.
    monkeypatch.setattr(mcp_auth, "_bearer_challenge", lambda *a, **k: "Bearer")
    mcp_auth._token_refused(_Req(), _Resp(), call, TokenError("expired", reason="expired"))
    assert _total(reader, "loom.auth.refusals", {"reason": "expired", "loom.surface": "op"}) == 1
    assert _fault_ratio(reader) == 1.0


async def test_a_bots_flag_refusals_count_under_their_own_reasons(
    reader: Any, monkeypatch: pytest.MonkeyPatch, emitter: _Emitter
) -> None:
    """Fails when a bot refused for its flags is counted as a bad or an unchecked token, the
    latter a server fault: a flag this server does not enforce, a grants-only bot's call
    (the person erasure's included) and its content read each have their own reason."""
    from starlette.requests import Request

    from server.auth.bearer import verify_bearer_header
    from server.auth.bot_flags import BotFlagRefusal
    from server.auth.jwt import verify_token
    from server.transport import gates, http

    monkeypatch.setattr(revocation, "_loaded", True)
    pending = mint_token("sa:bot", "acme", ["shop"], ["viewer"], bot_flags={"later": True})
    headers = [(b"authorization", f"Bearer {pending}".encode())]
    with pytest.raises(HTTPException) as e:
        await http._extract_auth(Request({"type": "http", "headers": headers}))
    assert (e.value.status_code, e.value.detail["reason"]) == (503, "bot_flags_pending")
    granter = mint_token("sa:granter", "acme", ["shop"], ["admin"], bot_flags={"grants_only": True})
    with pytest.raises(HTTPException) as e:  # a route outside the op endpoint
        await verify_bearer_header(f"Bearer {granter}")
    assert (e.value.status_code, e.value.detail["reason"]) == (403, "grants_only")
    auth = verify_token(granter)
    target = gates.Target("acme", "shop", "shop", "shop")
    for name in ("memory.search", "ops.capabilities", "erasure.speaker_preview"):
        with pytest.raises(BotFlagRefusal):
            gates.bot_flags_gate(OPERATIONS_BY_NAME[name], auth, target, transport="mcp")
    for reason, surface, n in (
        ("bot_flags_pending", "op", 1),
        ("grants_only", "other", 1),
        ("grants_only", "op", 2),
        ("grants_only_read", "op", 1),
        ("unavailable", "op", 0),
        ("invalid", "op", 0),
    ):
        where = {"reason": reason, "loom.surface": surface}
        assert _total(reader, "loom.auth.refusals", where) == n, where
    assert emitter.rows == []


async def test_a_delegation_token_that_no_longer_holds_is_the_callers_refusal(
    reader: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a delegation token whose bot, person or setting ended is counted as a
    bad token or as the server's fault: it has its own reason, out of both terms."""
    from starlette.requests import Request

    from server.settings import settings
    from server.transport import http

    monkeypatch.setattr(revocation, "_loaded", True)
    monkeypatch.setattr(settings, "auth_delegation_enabled", False)
    token = delegation_token(ns_roles={"shop": "viewer"})
    headers = [(b"authorization", f"Bearer {token}".encode())]
    with pytest.raises(HTTPException) as e:
        await http._extract_auth(Request({"type": "http", "headers": headers}))
    assert (e.value.status_code, e.value.detail["reason"]) == (401, "delegation_inactive")
    where = {"reason": "delegation_inactive", "loom.surface": "op"}
    assert _total(reader, "loom.auth.refusals", where) == 1
    assert _total(reader, "loom.auth.refusals", {"reason": "invalid"}) == 0
    assert _total(reader, "loom.auth.refusals", {"reason": "unavailable"}) == 0


def test_a_refused_post_counts_as_op_refusals_only_its_calls_that_carry_an_id(
    reader: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `tools/call` with no `id` runs nothing and files no row, so a refused POST that
    holds no other call is one `other` refusal; with ids, each call is one `op` refusal."""
    from types import SimpleNamespace

    from server.transport import mcp_auth

    monkeypatch.setattr(mcp_auth, "_bearer_challenge", lambda *a, **k: "Bearer")
    call = {"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "loom_x"}}
    expired = {"reason": "expired", "loom.transport": "mcp"}

    def _refused(batch: list[dict[str, Any]]) -> list[float]:
        """The `op` and `other` refusals counted so far, once `batch` was refused."""
        request, response = SimpleNamespace(headers={}), SimpleNamespace(headers={})
        mcp_auth._token_refused(request, response, batch, TokenError("expired", reason="expired"))
        return [
            _total(reader, "loom.auth.refusals", {**expired, "loom.surface": surface})
            for surface in ("op", "other")
        ]

    assert _refused([call, call, call]) == [0, 1]
    assert _refused([{**call, "id": i} for i in range(3)]) == [3, 1]


def _series(memory: Any, name: str) -> list[dict[str, Any]]:
    """The attributes of every point of `name`, zeros included."""
    data = memory.get_metrics_data()
    return [
        dict(p.attributes)
        for rm in data.resource_metrics
        for sm in rm.scope_metrics
        for m in sm.metrics
        if m.name == name
        for p in m.data.data_points
    ]


def test_refusal_counters_hold_a_zero_for_every_attribute_set(reader: Any) -> None:
    auth = _series(reader, "loom.auth.refusals")
    assert len(auth) == len(metrics.AUTH_REFUSAL_REASONS) * 3 * 2
    process = _series(reader, "loom.process.refusals")
    assert len(process) == len(metrics.PROCESS_REFUSAL_CODES) * 3 * 2
    assert {a["loom.error_code"] for a in process} == set(metrics.PROCESS_REFUSAL_CODES)


def test_the_audience_counter_holds_a_zero_for_every_outcome(reader: Any) -> None:
    """An alert on an outcome no read has ticked yet (`unreadable`, `groups_capped`)
    still has its series."""
    audience = _series(reader, "loom.read.audience")
    assert sorted(a["outcome"] for a in audience) == sorted(metrics.READ_AUDIENCE_OUTCOMES)


# ---------------------------------------------------------------- process refusals


def _stack(inner: Any) -> TestClient:
    from server.core.model_work_gate import ModelWorkGate
    from server.transport.model_maintenance import ModelMaintenanceMiddleware
    from server.transport.retirement import RetirementMiddleware

    gate = ModelWorkGate()
    app = RetirementMiddleware(ModelMaintenanceMiddleware(inner, gate=gate))
    client = TestClient(app, raise_server_exceptions=False)
    client.gate = gate  # type: ignore[attr-defined]
    return client


async def _ok(scope: Any, receive: Any, send: Any) -> None:
    if scope["type"] == "websocket":
        await send({"type": "websocket.accept"})
        await send({"type": "websocket.close", "code": 1000})
        return
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"{}"})


def _drive(client: TestClient) -> None:
    for path in ("/v1/memory.set", "/v1/assistant/chat/completions", "/mcp", "/v1/auth/login"):
        client.post(path, json={})
    client.post("/v1/no.such_op", json={})
    client.get("/")
    client.get("/v1/health")
    try:
        with client.websocket_connect("/v1/watch"):
            pass
    except Exception:  # noqa: BLE001 — a refused websocket closes before accept
        pass


@pytest.mark.parametrize(
    "code", ["AUTH_UNAVAILABLE", "CONFIG_DRIFT", "MODEL_CHANGE_IN_PROGRESS", "GATEWAY_REQUIRED"]
)
def test_a_process_that_refuses_its_traffic_counts_each_refusal(
    reader: Any, emitter: _Emitter, monkeypatch: pytest.MonkeyPatch, code: str
) -> None:
    from server.core import cell, deployment_config

    client = _stack(_ok)
    if code == "AUTH_UNAVAILABLE":
        monkeypatch.setattr(cell, "gate_reason", lambda: "the cell's rows are unread")
    elif code == "CONFIG_DRIFT":
        monkeypatch.setattr(deployment_config, "drifted", lambda: True)
    else:
        refusal = "off the gateway" if code == "GATEWAY_REQUIRED" else ""
        client.gate.close("t", refusal=refusal)  # type: ignore[attr-defined]
    _drive(client)
    got = {
        (a["loom.transport"], a["loom.surface"]): v
        for a, v in _points(reader, "loom.process.refusals")
        if a["loom.error_code"] == code
    }
    # The unknown op path and the websocket everywhere; sign-in only where the gate
    # refuses control requests too, and a page only on a gated cell.
    expected = {("http", "op"): 2, ("mcp", "op"): 1, ("http", "other"): 1, ("other", "other"): 1}
    if code in ("AUTH_UNAVAILABLE", "CONFIG_DRIFT"):
        expected[("http", "other")] += 1
    if code == "AUTH_UNAVAILABLE":
        expected[("other", "other")] += 1
    assert got == expected
    assert _total(reader, "loom.requests") == 0
    assert _total(reader, "loom.auth.refusals") == 0
    assert emitter.rows == []
    assert _fault_ratio(reader) == 1.0


@pytest.mark.parametrize("outer", [False, True])
def test_a_stopping_process_counts_its_refusals_and_spends_no_budget(
    reader: Any, monkeypatch: pytest.MonkeyPatch, outer: bool
) -> None:
    from server.core import retirement
    from server.transport.model_maintenance import ModelMaintenanceMiddleware
    from server.transport.retirement import RetirementMiddleware

    stopping = retirement.RetirementGate()
    stopping.close()
    monkeypatch.setattr(retirement, "get_gate", lambda: stopping)
    app = RetirementMiddleware(_ok) if outer else ModelMaintenanceMiddleware(_ok)
    client = TestClient(app, raise_server_exceptions=False)
    client.post("/v1/memory.set", json={})
    client.post("/mcp", json={})
    stopping_code = {"loom.error_code": "PROCESS_STOPPING", "loom.surface": "op"}
    assert _total(reader, "loom.process.refusals", stopping_code) == 2
    # Healthy traffic beside it: the drain is not a fault.
    otel.record_op(
        "memory.set",
        transport="http",
        slo_class="write",
        status_class="ok",
        duration_ms=1,
        budget_ms=250,
    )
    assert _fault_ratio(reader) == 0.0


def test_the_ratio_reads_only_the_series_build_n_exports(reader: Any) -> None:
    """N-1 exports success and loom.namespace on loom.requests and no status class, and
    refusals without loom.surface; the ratio reads N's points alone."""
    for status in ("ok", "ok", "ok", "server"):
        otel.record_op(
            "memory.set",
            transport="http",
            slo_class="write",
            status_class=status,
            duration_ms=1,
            budget_ms=250,
        )
    otel._request_counter.add(
        50,
        attributes={
            "loom.operation": "memory.set",
            "loom.namespace": "shop",
            "loom.transport": "http",
            "success": "false",
            "loom.error_code": "INTERNAL_ERROR",
        },
    )
    metrics._auth_refusals.add(9, attributes={"reason": "unavailable", "loom.transport": "http"})
    assert _fault_ratio(reader) == 0.25


# ---------------------------------------------------------------- bounds


@functools.cache
def _server_sources() -> dict[str, str]:
    return {
        str(p.relative_to(ROOT)): p.read_text(encoding="utf-8")
        for p in (ROOT / "server").rglob("*.py")
    }


def _code_literals() -> set[str]:
    """Distinct error-code literals under server/: a sizing count, not a rule."""
    forms = re.compile(r"""(?:"code":\s*"|code\s*=\s*")([A-Z][A-Z0-9_]+)\"""")
    return {code for text in _server_sources().values() for code in forms.findall(text)}


def test_the_request_series_stay_under_the_per_instrument_cap() -> None:
    from server.settings import Settings

    cap = Settings.model_fields["otel_metrics_cardinality_limit"].default
    # loom.requests: ok within its budget, ok over it, client and server.
    assert len(OPERATIONS_BY_NAME) * 3 * 4 <= cap
    statuses = {400, 401, 402, 403, 404, 405, 408, 409, 410, 411, 412, 413, 415, 422, 423, 428, 429}
    codes = _code_literals() | {f"HTTP_{s}" for s in statuses} | {""}
    assert len(codes) * 3 * 2 <= cap
    assert len(OPERATIONS_BY_NAME) <= cap  # loom.ops.paid_errors


def test_every_op_on_both_transports_stays_in_its_bound(reader: Any, emitter: _Emitter) -> None:
    fed = {"acme", "shop", "-", "the message the caller sent"}
    for name in OPERATIONS_BY_NAME:
        for transport in ("http", "mcp"):
            _emit(name, transport)
            _emit(name, transport, success=False, error_code="VALIDATION_FAILED")
            _emit(
                name, transport, success=False, error_code="INTERNAL_ERROR", error=RuntimeError("x")
            )
    for i in range(1000):
        _emit(f"loom_tool_{i}", "mcp")
        _emit(f"no.such_op_{i}", "http")
    requests = _points(reader, "loom.requests")
    assert len(requests) == len(OPERATIONS_BY_NAME) * 2 * 3
    assert len(_points(reader, "loom.request.duration")) == len(requests)
    assert {a["loom.operation"] for a, _ in requests} == set(OPERATIONS_BY_NAME)
    errors = _points(reader, "loom.request.errors")
    assert all(set(a) == _ERROR_KEYS for a, _ in errors)
    for attrs, _ in requests + errors:
        assert not set(attrs.values()) & fed
    for attrs, _ in errors:
        assert re.fullmatch(r"(|[A-Z][A-Z0-9_]*)", attrs["loom.error_code"])


def test_no_transport_ticks_the_request_metrics() -> None:
    ticking = {"server/observability/otel.py", "server/observability/ledger.py"}
    callers = [path for path, text in _server_sources().items() if "record_op(" in text]
    assert sorted(callers) == sorted(ticking)
