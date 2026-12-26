"""Each Loom call gets one root span with caller metadata and an outcome, never changing identity."""

from __future__ import annotations

import asyncio
import dataclasses
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from server.core import naming
from server.observability import genai, invocation
from server.operations.registry import OPERATIONS_BY_NAME
from server.transport.mcp import _call_outcome
from tests.unit._mcp_request import handle_request
from tests.unit.test_http_idempotency_after_auth import BODY
from tests.unit.test_http_idempotency_after_auth import client as client
from tests.unit.test_mcp_idempotency_replay_conflict import gated as gated
from tests.unit.test_mcp_idempotency_replay_conflict import probe as probe


@pytest.fixture
def spans(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    yield exporter
    provider.shutdown()


@pytest.fixture
def mcp_client(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from server.settings import settings
    from server.transport import mcp

    monkeypatch.setattr(settings, "identity_provider", "single-user")
    app = FastAPI()
    mcp.attach(app)
    with TestClient(app) as client:
        yield client


@contextmanager
def instrumented(monkeypatch, app, **options):
    """Serve `app` with FastAPI instrumentation on a fresh provider; yields its exporter."""
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    FastAPIInstrumentor.instrument_app(app, tracer_provider=provider, **options)
    try:
        yield exporter
    finally:
        FastAPIInstrumentor.uninstrument_app(app)
        provider.shutdown()


def call_roots(exporter):
    return [s for s in exporter.get_finished_spans() if s.attributes.get("loom.call.root")]


def tool_call(params):
    return invocation.mcp_call(params, {}, "tools/call", toolset="core")


def metadata(prompt="prompt-a"):
    return {
        "conversation_id": "conversation",
        "prompt_id": prompt,
        "origin": "tool",
        "tool_call_id": "call-a",
    }


def test_mcp_links_supplied_context_and_stamps_provider_children(spans):
    meta = {
        "traceparent": "00-11111111111111111111111111111111-2222222222222222-01",
        "loom": metadata(),
    }
    with tool_call({"_meta": meta}) as call:
        genai.set_identity(
            org="org", namespace="ns", operation="memory.get", session_id="stored-session"
        )
        genai.stamp_identity(call)
        with trace.get_tracer("test").start_as_current_span("embed.provider") as child:
            genai.stamp_identity(child)
        invocation.record_outcome(call, _call_outcome({"result": {"isError": False}}))
    child, root = spans.get_finished_spans()
    assert root.parent is None
    assert root.context.trace_id != int("1" * 32, 16)
    assert len(root.links) == 1
    assert root.links[0].context.trace_id == int("1" * 32, 16)
    assert root.links[0].context.span_id == int("2" * 16, 16)
    assert root.attributes["langfuse.trace.metadata.loom_parent_trace_id"] == "1" * 32
    assert child.parent.span_id == root.context.span_id
    assert child.context.trace_id == root.context.trace_id
    assert child.attributes["loom.prompt.prompt_id"] == "prompt-a"
    assert child.attributes["loom.prompt.conversation_id"] == "conversation"
    assert child.attributes["langfuse.session.id"] == "stored-session"
    assert child.attributes["loom.org"] == "org"
    assert root.attributes["langfuse.session.id"] == "stored-session"
    assert root.attributes["loom.call.root"] is True
    assert root.attributes["loom.call.outcome"] == "success"
    assert not any(key.startswith("gen_ai.usage") for key in root.attributes)


@pytest.mark.parametrize("transport", ["http", "mcp"])
def test_call_traces_do_not_share_the_transport_trace(spans, transport):
    with trace.get_tracer("test").start_as_current_span("request-envelope") as envelope:
        envelope_context = envelope.get_span_context()
        for namespace in ("first", "second"):
            opened = (
                invocation.http_call({}, "memory.get") if transport == "http" else tool_call({})
            )
            with opened as call:
                genai.set_identity(org="org", namespace=namespace, operation="memory.get")
                genai.stamp_identity(call)

    first, second, envelope_span = spans.get_finished_spans()
    assert first.context.trace_id != second.context.trace_id
    for call, namespace in ((first, "first"), (second, "second")):
        assert call.parent is None
        assert call.context.trace_id != envelope_span.context.trace_id
        assert [link.context for link in call.links] == [envelope_context]
        assert "langfuse.trace.metadata.loom_parent_trace_id" not in call.attributes
        assert call.attributes["loom.namespace"] == namespace


def test_errors_and_retries_have_one_span_per_attempt(spans):
    for failed in (True, False):
        with tool_call({"_meta": {"loom": metadata()}}) as span:
            genai.set_identity(org="org", namespace="ns")
            genai.stamp_identity(span)
            invocation.record_outcome(span, _call_outcome({"result": {"isError": failed}}))
    first, second = spans.get_finished_spans()
    assert first.context.span_id != second.context.span_id
    assert first.attributes["loom.call.outcome"] == "error"
    assert first.status.status_code is trace.StatusCode.ERROR
    assert second.attributes["loom.call.outcome"] == "success"
    assert (
        first.attributes["loom.prompt.tool_call_id"]
        == second.attributes["loom.prompt.tool_call_id"]
    )


@pytest.mark.asyncio
async def test_concurrent_turns_and_unattributed_call_do_not_share_context(spans):
    entered = asyncio.Event()
    release = asyncio.Event()

    async def first():
        with invocation.bind(invocation.parse(metadata("a"))):
            entered.set()
            await release.wait()
            with trace.get_tracer("test").start_as_current_span("a") as span:
                invocation.stamp(span)

    async def second():
        await entered.wait()
        with invocation.bind(invocation.parse(metadata("b"))):
            with trace.get_tracer("test").start_as_current_span("b") as span:
                invocation.stamp(span)
        release.set()

    await asyncio.gather(first(), second())
    with tool_call({"_meta": {"traceparent": "malformed"}}):
        pass
    by_name = {span.name: span for span in spans.get_finished_spans()}
    assert by_name["a"].attributes["loom.prompt.prompt_id"] == "a"
    assert by_name["b"].attributes["loom.prompt.prompt_id"] == "b"
    assert "loom.prompt.prompt_id" not in by_name["mcp.tool"].attributes
    assert "langfuse.trace.metadata.loom_parent_trace_id" not in by_name["mcp.tool"].attributes


def test_optional_ids_are_independent_and_reject_content():
    assert invocation.from_headers({"x-loom-prompt-id": "p"}) == {
        "origin": "unknown",
        "prompt_id": "p",
    }
    assert invocation.parse({"conversation_id": "s", "prompt_id": "line\nbreak"}) == {
        "conversation_id": "s",
        "origin": "unknown",
    }
    assert invocation.parse({"conversation_id": "s", "prompt_id": "x" * 129}) == {
        "conversation_id": "s",
        "origin": "unknown",
    }
    parsed = invocation.from_headers(
        {"x-loom-conversation-id": "s", "x-loom-prompt-id": "p", "x-loom-call-origin": "hook"}
    )
    assert parsed == {"conversation_id": "s", "prompt_id": "p", "origin": "hook"}


@pytest.mark.parametrize(
    ("value", "kept"),
    [
        ("toolu_01:Ab.c-9", True),
        ("x" * 128, True),
        ("x" * 129, False),
        ("has space", False),
        ("a/b", False),
        ("naïve", False),
        ("", False),
        (12, False),
        (None, False),
    ],
)
def test_the_span_and_the_ledger_keep_the_same_declared_ids(value, kept):
    # The span attributes and the ledger's turn columns read one rule.
    assert naming.declared_id(value) == (value if kept else "")
    assert invocation.parse({"prompt_id": value}).get("prompt_id", "") == (value if kept else "")


def test_broken_optional_tracer_does_not_prevent_the_call(monkeypatch):
    class BrokenTracer:
        def start_span(self, *args, **kwargs):
            raise RuntimeError("tracing unavailable")

    monkeypatch.setattr(trace, "get_tracer", lambda *args: BrokenTracer())
    reached = []
    with tool_call({"_meta": {"loom": metadata()}}) as span:
        reached.append("handler")
        assert span is None
    assert reached == ["handler"]


@pytest.mark.parametrize("handler_fails", [False, True])
def test_broken_tracer_exit_preserves_the_handler_outcome(monkeypatch, handler_fails):
    class BrokenSpan:
        def is_recording(self):
            return True

        def get_span_context(self):
            return trace.INVALID_SPAN_CONTEXT

        def set_attribute(self, *args):
            pass

        def set_status(self, *args):
            pass

        def end(self):
            raise RuntimeError("tracing unavailable")

    class BrokenTracer:
        def start_span(self, *args, **kwargs):
            return BrokenSpan()

    monkeypatch.setattr(trace, "get_tracer", lambda *args: BrokenTracer())
    error = ValueError("handler failed")

    def call():
        with tool_call({}):
            if handler_fails:
                raise error
            return "result"

    if handler_fails:
        with pytest.raises(ValueError) as raised:
            call()
        assert raised.value is error
    else:
        assert call() == "result"


@pytest.mark.asyncio
async def test_dispatch_error_has_prompt_context_and_does_not_leak_to_the_next_call(
    monkeypatch, spans
):
    from server.transport import mcp

    async def refuse(*args, **kwargs):
        genai.set_identity(org="org", namespace="ns", operation="memory.get")
        genai.stamp_identity(trace.get_current_span())
        return {"jsonrpc": "2.0", "id": 1, "error": {"code": -32602, "message": "invalid"}}

    monkeypatch.setattr(mcp, "_call_tool", refuse)
    result = await handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "loom_memory_get", "_meta": {"loom": metadata()}},
        }
    )
    assert "error" in result
    root = spans.get_finished_spans()[0]
    assert root.attributes["loom.prompt.prompt_id"] == "prompt-a"
    assert root.attributes["loom.call.outcome"] == "refusal"
    with trace.get_tracer("test").start_as_current_span("after") as after:
        genai.stamp_identity(after)
    assert "loom.prompt.prompt_id" not in spans.get_finished_spans()[-1].attributes


@pytest.mark.asyncio
async def test_http_prompt_binding_resets_after_a_refusal(monkeypatch, spans):
    from fastapi import HTTPException, Request, Response

    from server.transport import http

    monkeypatch.setattr(http, "_begin_request", lambda *args: "request")

    def refuse(request):
        with trace.get_tracer("test").start_as_current_span("http-refusal") as span:
            invocation.stamp(span)
        raise HTTPException(status_code=401, detail="missing token")

    monkeypatch.setattr(http, "_extract_auth", refuse)
    endpoint = http._make_endpoint(OPERATIONS_BY_NAME["memory.get"])
    request = Request(
        {
            "type": "http",
            "headers": [
                (b"x-loom-conversation-id", b"conversation"),
                (b"x-loom-prompt-id", b"prompt-a"),
            ],
        }
    )
    with pytest.raises(HTTPException) as raised:
        await endpoint(request, Response())
    assert raised.value.status_code == 401
    assert spans.get_finished_spans()[0].attributes["loom.prompt.prompt_id"] == "prompt-a"
    with trace.get_tracer("test").start_as_current_span("after-http") as span:
        invocation.stamp(span)
    assert "loom.prompt.prompt_id" not in spans.get_finished_spans()[-1].attributes


def test_origin_and_benchmark_ids_do_not_require_prompt_ids():
    parsed = invocation.from_headers(
        {
            "x-loom-call-origin": "hook",
            "x-loom-hook-event": "SessionStart",
            "x-loom-benchmark-run-id": "run-7",
            "x-loom-benchmark-case-id": "case-2",
            "x-loom-benchmark-variant": "with-memory",
            "x-loom-caller-type": "plugin",
        }
    )
    assert parsed == {
        "origin": "hook",
        "hook_event": "SessionStart",
        "caller_type": "plugin",
        "benchmark_run_id": "run-7",
        "benchmark_case_id": "case-2",
        "benchmark_variant": "with-memory",
    }
    assert invocation.parse({"origin": "guess", "prompt_id": "p"}) == {
        "origin": "unknown",
        "prompt_id": "p",
    }
    assert invocation.parse({"origin": "tool", "benchmark_case_id": "private\ntext"}) == {
        "origin": "tool"
    }


def test_metadata_is_structured_and_does_not_copy_usage(spans):
    with tool_call(
        {
            "_meta": {
                "loom": {
                    "origin": "tool",
                    "tool_call_id": "stable-1",
                    "benchmark_run_id": "bench-1",
                }
            }
        }
    ) as span:
        genai.set_identity(org="org", namespace="ns", operation="memory.get")
        genai.stamp_identity(span)
        invocation.record_outcome(span, _call_outcome({"result": {"isError": False}}))
    root = spans.get_finished_spans()[0]
    assert root.attributes["loom.call.origin"] == "tool"
    assert root.attributes["langfuse.trace.metadata.loom_benchmark_run_id"] == "bench-1"
    assert root.attributes["loom.call.transport"] == "mcp"
    assert root.attributes["loom.call.outcome"] == "success"
    assert not any(k.startswith("gen_ai.usage") for k in root.attributes)
    assert not any("bench-1" in t for t in root.attributes["langfuse.trace.tags"])


@pytest.mark.asyncio
async def test_mcp_protocol_refusal_has_one_attempt_span(spans):
    result = await handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": []})
    assert "error" in result
    roots = call_roots(spans)
    assert len(roots) == 1
    assert roots[0].attributes["loom.call.outcome"] == "refusal"
    assert roots[0].attributes["loom.call.origin"] == "unknown"


@pytest.mark.asyncio
async def test_http_early_refusal_has_operation_and_outcome(monkeypatch, spans):
    from fastapi import HTTPException, Request, Response

    from server.transport import http

    monkeypatch.setattr(http, "_begin_request", lambda *args: "request-safe")

    def refuse(request):
        raise HTTPException(status_code=401, detail="must-not-export-this-secret")

    monkeypatch.setattr(http, "_extract_auth", refuse)
    endpoint = http._make_endpoint(OPERATIONS_BY_NAME["memory.get"])
    request = Request(
        {
            "type": "http",
            "headers": [(b"x-loom-call-origin", b"hook"), (b"x-loom-hook-event", b"SessionStart")],
        }
    )
    with pytest.raises(HTTPException):
        await endpoint(request, Response())
    roots = call_roots(spans)
    assert len(roots) == 1
    attrs = roots[0].attributes
    assert attrs["loom.operation"] == "memory.get"
    assert attrs["loom.call.outcome"] == "refusal"
    assert attrs["loom.call.origin"] == "hook"
    assert "must-not-export-this-secret" not in str(attrs)


@pytest.mark.parametrize("origin", [None, [], {}, 3, "automatic-guess"])
def test_invalid_origin_remains_unknown(origin):
    assert invocation.parse({"origin": origin}) == {"origin": "unknown"}


@pytest.mark.parametrize(
    "response, expected",
    [
        (
            {
                "result": {
                    "isError": True,
                    "structuredContent": {"category": "auth", "code": "AUTH_INSUFFICIENT"},
                }
            },
            "refusal",
        ),
        (
            {"error": {"code": -32603, "data": {"code": "BACKEND_TIMEOUT", "status": 504}}},
            "timeout",
        ),
        ({"error": {"code": -32603, "message": "private failure"}}, "error"),
    ],
)
def test_outcomes_export_no_error_text(spans, response, expected):
    with tool_call({}) as span:
        invocation.record_outcome(span, _call_outcome(response))
    root = spans.get_finished_spans()[0]
    assert root.attributes["loom.call.outcome"] == expected
    assert "private failure" not in str(root.attributes)
    assert not root.events


def test_retry_identity_is_distinct_from_received_attempts(spans):
    for _ in range(2):
        with tool_call({"_meta": {"loom": {"origin": "tool", "tool_call_id": "stable"}}}) as span:
            invocation.record_outcome(span, _call_outcome({"result": {}}))
    first, second = spans.get_finished_spans()
    assert first.context.span_id != second.context.span_id
    assert (
        first.attributes["loom.prompt.tool_call_id"]
        == second.attributes["loom.prompt.tool_call_id"]
        == "stable"
    )


def test_exception_is_safe_and_identity_restores(spans):
    genai.set_identity(org="outer", namespace="outside", operation="outer.op")
    with pytest.raises(TimeoutError):
        with tool_call({}):
            assert genai.current_operation() == ""
            raise TimeoutError("private SQL or credential")
    root = spans.get_finished_spans()[0]
    assert root.attributes["loom.call.outcome"] == "timeout"
    assert root.attributes["loom.call.origin"] == "unknown"
    assert "loom.org" not in root.attributes
    assert not root.events
    assert genai.current_operation() == "outer.op"


def test_private_work_inside_a_call_drops_only_the_private_spans(monkeypatch):
    from server.core.diagnostics import private_work
    from server.observability import otel_langfuse

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    monkeypatch.setattr(otel_langfuse.settings, "langfuse_sample_rate", 1.0)
    provider.add_span_processor(
        otel_langfuse._LangfuseSpanProcessor(
            SimpleSpanProcessor(exporter), otel_langfuse._LangfuseSpanFilter()
        )
    )
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    with tool_call({"_meta": {"loom": {"origin": "tool"}}}):
        with private_work():
            with trace.get_tracer("test").start_as_current_span("private.child"):
                pass
    exported = exporter.get_finished_spans()
    assert [s.name for s in exported] == ["mcp.tool"]
    assert exported[0].attributes["loom.call.origin"] == "tool"
    provider.shutdown()


def test_catalog_and_unknown_tool_each_have_one_received_attempt(spans, mcp_client):
    catalog = mcp_client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "loom_op",
                "arguments": {"op": "help"},
                "_meta": {"loom": {"origin": "tool", "benchmark_case_id": "catalog"}},
            },
        },
    )
    unknown = mcp_client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "not-a-real-tool", "arguments": {}},
        },
    )
    assert catalog.status_code == unknown.status_code == 200
    assert not catalog.json()["result"]["isError"]
    assert unknown.json()["result"]["isError"]
    roots = call_roots(spans)
    assert len(roots) == 2
    assert roots[0].attributes["loom.operation"] == "loom_op.help"
    assert roots[0].attributes["loom.benchmark.case_id"] == "catalog"
    assert roots[0].attributes["loom.call.outcome"] == "success"
    assert roots[1].attributes["loom.call.outcome"] == "refusal"


def test_public_mcp_refuses_unsupported_protocol_before_routing_catalog(spans, mcp_client):
    from server.transport.mcp_config import META_PROTOCOL_VERSION, UNSUPPORTED_PROTOCOL_VERSION

    response = mcp_client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "loom_op",
                "arguments": {"op": "help"},
                "_meta": {META_PROTOCOL_VERSION: "9999-01-01"},
            },
        },
    )
    assert response.status_code == 200
    assert response.json()["error"]["code"] == UNSUPPORTED_PROTOCOL_VERSION
    roots = call_roots(spans)
    assert len(roots) == 1
    assert roots[0].attributes["loom.operation"] == "loom_op"
    assert roots[0].attributes["loom.call.outcome"] == "refusal"


def test_mcp_http_batch_counts_only_calls_and_keeps_their_context_separate(spans, mcp_client):
    from server.transport.mcp_config import META_PROTOCOL_VERSION, UNSUPPORTED_PROTOCOL_VERSION

    response = mcp_client.post(
        "/mcp",
        json=[
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "loom_op",
                    "arguments": {"op": "help"},
                    "_meta": {"loom": {"origin": "tool", "prompt_id": "first-prompt"}},
                },
            },
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "loom_op",
                    "arguments": {"op": "help"},
                    "_meta": {META_PROTOCOL_VERSION: "9999-01-01"},
                },
            },
        ],
    )
    assert response.status_code == 200
    results = {item["id"]: item for item in response.json()}
    assert set(results) == {1, 2, 3}
    assert not results[1]["result"]["isError"]
    assert "result" in results[2]
    assert results[3]["error"]["code"] == UNSUPPORTED_PROTOCOL_VERSION

    finished = spans.get_finished_spans()
    wrappers = [span for span in finished if span.name == "mcp.batch.entry"]
    assert len(wrappers) == 3
    assert all(not span.attributes.get("loom.call.root") for span in wrappers)
    # Each call runs under its own entry span; the ping entry holds no call.
    enclosing = [span.attributes.get("loom.call.enclosing") for span in wrappers]
    methods = [span.attributes["rpc_method"] for span in wrappers]
    assert enclosing == [True if m == "tools/call" else None for m in methods]
    roots = call_roots(spans)
    assert len(roots) == 2
    assert len({span.context.trace_id for span in roots}) == 2
    assert len({span.context.span_id for span in roots}) == 2
    assert all(span.parent is None for span in roots)
    by_outcome = {span.attributes["loom.call.outcome"]: span.attributes for span in roots}
    assert by_outcome["success"]["loom.call.origin"] == "tool"
    assert by_outcome["success"]["loom.prompt.prompt_id"] == "first-prompt"
    assert by_outcome["refusal"]["loom.call.origin"] == "unknown"
    assert "loom.prompt.prompt_id" not in by_outcome["refusal"]


def test_worker_origin_is_scoped_without_counting_a_received_call(spans):
    from server.observability import otel

    with otel.worker_pass_span("example") as root:
        with trace.get_tracer("test").start_as_current_span("worker.child") as child:
            genai.stamp_identity(child)
    child, root = spans.get_finished_spans()
    assert child.attributes["loom.call.origin"] == "worker"
    assert child.attributes["loom.call.caller_type"] == "worker"
    assert not root.attributes.get("loom.call.root")
    with trace.get_tracer("test").start_as_current_span("outside") as span:
        invocation.stamp(span)
    assert "loom.call.origin" not in spans.get_finished_spans()[-1].attributes


@pytest.mark.parametrize("target", ["memory.set", "memory_set", " memory.set "])
def test_loom_op_refusal_names_the_normalized_target(spans, target, mcp_client):
    response = mcp_client.post(
        "/mcp?toolset=readonly",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "loom_op", "arguments": {"op": target}},
        },
    )
    assert response.json()["result"]["isError"] is True
    roots = call_roots(spans)
    assert len(roots) == 1
    assert roots[0].attributes["loom.operation"] == "memory.set"
    assert roots[0].attributes["loom.call.outcome"] == "refusal"


@pytest.mark.asyncio
async def test_activation_names_its_operation(monkeypatch, spans):
    from server.transport import mcp_call

    async def primer(*args):
        return "primer"

    monkeypatch.setattr(mcp_call, "_render_primer_and_emit", primer)
    response = await handle_request(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "loom_activate"}}
    )
    assert response["result"]["isError"] is False
    roots = call_roots(spans)
    assert len(roots) == 1
    assert roots[0].attributes["loom.operation"] == "loom_activate"
    assert roots[0].attributes["loom.call.outcome"] == "success"


async def _unknown_tool_at(version):
    from server.transport.mcp_config import META_PROTOCOL_VERSION

    params = {"name": "not-a-real-tool", "_meta": {META_PROTOCOL_VERSION: version}}
    return await handle_request(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}
    )


def _one_refusal(spans):
    roots = call_roots(spans)
    assert len(roots) == 1
    assert roots[0].attributes["loom.call.outcome"] == "refusal"


@pytest.mark.asyncio
async def test_unsupported_protocol_version_is_a_refusal(spans):
    from server.transport.mcp_config import UNSUPPORTED_PROTOCOL_VERSION

    response = await _unknown_tool_at("2026-07-28")
    assert response["error"]["code"] == UNSUPPORTED_PROTOCOL_VERSION
    _one_refusal(spans)


@pytest.mark.asyncio
async def test_unknown_tool_at_a_supported_version_is_a_refusal(spans):
    response = await _unknown_tool_at("2025-11-25")
    assert response["result"]["isError"] is True
    _one_refusal(spans)


@pytest.mark.parametrize(
    "arguments, operation, failed",
    [
        ({"op": "help"}, "loom_op.help", False),
        ({"op": " Catalog "}, "loom_op.help", False),
        (None, "loom_op.help", False),
        ({"op": "definitely_missing"}, "loom_op", True),
        ({"op": 23}, "loom_op", True),
        ("invalid", "loom_op", True),
    ],
)
def test_loom_op_label_tells_help_from_invalid_targets(
    spans, arguments, operation, failed, mcp_client
):
    response = mcp_client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "loom_op", "arguments": arguments},
        },
    )
    body = response.json()
    assert bool(body.get("error") or body.get("result", {}).get("isError")) is failed
    roots = call_roots(spans)
    assert len(roots) == 1
    assert roots[0].attributes["loom.operation"] == operation
    assert roots[0].attributes["loom.call.outcome"] == ("refusal" if failed else "success")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind, expected", [("embed", "timeout"), ("http", "timeout"), ("upstream", "error")]
)
async def test_http_timeouts_and_failures_keep_their_outcome(monkeypatch, spans, kind, expected):
    from contextlib import nullcontext

    from fastapi import HTTPException

    from server.core.errors import EmbedTimeoutError
    from server.transport import http

    code = "UPSTREAM_UNAVAILABLE" if kind == "upstream" else "EMBED_TIMEOUT"

    async def handler(payload):
        if kind == "embed":
            raise EmbedTimeoutError("private provider failure")
        raise HTTPException(503, detail={"code": code, "message": "private provider failure"})

    monkeypatch.setattr(http.gates, "tenant_slot", lambda *args: nullcontext())
    monkeypatch.setattr(http.llm_free, "serving", lambda *args: nullcontext())
    monkeypatch.setattr(http, "_emit_event", lambda *args, **kwargs: None)
    op = dataclasses.replace(OPERATIONS_BY_NAME["memory.search"], handler=handler)
    target = http.gates.Target(
        org="o", namespace="ns", named_namespace="ns", register_namespace="ns"
    )
    call = http._HttpCall(request_id="request", identity={"namespace": "ns"}, target=target)
    with pytest.raises(HTTPException) as raised:
        with invocation.http_call({}, op.name):
            await http._run_handler(op, None, call)
    assert raised.value.status_code == 503
    assert raised.value.detail["code"] == code
    root = spans.get_finished_spans()[0]
    assert root.attributes["loom.call.outcome"] == expected
    assert "private provider failure" not in str(root.attributes)
    assert not root.events


def _assert_authenticated_replay_roots(roots):
    assert len(roots) == 2
    for root in roots:
        assert root.attributes["loom.org"] == "o"
        assert root.attributes["loom.namespace"] == "n"
        assert root.attributes["langfuse.user.id"] == "alice"
        assert {"org:o", "namespace:n"} <= set(root.attributes["langfuse.trace.tags"])
        assert root.attributes["loom.request_id"]
        assert root.attributes["loom.prompt.tool_call_id"] == "logical-replay"
        assert root.attributes["loom.call.outcome"] == "success"
    assert roots[0].context.span_id != roots[1].context.span_id
    assert roots[0].attributes["loom.request_id"] != roots[1].attributes["loom.request_id"]


def test_a_bad_bearer_records_a_call_span_on_http_but_not_on_mcp(monkeypatch, client, spans):
    from server.auth import bearer, jwt
    from server.transport import mcp

    http_client, _rows, _ran = client
    monkeypatch.setattr(jwt, "authenticate_token", bearer.authenticate_token)
    mcp.attach(http_client.app)
    headers = {"Authorization": "Bearer not-a-token"}
    assert http_client.post("/v1/memory.unlock", json={}, headers=headers).status_code == 401
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "loom_op"}}
    assert http_client.post("/mcp", json=call, headers=headers).status_code == 401
    roots = call_roots(spans)
    assert [s.attributes["loom.call.transport"] for s in roots] == ["http"]
    assert roots[0].attributes["loom.call.outcome"] == "refusal"


@pytest.mark.parametrize("transport", ["http", "mcp"])
def test_early_refusal_carries_the_token_identity(monkeypatch, client, spans, transport):
    from server.auth import bearer, jwt
    from server.transport import mcp

    http_client, rows, ran = client
    monkeypatch.setattr(jwt, "authenticate_token", bearer.authenticate_token)
    headers = {"Authorization": "Bearer alice", "X-Loom-Tool-Call-Id": "logical-refusal"}
    if transport == "http":
        headers["X-Request-Id"] = "early-refusal"
        result = http_client.post(
            "/v1/memory.unlock", json={"org": "forged", "namespace": "forged"}, headers=headers
        )
        assert result.status_code == 422
    else:
        mcp.attach(http_client.app)
        result = http_client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "does_not_exist",
                    "arguments": {"org": "forged", "namespace": "forged"},
                },
            },
        )
        assert result.json().get("error") or result.json().get("result", {}).get("isError")
    assert not rows and not ran
    roots = call_roots(spans)
    assert len(roots) == 1
    attributes = roots[0].attributes
    assert attributes["loom.org"] == "o"
    assert attributes["langfuse.user.id"] == "alice"
    assert "org:o" in attributes["langfuse.trace.tags"]
    assert attributes["loom.namespace"] == "-"
    assert "forged" not in str(attributes)
    assert attributes["loom.prompt.tool_call_id"] == "logical-refusal"
    assert attributes["loom.call.outcome"] == "refusal"
    if transport == "http":
        assert result.headers["X-Request-Id"] == attributes["loom.request_id"] == "early-refusal"


@pytest.fixture
def grant_consent(monkeypatch):
    """Grant every namespace `level`; returns the consent lookups made."""

    def grant(level):
        lookups = []

        async def resolve(org, namespace):
            lookups.append((org, namespace))
            return level

        monkeypatch.setattr("server.observability.capture_consent.resolve", resolve)
        return lookups

    return grant


@pytest.fixture
def capture_lookups(grant_consent):
    return grant_consent("query")


def _scoped_tool(monkeypatch, wrap=None):
    """The probe tool with a tenant-scoped input; `wrap` wraps its handler."""
    from dataclasses import replace

    from pydantic import BaseModel

    from server.transport import mcp_call
    from tests.unit.test_mcp_idempotency_replay_conflict import TOOL

    class ScopedInput(BaseModel):
        text: str
        org: str
        namespace: str
        agent: str

    original = mcp_call.TOOLS_BY_NAME[TOOL]
    handler = wrap(original.handler) if wrap else original.handler
    op = replace(original, input_model=ScopedInput, handler=handler)
    monkeypatch.setitem(mcp_call.TOOLS_BY_NAME, TOOL, op)
    return TOOL


def test_http_replay_keeps_the_tenant_identity(client, spans, capture_lookups):
    http_client, rows, ran = client
    headers = {
        "Authorization": "Bearer alice",
        "Idempotency-Key": "identity-replay",
        "X-Loom-Call-Origin": "tool",
        "X-Loom-Tool-Call-Id": "logical-replay",
    }
    first = http_client.post("/v1/memory.unlock", json=BODY, headers=headers)
    replay = http_client.post("/v1/memory.unlock", json=BODY, headers=headers)
    assert first.status_code == replay.status_code == 200
    assert replay.headers["X-Idempotent-Replay"] == "true"
    assert ran == ["k"] and len(rows) == 1
    assert capture_lookups == [("o", "n")]
    _assert_authenticated_replay_roots(call_roots(spans))


@pytest.mark.asyncio
async def test_mcp_replay_keeps_the_tenant_identity(monkeypatch, gated, spans, capture_lookups):
    from tests.unit.test_mcp_idempotency_replay_conflict import _principal

    tool = _scoped_tool(monkeypatch)
    results = []
    for req_id in (1, 2):
        results.append(
            await handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "tools/call",
                    "params": {
                        "name": tool,
                        "arguments": {
                            "text": "safe fixture",
                            "org": "o",
                            "namespace": "n",
                            "agent": "a",
                            "_idempotency_key": "identity-replay",
                        },
                        "_meta": {"loom": {"origin": "tool", "tool_call_id": "logical-replay"}},
                    },
                },
                auth=_principal("alice"),
            )
        )
    assert all(not r["result"]["isError"] for r in results)
    assert results[1]["result"]["_meta"] == {"idempotentReplay": True}
    store, ran = gated
    assert ran == ["safe fixture"] and len(store.rows) == 1
    assert capture_lookups == [("o", "n")]
    _assert_authenticated_replay_roots(call_roots(spans))


def test_request_span_is_tagged_for_erasure_and_left_out_of_langfuse(
    monkeypatch, client, capture_lookups
):
    from server.observability import otel_langfuse

    monkeypatch.setattr(otel_langfuse.settings, "langfuse_sample_rate", 1.0)
    http_client, _rows, _ran = client
    with instrumented(monkeypatch, http_client.app) as exporter:
        response = http_client.post(
            "/v1/memory.unlock", json=BODY, headers={"Authorization": "Bearer alice"}
        )
    assert response.status_code == 200
    finished = exporter.get_finished_spans()
    request = next(s for s in finished if s.kind is trace.SpanKind.SERVER)
    call = call_roots(exporter)[0]
    assert call.context.trace_id != request.context.trace_id
    for span in (request, call):
        assert span.attributes["loom.org"] == "o"
        assert span.attributes["loom.namespace"] == "n"
        assert span.attributes["enduser.id"] == "alice"
    keep = otel_langfuse._LangfuseSpanFilter().keep
    assert not keep(request)
    assert keep(call)
    # Nothing else the request opened reaches Langfuse.
    assert [s.name for s in finished if keep(s)] == ["loom.http"]


@pytest.mark.parametrize(
    "detail, status, expected",
    [
        ({"code": "PROJECTION_BEHIND"}, 503, "refusal"),
        ({"code": "OVERLOADED"}, 503, "refusal"),
        ({"code": "UPSTREAM_UNAVAILABLE"}, 503, "error"),
        ({"code": "AUTH_INSUFFICIENT"}, 403, "refusal"),
        # An authorization check that could not run classifies itself.
        ({"code": "AUTH_INSUFFICIENT", "category": "dependency"}, 403, "error"),
        ({"code": "BACKEND_TIMEOUT"}, 504, "timeout"),
        ({"code": "SCHEMA_PENDING"}, 503, "error"),
        ({"code": "EMBED_TIMEOUT"}, 503, "timeout"),
    ],
)
def test_one_failure_has_the_same_outcome_on_http_and_mcp(spans, detail, status, expected):
    from fastapi import HTTPException

    from server.core.errors import classified

    with pytest.raises(HTTPException):
        with invocation.http_call({}, "memory.get"):
            raise HTTPException(status, detail=detail)
    with tool_call({}) as span:
        result = {"result": {"isError": True, "structuredContent": classified(detail, status)}}
        invocation.record_outcome(span, _call_outcome(result))
    failed = expected in ("error", "timeout")
    for span in spans.get_finished_spans():
        assert span.attributes["loom.call.outcome"] == expected
        assert (span.status.status_code is trace.StatusCode.ERROR) is failed


def test_loom_server_error_keeps_its_own_category(spans):
    from server.core.errors import LoomServerError

    class Forbidden(LoomServerError):
        code = "AUTH_INSUFFICIENT"
        status_code = 403

    for error in (Forbidden("denied"), Forbidden("unverified", category="dependency")):
        with pytest.raises(LoomServerError):
            with invocation.http_call({}, "memory.set"):
                raise error
    outcomes = [span.attributes["loom.call.outcome"] for span in spans.get_finished_spans()]
    assert outcomes == ["refusal", "error"]


@pytest.mark.asyncio
async def test_a_cancelled_call_records_no_outcome(spans):
    with pytest.raises(asyncio.CancelledError):
        with invocation.http_call({}, "memory.get"):
            raise asyncio.CancelledError
    assert "loom.call.outcome" not in spans.get_finished_spans()[0].attributes


@pytest.mark.parametrize("caller_type", [[], {}, 3])
def test_malformed_caller_type_does_not_fail_the_call(spans, mcp_client, caller_type):
    response = mcp_client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "loom_op",
                "arguments": {"op": "help"},
                "_meta": {"loom": {"caller_type": caller_type}},
            },
        },
    )
    assert response.status_code == 200
    assert not response.json()["result"]["isError"]


def test_batch_request_span_names_no_namespace_and_is_left_out_of_langfuse(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from server.observability import otel_langfuse
    from server.settings import settings
    from server.transport import mcp

    monkeypatch.setattr(otel_langfuse.settings, "langfuse_sample_rate", 1.0)
    monkeypatch.setattr(settings, "identity_provider", "single-user")
    app = FastAPI()
    mcp.attach(app)
    call = {"name": "loom_op", "arguments": {"op": "help"}}
    batch = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": call},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": call},
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "initialize",
            "params": {"protocolVersion": "2025-11-25"},
        },
        {"jsonrpc": "2.0", "id": 5, "method": "resources/list"},
    ]
    with instrumented(monkeypatch, app) as exporter:
        with TestClient(app) as client:
            assert client.post("/mcp", json=batch).status_code == 200
    finished = exporter.get_finished_spans()
    request = next(s for s in finished if s.kind is trace.SpanKind.SERVER)
    calls = call_roots(exporter)
    assert len(calls) == 2
    assert request.attributes["loom.call.enclosing"] is True
    assert "loom.namespace" not in request.attributes
    keep = otel_langfuse._LangfuseSpanFilter().keep
    exported = [s for s in finished if keep(s)]
    assert sorted(s.name for s in exported) == ["mcp.tool", "mcp.tool"]


def test_a_bool_is_no_request_id(spans):
    with invocation.mcp_call({}, {}, "tools/call", toolset="core", request_id=True):
        pass
    (root,) = call_roots(spans)
    assert "jsonrpc.request.id" not in root.attributes
    assert root.attributes["loom.root"] == "mcp"


def test_a_caller_cannot_claim_the_worker_origin():
    headers = {"x-loom-call-origin": "worker", "x-loom-caller-type": "worker"}
    assert invocation.from_headers(headers) == {"origin": "unknown"}


@pytest.mark.parametrize("level", ["query", "all"])
def test_http_handler_runs_at_the_granted_capture_level(
    monkeypatch, client, spans, grant_consent, level
):
    from server.transport import http

    lookups = grant_consent(level)
    seen = []
    run_handler = http._run_handler

    async def recording(*args):
        seen.append(genai.current_capture_level())
        return await run_handler(*args)

    monkeypatch.setattr(http, "_run_handler", recording)
    http_client, _rows, _ran = client
    headers = {"Authorization": "Bearer alice", "Idempotency-Key": f"consent-{level}"}
    for _ in range(2):
        assert http_client.post("/v1/memory.unlock", json=BODY, headers=headers).status_code == 200
    assert seen == [level]
    assert lookups == [("o", "n")]


@pytest.mark.asyncio
@pytest.mark.parametrize("level", ["query", "all"])
async def test_mcp_handler_runs_at_the_granted_capture_level(
    monkeypatch, gated, spans, grant_consent, level
):
    from tests.unit.test_mcp_idempotency_replay_conflict import _principal

    lookups = grant_consent(level)
    seen = []

    def wrap(handler):
        async def recording(payload):
            seen.append(genai.current_capture_level())
            return await handler(payload)

        return recording

    tool = _scoped_tool(monkeypatch, wrap)
    arguments = {"text": "t", "org": "o", "namespace": "n", "agent": "a"}
    for req_id in (1, 2):
        result = await handle_request(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {
                    "name": tool,
                    "arguments": {**arguments, "_idempotency_key": f"consent-{level}"},
                },
            },
            auth=_principal("alice"),
        )
        assert not result["result"]["isError"]
    assert seen == [level]
    assert lookups == [("o", "n")]


def test_in_open_mode_a_bad_bearer_still_records_the_mcp_call(spans, mcp_client):
    call = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "loom_op", "arguments": {"op": "help"}},
    }
    response = mcp_client.post("/mcp", json=call, headers={"Authorization": "Bearer not-a-token"})
    assert response.status_code == 200
    roots = call_roots(spans)
    assert len(roots) == 1
    assert roots[0].attributes["loom.operation"] == "loom_op.help"
    assert roots[0].attributes["loom.call.outcome"] == "success"


def test_authenticated_batch_request_span_carries_the_token_identity(
    monkeypatch, client, capture_lookups
):
    from server.auth import bearer, jwt
    from server.observability import otel_langfuse
    from server.transport import mcp

    monkeypatch.setattr(otel_langfuse.settings, "langfuse_sample_rate", 1.0)
    monkeypatch.setattr(jwt, "authenticate_token", bearer.authenticate_token)
    http_client, _rows, _ran = client
    mcp.attach(http_client.app)
    call = {"name": "loom_op", "arguments": {"op": "help"}}
    batch = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": call},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
    ]
    with instrumented(monkeypatch, http_client.app) as exporter:
        response = http_client.post("/mcp", json=batch, headers={"Authorization": "Bearer alice"})
    assert response.status_code == 200
    finished = exporter.get_finished_spans()
    request = next(s for s in finished if s.kind is trace.SpanKind.SERVER)
    assert request.attributes["loom.org"] == "o"
    assert request.attributes["loom.user_id"] == "alice"
    assert request.attributes["enduser.id"] == "alice"
    assert "loom.namespace" not in request.attributes
    entry = next(s for s in finished if s.attributes.get("rpc_method") == "tools/call")
    assert entry.attributes["loom.call.enclosing"] is True
    assert entry.attributes["loom.org"] == "o"
    keep = otel_langfuse._LangfuseSpanFilter().keep
    assert [s.name for s in finished if keep(s)] == ["mcp.tool"]


def test_x_trace_id_names_the_call_trace_also_for_a_refusal(monkeypatch, client, capture_lookups):
    from server.auth import bearer, jwt

    monkeypatch.setattr(jwt, "authenticate_token", bearer.authenticate_token)
    http_client, _rows, _ran = client
    with instrumented(monkeypatch, http_client.app) as exporter:
        answers = [
            http_client.post("/v1/memory.unlock", json=BODY, headers={"Authorization": auth})
            for auth in ("Bearer alice", "Bearer not-a-token")
        ]
    assert [a.status_code for a in answers] == [200, 401]
    finished = exporter.get_finished_spans()
    calls = call_roots(exporter)
    requests = [s for s in finished if s.kind is trace.SpanKind.SERVER]
    assert [s.attributes["loom.call.outcome"] for s in calls] == ["success", "refusal"]
    for answer, call, request in zip(answers, calls, requests, strict=True):
        assert answer.headers["X-Trace-Id"] == f"{call.context.trace_id:032x}"
        assert answer.headers["X-Trace-Id"] != f"{request.context.trace_id:032x}"


def test_a_supplied_parent_and_the_request_span_are_both_links(spans):
    supplied = "00-11111111111111111111111111111111-2222222222222222-01"
    with trace.get_tracer("test").start_as_current_span("request") as request:
        with tool_call({"_meta": {"traceparent": supplied}}):
            pass
    call = call_roots(spans)[0]
    assert call.parent is None
    assert {link.context.span_id for link in call.links} == {
        int("2" * 16, 16),
        request.get_span_context().span_id,
    }


def test_a_traceparent_header_parents_the_request_span_and_links_the_call(
    monkeypatch, client, capture_lookups
):
    from server.auth import bearer, jwt

    monkeypatch.setattr(jwt, "authenticate_token", bearer.authenticate_token)
    http_client, _rows, _ran = client
    headers = {
        "Authorization": "Bearer alice",
        "traceparent": "00-11111111111111111111111111111111-2222222222222222-01",
    }
    with instrumented(monkeypatch, http_client.app) as exporter:
        assert http_client.post("/v1/memory.unlock", json=BODY, headers=headers).status_code == 200
    finished = exporter.get_finished_spans()
    request = next(s for s in finished if s.kind is trace.SpanKind.SERVER)
    call = call_roots(exporter)[0]
    assert request.parent.span_id == int("2" * 16, 16)
    assert call.parent is None
    assert {link.context.span_id for link in call.links} == {
        int("2" * 16, 16),
        request.context.span_id,
    }


def test_a_meta_parent_never_takes_a_header_trace_state(spans, mcp_client):
    meta_parent = "00-" + "3" * 32 + "-" + "4" * 16 + "-01"
    headers = {"traceparent": "00-" + "1" * 32 + "-" + "2" * 16 + "-01", "tracestate": "a=1"}
    params = {"name": "loom_op", "arguments": {"op": "help"}, "_meta": {"traceparent": meta_parent}}
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}
    assert mcp_client.post("/mcp", json=call, headers=headers).status_code == 200
    root = call_roots(spans)[0]
    link = next(link for link in root.links if link.context.span_id == int("4" * 16, 16))
    assert not link.context.trace_state


def test_an_excluded_url_still_records_the_call_span(monkeypatch, client, capture_lookups):
    http_client, _rows, _ran = client
    headers = {"Authorization": "Bearer alice"}
    with instrumented(monkeypatch, http_client.app, excluded_urls="/v1/memory.unlock") as exporter:
        assert http_client.post("/v1/memory.unlock", json=BODY, headers=headers).status_code == 200
    finished = exporter.get_finished_spans()
    assert not [s for s in finished if s.kind is trace.SpanKind.SERVER]
    assert [s.name for s in call_roots(exporter)] == ["loom.http"]


def _hidden_op():
    from server.operations.registry import ALL_OPERATIONS
    from server.transport.mcp_op import is_hidden

    return next(op for op in ALL_OPERATIONS if is_hidden(op.name))


def _refused_root(spans, response):
    assert response.json()["result"]["structuredContent"]["code"] == "OP_NOT_ON_MCP"
    root = call_roots(spans)[0]
    assert root.attributes["loom.call.outcome"] == "refusal"
    return root


def test_a_hidden_loom_op_target_is_named_as_its_ledger_row(spans, mcp_client):
    op = _hidden_op()
    params = {"name": "loom_op", "arguments": {"op": op.name}}
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}
    root = _refused_root(spans, mcp_client.post("/mcp", json=call))
    assert root.attributes["loom.operation"] == op.name


def test_a_hidden_tool_called_directly_is_named_as_its_ledger_row(spans, mcp_client):
    op = _hidden_op()
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": op.mcp_tool_name}}
    root = _refused_root(spans, mcp_client.post("/mcp", json=call))
    assert root.attributes["loom.operation"] == op.name


def test_an_assistant_tool_is_named_after_its_op_even_when_refused(monkeypatch, spans, mcp_client):
    from server.operations.registry import OPERATIONS_BY_NAME
    from server.operations.toolsets import MCP_ASSISTANT_OPS
    from server.transport.mcp_op import is_hidden

    async def admitted(*args):
        return None

    monkeypatch.setattr("server.transport.mcp_call._session_content_refusal", admitted)
    # Hidden from every other listing, the assistant toolset calls it directly.
    op = OPERATIONS_BY_NAME[next(n for n in sorted(MCP_ASSISTANT_OPS) if is_hidden(n))]
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": op.mcp_tool_name}}
    response = mcp_client.post("/mcp?toolset=assistant", json=call)
    # The tool resolves, then its argument check refuses the empty call.
    assert response.json()["result"]["structuredContent"]["code"] == "VALIDATION_FAILED"
    root = call_roots(spans)[0]
    assert root.attributes["loom.call.outcome"] == "refusal"
    assert root.attributes["loom.operation"] == op.name


def test_a_screen_refusal_is_named_after_its_op(monkeypatch, client, spans, capture_lookups):
    from server.auth import bearer, jwt
    from server.transport import mcp
    from server.transport.mcp_op import OPERATIONS_BY_NAME, is_hidden

    http_client, _rows, _ran = client
    monkeypatch.setattr(jwt, "authenticate_token", bearer.authenticate_token)
    mcp.attach(http_client.app)
    # A hidden op is refused by the screen first here, and named the same way.
    hidden = OPERATIONS_BY_NAME["memory.bulk_set"]
    assert is_hidden(hidden.name)
    for op in (OPERATIONS_BY_NAME["memory.get"], hidden):
        arguments = {"namespace": "not-granted", "memory_key": "k"}
        params = {"name": op.mcp_tool_name, "arguments": arguments}
        call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}
        response = http_client.post("/mcp", json=call, headers={"Authorization": "Bearer alice"})
        assert response.json()["result"]["structuredContent"]["code"] == "NAMESPACE_NOT_ACCESSIBLE"
    roots = call_roots(spans)
    assert [s.attributes["loom.operation"] for s in roots] == ["memory.get", "memory.bulk_set"]
    assert {s.attributes["loom.call.outcome"] for s in roots} == {"refusal"}


def test_a_nested_call_does_not_take_its_parent_call_as_request_span(spans):
    from server.observability import otel

    def set_namespace(namespace):
        otel.set_loom_attributes(
            op_name="memory.get",
            org="o",
            namespace=namespace,
            agent="a",
            user_id="u",
            request_id="r",
        )

    with tool_call({}) as outer:
        set_namespace("outer")
        with tool_call({}):
            assert invocation.enclosing_span() is None
            set_namespace("inner")
    outer_span = spans.get_finished_spans()[-1]
    assert outer_span.context.span_id == outer.get_span_context().span_id
    assert "loom.call.enclosing" not in outer_span.attributes
    assert outer_span.attributes["loom.namespace"] == "outer"


def test_a_repeated_refusal_in_a_batch_names_every_entry(spans, mcp_client):
    op = _hidden_op()
    entry = {"jsonrpc": "2.0", "method": "tools/call", "params": {"name": op.mcp_tool_name}}
    mcp_client.post("/mcp", json=[{**entry, "id": 1}, {**entry, "id": 2}])
    roots = call_roots(spans)
    assert [s.attributes["loom.operation"] for s in roots] == [op.name, op.name]


def test_a_routed_loom_op_call_refused_after_routing_is_named_after_its_op(spans, mcp_client):
    params = {"name": "loom_op", "arguments": {"op": "memory.get", "arguments": {}}}
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}
    response = mcp_client.post("/mcp", json=call)
    assert response.json()["result"]["structuredContent"]["code"] == "VALIDATION_FAILED"
    root = call_roots(spans)[0]
    assert root.attributes["loom.operation"] == "memory.get"
    assert root.attributes["loom.call.outcome"] == "refusal"


def test_a_handler_timeout_through_the_endpoint_is_a_timeout(monkeypatch, client, spans):
    from server.core.errors import BackendTimeoutError
    from server.transport import http

    def times_out(**fields):
        raise BackendTimeoutError("slow")

    # The fixture's handler builds its answer here, so it raises from the real handler.
    monkeypatch.setattr(http.ALL_OPERATIONS[0].output_model, "model_construct", times_out)
    http_client, _rows, _ran = client
    answer = http_client.post(
        "/v1/memory.unlock", json=BODY, headers={"Authorization": "Bearer alice"}
    )
    assert answer.status_code == 504
    assert [s.attributes["loom.call.outcome"] for s in call_roots(spans)] == ["timeout"]


@pytest.mark.asyncio
async def test_a_level_the_handler_narrows_holds_after_the_call_telemetry(
    monkeypatch, gated, spans, grant_consent
):
    from server.observability import metrics
    from tests.unit.test_mcp_idempotency_replay_conflict import _principal

    # Neither the granted level nor the operator default ("off").
    grant_consent("all")
    after = []

    def wrap(handler):
        async def narrowing(payload):
            genai.narrow_capture_level("query")
            return await handler(payload)

        return narrowing

    monkeypatch.setattr(
        metrics,
        "record_search_quality",
        lambda *a, **k: after.append(genai.current_capture_level()),
    )
    tool = _scoped_tool(monkeypatch, wrap)
    arguments = {"text": "t", "org": "o", "namespace": "n", "agent": "a"}
    params = {"name": tool, "arguments": arguments}
    result = await handle_request(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params},
        auth=_principal("alice"),
    )
    assert not result["result"]["isError"]
    assert after == ["query"]


@pytest.mark.parametrize("org", ["*", ""])
def test_a_wildcard_or_empty_org_token_names_no_org_on_its_spans(spans, org):
    from server.observability import otel

    auth = SimpleNamespace(org=org, subject="alice")
    with tool_call({}):
        otel.stamp_token_identity(auth, "memory.get")
    with trace.get_tracer("test").start_as_current_span("POST /mcp"):
        invocation.mark_batch_request(auth)
    call, request = spans.get_finished_spans()
    assert call.attributes["loom.org"] == request.attributes["loom.org"] == "-"
    assert "org:-" in call.attributes["langfuse.trace.tags"]


@pytest.mark.parametrize(("token_org", "requested_org"), [("*", ""), ("o", "*"), ("", "")])
def test_a_refusal_row_names_no_org_for_a_wildcard_or_empty_org(
    monkeypatch, token_org, requested_org
):
    from server.transport.mcp_ledger import emit_token_refusal

    rows = []
    monkeypatch.setattr(
        "server.observability.ledger.emit_agent_event", lambda **row: rows.append(row)
    )
    auth = SimpleNamespace(org=token_org, subject="alice", consumer="", impersonated_by="", act="")
    emit_token_refusal("memory.set", auth, error_code="ORG_MISMATCH", org=requested_org)
    assert [row["identity"]["org"] for row in rows] == ["-"]


# ---- declared client and conversation id (code call identity) --------------


def test_a_declared_client_is_read_from_the_header_and_mcp_meta():
    with invocation.bind(invocation.from_headers({"x-loom-client": "codex"})):
        assert invocation.declared("client") == "codex"
    with tool_call({"_meta": {"loom": {"client": "cursor"}}}):
        assert invocation.declared("client") == "cursor"
        assert invocation.declared("transport") == "mcp"
    with invocation.bind(invocation.from_headers({"x-loom-client": "not a client!"})):
        assert invocation.declared("client") == ""
    assert invocation.declared("client") == ""  # nothing bound outside a call


def test_a_request_that_declares_nothing_reads_origin_unknown():
    with invocation.bind(invocation.parse({})):
        assert invocation.declared("origin") == "unknown"
        assert invocation.declared("conversation_id") == ""


def test_stamp_names_the_client_and_the_conversation_under_its_genai_name(spans):
    tracer = trace.get_tracer("test")
    with invocation.bind(invocation.parse({"client": "codex", "conversation_id": "c-1"})):
        with tracer.start_as_current_span("with") as span:
            invocation.stamp(span)
    with invocation.bind(invocation.parse({"client": "codex"})):
        with tracer.start_as_current_span("without") as span:
            invocation.stamp(span)
    named, unnamed = spans.get_finished_spans()
    assert named.attributes["loom.call.client"] == "codex"
    assert named.attributes["gen_ai.conversation.id"] == "c-1"
    assert named.attributes["loom.prompt.conversation_id"] == "c-1"
    assert unnamed.attributes["loom.call.client"] == "codex"
    assert "gen_ai.conversation.id" not in unnamed.attributes


def test_recall_labels_are_parsed_and_never_stamped(spans):
    """What a hook declares about its recall is read from a header or an MCP call's
    `_meta.loom`, a word outside the trigger list is dropped, and no span holds either."""
    declared = {"recall_trigger": "error", "recall_cause": "npm\ttest"}
    headers = {"x-loom-" + key.replace("_", "-"): value for key, value in declared.items()}

    def labels():
        return invocation.declared("recall_trigger"), invocation.declared("recall_cause")

    with invocation.http_call(headers, "context.pack"):
        assert labels() == ("error", "npm test")
    with tool_call({"_meta": {"loom": declared}}):
        assert labels() == ("error", "npm test")
    with invocation.bind(invocation.parse({"recall_trigger": "unknown", "recall_cause": ["a"]})):
        assert labels() == ("", "")
    exported = spans.get_finished_spans()
    assert len(exported) == 2
    for span in exported:
        assert not [key for key in span.attributes if "recall" in key]
        assert not {"error", "npm test"} & set(map(str, span.attributes.values()))
