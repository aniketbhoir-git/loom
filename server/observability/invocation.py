"""One root span per Loom call, with the caller metadata and outcome of that call.

Each HTTP op, each MCP `tools/call` and each chat answer starts its own trace, because
Langfuse erasure deletes whole traces and an MCP batch can mix namespaces. The span the
call runs under (the request span, or the batch entry span in a batch) gets the
same identity, so ClickStack's per-span erasure finds it.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal, NamedTuple, cast

from opentelemetry import context, trace
from opentelemetry.trace import StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from starlette.requests import ClientDisconnect

from server.core.diagnostics import codes_only
from server.core.errors import TIMEOUT_CODES, LoomServerError, error_class
from server.core.naming import declared_id, org_or_sentinel
from server.core.recall_labels import cause_text, trigger_word
from server.observability import inflight
from server.observability.roots import ROOT_ATTR, Origin
from server.operations.toolsets import named_toolset

Transport = Literal["", "http", "mcp"]
_declared: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "loom_invocation", default=None
)


class _Active(NamedTuple):
    call: Any  # the call's own span
    enclosing: Any  # the span it runs under, or None


_NO_CALL = _Active(None, None)
_active: contextvars.ContextVar[_Active] = contextvars.ContextVar(
    "loom_invocation_active", default=_NO_CALL
)
_ATTRIBUTES = {
    "origin": "loom.call.origin",
    "transport": "loom.call.transport",
    "caller_type": "loom.call.caller_type",
    "hook_event": "loom.call.hook_event",
    "hook_name": "loom.call.hook_name",
    "conversation_id": "loom.prompt.conversation_id",
    "prompt_id": "loom.prompt.prompt_id",
    "tool_call_id": "loom.prompt.tool_call_id",
    "client": "loom.call.client",
    "benchmark_run_id": "loom.benchmark.run_id",
    "benchmark_case_id": "loom.benchmark.case_id",
    "benchmark_variant": "loom.benchmark.variant",
    # The listing the call came from: a label for cost reports, never a grant.
    "toolset": "loom.call.toolset",
}
_DECLARED = tuple(key for key in _ATTRIBUTES if key not in ("origin", "transport", "caller_type"))
# The declared keys read as ids; a toolset is read as a listing name, whose `+` no id takes.
_IDS = tuple(key for key in _DECLARED if key != "toolset")
# Declared for the ledger row alone and stamped on no span: a cause can name a file, and
# spans are exported.
_LEDGER_LABELS: Final[Mapping[str, Callable[[Any], str]]] = {
    "recall_trigger": trigger_word,
    "recall_cause": cause_text,
}
# What a nested bind keeps from the call it runs in.
_INHERITED = ("transport", "prompt_id", "tool_call_id")
# A caller cannot claim to be a worker: the server binds that origin itself.
_ORIGINS = {"tool", "hook", "unknown"}
# The caller type the SDKs' toolset helpers declare. Over MCP such a call is filed under the
# run it claims (`mcp_call._held_claim`), keeps its result text (`lean_results.single_channel`)
# and its connection's `initialize` makes no startup recall (`mcp._with_startup_recall`).
SDK_CALLER: Final = "sdk"
_CALLERS = {"plugin", SDK_CALLER, "cli", "agent"}
# Requests Loom declined; a deployment that cannot serve (`configuration`) is an error.
_REFUSALS = {"input", "auth", "capacity"}
_TOOL_OBSERVATION = {"langfuse.observation.type": "tool"}
# The span attributes one call root may start with.
_Attributes = Mapping[str, str | int | bool]


def parse(value: Any) -> dict[str, str]:
    """The caller metadata a request may declare, dropping anything malformed."""
    source = value if isinstance(value, dict) else {}
    parsed = {key: declared_id(source.get(key)) for key in _IDS}
    parsed["toolset"] = named_toolset(source.get("toolset"))
    parsed.update({key: read(source.get(key)) for key, read in _LEDGER_LABELS.items()})
    caller = source.get("caller_type")
    if isinstance(caller, str) and caller in _CALLERS:
        parsed["caller_type"] = caller
    origin = source.get("origin")
    parsed["origin"] = origin if isinstance(origin, str) and origin in _ORIGINS else "unknown"
    return {key: item for key, item in parsed.items() if item}


def _header_values(headers: Mapping[str, str]) -> dict[str, Any]:
    values: dict[str, Any] = {
        key: headers.get("x-loom-" + key.replace("_", "-")) for key in (*_DECLARED, *_LEDGER_LABELS)
    }
    values["caller_type"] = headers.get("x-loom-caller-type")
    values["origin"] = headers.get("x-loom-call-origin")
    return values


def from_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return parse(_header_values(headers))


@contextlib.contextmanager
def bind(values: Mapping[str, str]) -> Iterator[None]:
    """Declare `values` for the block. A nested bind keeps each `_INHERITED` value of the
    enclosing call that it does not name: a worker pass run inside a request still runs
    under its transport and books to its turn."""
    outer = _declared.get() or {}
    kept = {key: outer[key] for key in _INHERITED if outer.get(key)}
    token = _declared.set({**kept, **values})
    try:
        yield
    finally:
        _declared.reset(token)


def declared(key: str) -> str:
    """The value this request declared for `key` (any key of `_ATTRIBUTES`, `origin` and
    `transport` included, or of `_LEDGER_LABELS`); '' when absent."""
    return (_declared.get() or {}).get(key, "")


def call_transport() -> Transport:
    """The transport `mcp_call` or `http_call` bound for the call in flight: '' outside
    one (a worker, an internal call, a test)."""
    value = declared("transport")
    return cast(Transport, value) if value in ("http", "mcp") else ""


def stamp(span: Any) -> None:
    values = _declared.get() or {}
    for key, value in values.items():
        if key in _LEDGER_LABELS:
            continue
        span.set_attribute(_ATTRIBUTES[key], value)
        span.set_attribute("langfuse.trace.metadata.loom_" + key, value)
    if conversation := values.get("conversation_id"):
        span.set_attribute("gen_ai.conversation.id", conversation)


def enclosing_span() -> Any:
    """The span the current call runs under (the request span, or the batch
    entry span in a batch), or None."""
    return _active.get().enclosing


def trace_tags(org: str, namespace: str) -> list[str]:
    """A call's Langfuse trace tags: erasure (`server/erasure/app/backends.py`) finds a
    tenant's traces by these two `key:value` shapes."""
    return [f"org:{org}", f"namespace:{namespace}"]


def mark_batch_request(auth: Any) -> None:
    """Mark the current span as an MCP batch's request span: Langfuse drops it,
    and it carries the token's org and subject. Its calls may name different
    namespaces, so it names none."""
    span = trace.get_current_span()
    if not span.is_recording():
        return
    span.set_attribute("loom.call.enclosing", True)
    if auth is not None:
        span.set_attribute("loom.org", org_or_sentinel(auth.org))
        span.set_attribute("loom.user_id", auth.subject)
        span.set_attribute("enduser.id", auth.subject)


def classify(code: Any, status: Any, category: Any = None) -> str:
    """The outcome of a failed call, the same on every transport. A failure
    that names no code, category or status counts as an error."""
    status = status if isinstance(status, int) and status else 500
    if code in TIMEOUT_CODES or status in (408, 504):
        return "timeout"
    if category is None:
        category, _ = error_class(code if isinstance(code, str) else "", status)
    return "refusal" if category in _REFUSALS else "error"


def record_outcome(span: Any, value: str) -> None:
    if span is None:
        return
    span.set_attribute("loom.call.outcome", value)
    span.set_attribute("langfuse.observation.metadata.loom_outcome", value)
    # A refusal is a request Loom declined, not a failure to serve it.
    if value in ("error", "timeout"):
        span.set_status(StatusCode.ERROR)


@contextlib.contextmanager
def mcp_call(
    params: Mapping[str, Any],
    headers: Mapping[str, str],
    operation: str,
    *,
    toolset: str,
    request_id: Any = None,
    tool: str = "",
) -> Iterator[Any]:
    """The root of one `tools/call`, with the MCP attributes of the GenAI conventions:
    `tool` is the tool the client called, which the caller names only when a tool of that
    name exists. The session and the JSON-RPC id are kept only as declared ids: either
    could carry text. ``toolset`` is the connection's listing, which names the call over
    any header or `_meta` value: the URL decides what the client lists."""
    meta = params.get("_meta")
    meta = meta if isinstance(meta, dict) else {}
    values = _header_values(headers)
    supplied = meta.get("loom")
    if isinstance(supplied, dict):
        values.update(supplied)
    attributes: dict[str, str | int | bool] = {
        ROOT_ATTR: "mcp",
        **_TOOL_OBSERVATION,
        "mcp.method.name": "tools/call",
        "gen_ai.operation.name": "execute_tool",
    }
    if tool:
        attributes["gen_ai.tool.name"] = tool
    if session := declared_id(headers.get("mcp-session-id")):
        attributes["mcp.session.id"] = session
    # The convention types the id as a string; a bool is no id.
    if isinstance(request_id, int) and not isinstance(request_id, bool):
        attributes["jsonrpc.request.id"] = str(request_id)
    elif rid := declared_id(request_id):
        attributes["jsonrpc.request.id"] = rid
    with bind({**parse(values), "transport": "mcp", "toolset": toolset}):
        carrier = _trace_context(headers, meta)
        with _call_span("mcp.tool", carrier, operation, attributes) as span:
            yield span


@contextlib.contextmanager
def http_call(headers: Mapping[str, str], operation: str) -> Iterator[Any]:
    with bind({**from_headers(headers), "transport": "http"}):
        carrier = _trace_context(headers)
        with _call_span("loom.http", carrier, operation, {ROOT_ATTR: "http"}) as span:
            yield span


@dataclass(slots=True, eq=False)
class OpenCall:
    """A call root whose span outlives the block that opened it: a streamed answer ends in
    the response task. `current()` makes it current wherever the call runs; `end()` ends
    it once."""

    span: Any  # None under private work, or when the start failed
    outer: Any  # the request span it runs under, or None
    values: dict[str, str]  # what `bind` declares for the call, its transport included
    ended: bool = False

    @contextlib.contextmanager
    def current(self) -> Iterator[Any]:
        """The call bound and its span current for the block, which never ends it."""
        with bind(self.values):
            active = _active.set(_Active(self.span, self.outer))
            try:
                if self.span is None:
                    yield None
                else:
                    token = context.attach(trace.set_span_in_context(self.span))
                    try:
                        yield self.span
                    finally:
                        context.detach(token)
            finally:
                _active.reset(active)

    def admitted(self, org: str, namespace: str) -> None:
        """Name the namespace the call was admitted to on its span and the span it runs
        under, as the transports do once their gate admits a call: until then both name
        `-` (`otel.stamp_token_identity`). The identity published for the call stays."""
        for span in (self.span, self.outer):
            if span is not None and span.is_recording():
                span.set_attribute("loom.namespace", namespace)
                span.set_attribute("langfuse.trace.tags", trace_tags(org, namespace))

    def end(self, error: BaseException | None) -> None:
        """End the span with the call's outcome; a client that left has none to count."""
        if self.ended:
            return
        self.ended = True
        if self.span is None:
            return
        try:
            if error is None:
                record_outcome(self.span, "success")
            elif not isinstance(error, asyncio.CancelledError | ClientDisconnect):
                record_outcome(self.span, _error_outcome(error))
            self.span.end()
        except Exception:  # noqa: BLE001 — closing telemetry must not fail an answer
            pass


def open_call(
    name: str,
    headers: Mapping[str, str],
    operation: str,
    *,
    origin: Origin,
    transport: Transport,
) -> OpenCall:
    """Start the root of a call that `OpenCall.end` ends, linked as `http_call`'s is."""
    values = {**from_headers(headers), "transport": transport}
    if codes_only():
        return OpenCall(None, None, values)
    with bind(values):
        span, outer = _start(name, _trace_context(headers), {ROOT_ATTR: origin})
        if span is not None:
            stamp(span)
            _name(span, operation)
    return OpenCall(span, outer, values)


def _error_outcome(error: BaseException) -> str:
    if isinstance(error, TimeoutError):
        return "timeout"
    detail = (
        error.to_detail() if isinstance(error, LoomServerError) else getattr(error, "detail", None)
    )
    detail = detail if isinstance(detail, dict) else {}
    return classify(detail.get("code"), getattr(error, "status_code", None), detail.get("category"))


@contextlib.contextmanager
def _call_span(
    name: str, carrier: Mapping[str, str], operation: str, attributes: _Attributes
) -> Iterator[Any]:
    from server.observability import genai  # genai imports this module

    with genai.cleared_identity():
        if codes_only():
            yield None
            return
        span, outer = _start(name, carrier, attributes)
        active = _active.set(_Active(span, outer))
        try:
            # Tracked with tracing off too: the gauges are metrics.
            with inflight.track("request", call_transport()), _as_current(span):
                if span is not None:
                    stamp(span)
                name_call(operation)
                try:
                    yield span
                except BaseException as error:
                    # A client that hung up has no outcome to count.
                    if not isinstance(error, asyncio.CancelledError):
                        record_outcome(span, _error_outcome(error))
                    raise
        finally:
            _active.reset(active)


def name_call(operation: str) -> None:
    """Name the current call's span after the operation it resolved to, and hold its
    in-flight entry to the largest budget of that op (`inflight.set_budget`)."""
    span = _active.get().call
    if span is not None:
        _name(span, operation)
    inflight.set_budget(operation)


def _name(span: Any, operation: str) -> None:
    span.set_attribute("loom.operation", operation)
    span.set_attribute("langfuse.trace.name", operation)


def _trace_context(*sources: Mapping[str, Any]) -> dict[str, str]:
    """The W3C trace context a call links to, both keys from the last source
    that has a `traceparent`."""
    for source in reversed(sources):
        parent = source.get("traceparent")
        if isinstance(parent, str) and len(parent) <= 512:
            state = source.get("tracestate")
            if isinstance(state, str) and len(state) <= 512:
                return {"traceparent": parent, "tracestate": state}
            return {"traceparent": parent}
    return {}


def _start(name: str, carrier: Mapping[str, str], attributes: _Attributes) -> tuple[Any, Any]:
    """Start a new root span linked to the caller's span and the span the call
    runs under. `attributes` carry its origin (`loom.root`), which the orphan-root
    census reads when the span starts. Returns the span and the span it runs under;
    both None when tracing is unavailable."""
    try:
        remote = TraceContextTextMapPropagator().extract(carrier)
        upstream = trace.get_current_span(remote).get_span_context()
        outer = trace.get_current_span()
        span_attributes: dict[str, str | int | bool] = {"loom.call.root": True, **attributes}
        if upstream.is_valid:
            span_attributes["langfuse.trace.metadata.loom_parent_trace_id"] = (
                f"{upstream.trace_id:032x}"
            )
        span = trace.get_tracer("loom.handlers").start_span(
            name,
            context=context.Context(),
            links=[trace.Link(c) for c in (upstream, outer.get_span_context()) if c.is_valid],
            attributes=span_attributes,
        )
    except Exception:  # noqa: BLE001 — optional tracing must not fail a call
        return None, None
    # No request span to mark: none is recording, or the current span is the
    # outer call's own (a nested call on an uninstrumented or excluded path).
    if not outer.is_recording() or outer is _active.get().call:
        return span, None
    # Langfuse drops the span the call runs under: the call's trace replaces it.
    outer.set_attribute("loom.call.enclosing", True)
    return span, outer


@contextlib.contextmanager
def _as_current(span: Any) -> Iterator[None]:
    """Make `span` the current span for the block, then end it; a failure to
    end it never reaches the call."""
    if span is None:
        yield
        return
    token = context.attach(trace.set_span_in_context(span))
    try:
        yield
    finally:
        try:
            context.detach(token)
            span.end()
        except Exception:  # noqa: BLE001 — closing telemetry must not fail a call
            pass
