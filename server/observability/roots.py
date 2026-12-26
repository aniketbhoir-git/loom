"""Trace roots: which spans may start a trace, the census of the rest, and untraced work.

Each entry point opens one root span and declares its origin in `loom.root` when the span
starts: an HTTP op, an MCP `tools/call` (alone or in a batch), the chat route, a worker
pass, a live leg, the CLI, or one unit of process background work. The FastAPI server
span around a request is the transport envelope a call root links to, so it counts as
registered too. Any other exported root is an orphan: `OrphanRootCounter` marks it
`loom.trace.orphan = true` and counts it, and Health shows the last hour's count.

Work that can touch private sources runs under `untraced()`: the sampler drops every span
opened inside it, so not even the timing of that work is exported. A request with no
envelope runs under `declared_only()`: a span that would start a trace there without
declaring its origin is dropped, while a call root and the spans under it still record.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextvars import ContextVar
from typing import Any, Final, Literal, get_args

from opentelemetry import context, trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.sampling import Decision, Sampler, SamplingResult
from opentelemetry.trace import SpanKind, Status, StatusCode

from server.core.diagnostics import codes_only

ROOT_ATTR: Final = "loom.root"
ORPHAN_ATTR: Final = "loom.trace.orphan"
Origin = Literal["http", "mcp", "chat", "worker", "live_leg", "background", "cli"]
# The values `loom.root` may take: a root that declares one of them is registered.
REGISTERED_ROOTS: Final[frozenset[str]] = frozenset(get_args(Origin))
# The instrumentation scope of the ASGI server span the FastAPI instrumentor opens around
# a request: the transport envelope a call root links to, registered as such.
ENVELOPE_SCOPE: Final = "opentelemetry.instrumentation.fastapi"
# The scopes the counter names; any other scope counts as `other`, so its series stay few.
KNOWN_SCOPES: Final = frozenset(
    {
        "loom.handlers",
        "loom.genai",
        "loom.workers",
        "loom.cli",
        "opentelemetry.instrumentation.httpx",
        ENVELOPE_SCOPE,
    }
)
# not a setting: the `trace_orphans` problem counts the last hour, as its message, the
# monitoring page and the alert's hourly increase state
_WINDOW_MINUTES: Final = 60
# Test seam: the clock.
_now = time.monotonic

_untraced: ContextVar[bool] = ContextVar("loom_untraced", default=False)
_declared_only: ContextVar[bool] = ContextVar("loom_declared_only", default=False)
_counter: Any = None  # loom.trace.orphan_roots, made by register()
_lock = threading.Lock()
# Orphan roots by minute (monotonic seconds // 60), for the last hour's count.
_minutes: dict[int, int] = {}
_installed = False  # the census is on this process's provider


def is_root(span: Any) -> bool:
    """No parent, or a remote one: the span starts this process's part of a trace."""
    parent = span.parent
    return parent is None or bool(parent.is_remote)


def registered(span: Any) -> bool:
    """The span declared a registered origin when it started, or is the envelope."""
    if (span.attributes or {}).get(ROOT_ATTR) in REGISTERED_ROOTS:
        return True
    scope = getattr(span.instrumentation_scope, "name", "")
    return span.kind is SpanKind.SERVER and scope == ENVELOPE_SCOPE


class OrphanRootCounter(SpanProcessor):
    """Marks each unregistered root `loom.trace.orphan = true` when it starts, and counts
    it when it ends. Installed behind the privacy gate, so it sees what is exported."""

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        try:
            if is_root(span) and not registered(span):
                span.set_attribute(ORPHAN_ATTR, True)
        except Exception:  # noqa: BLE001 — the census must never fail a span start
            pass

    def on_end(self, span: Any) -> None:
        try:
            if (span.attributes or {}).get(ORPHAN_ATTR):
                scope = getattr(span.instrumentation_scope, "name", "")
                _record(scope if scope in KNOWN_SCOPES else "other")
        except Exception:  # noqa: BLE001 — the census must never fail a span end
            pass


def _record(scope: str) -> None:
    minute = int(_now() // 60)
    with _lock:
        _minutes[minute] = _minutes.get(minute, 0) + 1
        for old in [m for m in _minutes if m <= minute - _WINDOW_MINUTES]:
            del _minutes[old]
    if _counter is not None:
        _counter.add(1, attributes={"scope": scope})


def orphan_roots_last_hour() -> int:
    """The orphan roots this process exported in the last hour."""
    floor = int(_now() // 60) - _WINDOW_MINUTES
    with _lock:
        return sum(n for m, n in _minutes.items() if m > floor)


def census_active() -> bool:
    return _installed


def install(provider: Any) -> None:
    """Add the census, behind the privacy gate, as the provider's first processor."""
    global _installed
    from server.observability.otel_privacy import public_span_processor

    provider.add_span_processor(public_span_processor(OrphanRootCounter()))
    _installed = True


def env_sampler() -> Sampler:
    """The sampler the SDK resolves from OTEL_TRACES_SAMPLER and OTEL_TRACES_SAMPLER_ARG,
    ParentBased(ALWAYS_ON) when they are unset: what a provider given none uses."""
    sampler: Sampler = TracerProvider(resource=Resource.get_empty(), shutdown_on_exit=False).sampler
    return sampler


class LoomSampler(Sampler):
    """`inner` (the deployment's sampler), except that nothing is sampled under
    `untraced()`, nor under `declared_only()` a root that declares no origin."""

    def __init__(self, inner: Sampler) -> None:
        self._inner = inner

    def should_sample(
        self,
        parent_context: Any,
        trace_id: int,
        name: str,
        kind: Any = None,
        attributes: Any = None,
        links: Any = None,
        trace_state: Any = None,
    ) -> SamplingResult:
        if _untraced.get() or (
            _declared_only.get()
            and (attributes or {}).get(ROOT_ATTR) not in REGISTERED_ROOTS
            and starts_trace(parent_context)
        ):
            return SamplingResult(Decision.DROP)
        return self._inner.should_sample(
            parent_context, trace_id, name, kind, attributes, links, trace_state
        )

    def get_description(self) -> str:
        return f"LoomSampler({self._inner.get_description()}, untraced and undeclared drops)"


def starts_trace(parent_context: Any = None) -> bool:
    """`is_root` before the span exists: a span opened in `parent_context` (the current
    context by default) would have no parent, or a remote one."""
    parent = trace.get_current_span(parent_context).get_span_context()
    return not parent.is_valid or parent.is_remote


@contextlib.contextmanager
def untraced() -> Iterator[None]:
    """Export no span opened inside: work whose spans could reveal private work's timing,
    and plumbing no trace needs."""
    token = _untraced.set(True)
    try:
        yield
    finally:
        _untraced.reset(token)


@contextlib.contextmanager
def declared_only() -> Iterator[None]:
    """Drop a span opened inside that would start a trace without declaring a registered
    origin: a request the instrumentor opens no envelope for has nothing to hold it, so it
    would be an orphan root. A call root and the spans under it still record."""
    token = _declared_only.set(True)
    try:
        yield
    finally:
        _declared_only.reset(token)


@contextlib.contextmanager
def unit_root(
    origin: Origin,
    name: str,
    *,
    links: Sequence[Any] = (),
    attributes: Mapping[str, Any] | None = None,
) -> Iterator[Any]:
    """A new root, current for the block: no parent, `loom.root = origin` set at its start,
    linked to the valid span contexts in `links`. Yields the span (a non-recording one when
    tracing is off), or None under private work or when the start failed."""
    if codes_only():
        yield None
        return
    try:
        span = trace.get_tracer("loom.handlers").start_span(
            name,
            context=context.Context(),
            links=[trace.Link(c) for c in links if c is not None and c.is_valid],
            attributes={ROOT_ATTR: origin, **(attributes or {})},
        )
    except Exception:  # noqa: BLE001 — optional tracing must not fail the work
        yield None
        return
    token = context.attach(trace.set_span_in_context(span))
    try:
        yield span
    except BaseException as error:
        # A cancellation is not the work's failure.
        if not isinstance(error, asyncio.CancelledError):
            with contextlib.suppress(Exception):
                span.set_attribute("error.type", type(error).__name__)
                span.set_status(Status(StatusCode.ERROR, type(error).__name__))
        raise
    finally:
        context.detach(token)  # logs, never raises, a context it cannot detach
        with contextlib.suppress(Exception):
            span.end()


def background(name: str) -> contextlib.AbstractContextManager[Any]:
    """One unit of process background work: a `background.<name>` root."""
    return unit_root("background", f"background.{name}")


def register(meter: Any) -> None:
    """Make loom.trace.orphan_roots (called from `metrics.init_domain_metrics`)."""
    global _counter
    _counter = meter.create_counter(
        name="loom.trace.orphan_roots",
        unit="{span}",
        description="Exported trace roots no entry point or registered origin opened, by scope",
    )
    # A zero for every scope, so the first orphan after a start moves increase().
    for scope in (*sorted(KNOWN_SCOPES), "other"):
        _counter.add(0, attributes={"scope": scope})
