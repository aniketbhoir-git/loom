"""OpenTelemetry SDK initialization for Loom.

Ships spans/logs/metrics into ClickStack's `otel_*` tables (in LOOM_CLICKSTACK_DATABASE,
`default` when unset) in two
exporter modes:

  - **Direct CH** (default, `LOOM_OTEL_EXPORTER=ch`): batch and INSERT
    straight into those tables via Loom's ClickHouse client — no
    collector. The schema matches what ClickStack's own collector writes,
    so the HyperDX UI renders them natively.
  - **OTLP/HTTP** (`LOOM_OTEL_EXPORTER=otlp`): ship to an external
    collector at `LOOM_OTEL_EXPORTER_OTLP_ENDPOINT`.

No-op when the OTLP endpoint is empty AND `LOOM_OTEL_EXPORTER` is not `ch`:
`init_otel()` returns None and the request path emits no spans.

This module builds the providers and holds the request-path helpers. The
ClickHouse exporters live in `otel_exporters`, the Langfuse span processor in
`otel_langfuse`, and the state gauge probes in `otel_probes` (reading through
`otel_probe_client`).
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from typing import Any

from server.clients._http import SPAN_URL
from server.core.ch_names import otel_table
from server.core.diagnostics import public_only
from server.core.naming import org_or_sentinel
from server.observability import invocation, roots
from server.observability.metrics import TRANSPORTS
from server.observability.otel_exporters import (
    _SPAN_SCHEDULE_DELAY_MS,
    _make_clickhouse_log_exporter,
    _make_clickhouse_metric_exporter,
    _make_clickhouse_span_exporter,
    _metric_preferred_temporality,
    _metric_reader_kwargs,
    _traces_backend_available,
)
from server.observability.otel_langfuse import _add_langfuse_processor
from server.observability.otel_probes import _state_gauge_probes
from server.settings import settings

log = logging.getLogger(__name__)

_initialized = False
_tracer_provider: Any = None
_logger_provider: Any = None
_log_handler: Any = None
_meter_provider: Any = None
_metrics_started = False
_request_counter: Any = None
_request_duration: Any = None
_request_errors: Any = None
_langfuse_processor: Any = None


def _parse_headers(raw: str) -> dict[str, str]:
    """Parse comma-separated K=V pairs into a dict. Tolerates whitespace."""
    out: dict[str, str] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        k, _, v = item.partition("=")
        out[k.strip()] = v.strip()
    return out


# The `service.namespace` resource value on every Loom span, log and metric
# point: the deployment, per OTel semconv; the tenant rides `loom.namespace`.
SERVICE_NAMESPACE = "loom"

# Authentication URLs carry codes and state in their query strings; whatever the
# setting says, they never go into a trace. `/worker-connect/` covers the two routes and
# the dashboard address a worker profile's authorization server redirects to.
_SIGN_IN_URLS = "/oauth/,/v1/connect/,/worker-connect/"


class UnenvelopedRequests:
    """ASGI middleware around every middleware of the server's that opens a span: a request
    no server span holds runs under `roots.declared_only()`. The instrumentor opens none on
    an excluded URL (the health poll, the sign-in routes), nor on any request when it did
    not instrument the app (no traces backend, or the instrumentation failed). A span
    opened there that would start a trace without declaring its origin (an issuer key
    fetch, a token exchange, an MCP batch entry) is dropped instead of exported as an
    orphan root; a call root and the spans under it still record."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] in ("http", "websocket") and roots.starts_trace():
            with roots.declared_only():
                await self.app(scope, receive, send)
        else:
            await self.app(scope, receive, send)


def _fastapi_excluded_urls() -> str:
    """The instrumentor's `excluded_urls`: comma-separated
    regexes matched against the request URL; a match opens no server span, so
    the `http send` / `http receive` children never exist either. Default
    `/v1/health`: the healthcheck poll writes a span every few seconds that
    nobody reads. Sign-in and provider-consent routes are always added."""
    raw = str(settings.otel_excluded_urls).strip()
    return f"{raw},{_SIGN_IN_URLS}" if raw else _SIGN_IN_URLS


def _instrument_fastapi(app: Any) -> None:
    """One parent `POST /v1/<op>` span per request, minus the excluded paths.
    Never raises: telemetry must not fail a boot."""
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.metrics import get_meter_provider

        from server.observability.otel_privacy import asgi_meter_provider

        FastAPIInstrumentor.instrument_app(
            app,
            excluded_urls=_fastapi_excluded_urls(),
            meter_provider=asgi_meter_provider(get_meter_provider()),
        )
    except Exception as e:  # noqa: BLE001 — instrumentation is optional; boot continues without it
        log.warning("FastAPIInstrumentor.instrument_app failed: %s", e)


def init_otel(app: Any | None = None, *, enable_metrics: bool = True) -> Any:
    """Initialize OTel SDK + instrument FastAPI + httpx. Idempotent.

    Returns the TracerProvider (so callers can flush on shutdown).
    Returns None when disabled.

    `enable_metrics=False` is the CLI shape (`loom code ...`): spans and logs
    for a one-shot process, but no MeterProvider — the state gauges would
    otherwise be exported a second time from the CLI process with the same
    values, and a scip-full run lasts long enough for that to double every
    `loom.code.*` panel while it runs.
    """
    global _initialized, _tracer_provider
    if _initialized:
        return _tracer_provider

    # Guard: only a real server process may ship telemetry.
    #
    # `init_otel(app)` is called at MODULE level in server/main.py, so *any*
    # import of that module starts an exporter — including `pytest` collecting a
    # test that imports the app, and short-lived CLI invocations. With
    # LOOM_CH_HOST pointed at production that means test runs write spans, logs
    # and metrics into the production observability tables: ERROR rows such as
    # "No real embedder configured" or "no CH in unit test" land in
    # ClickStack's otel_logs, indistinguishable from a real incident on any
    # dashboard.
    #
    # pytest is detected rather than configured because the failure is silent
    # and the person adding a test will not think to opt out.
    if not settings.otel_enabled:
        log.info("OTel disabled via LOOM_OTEL_ENABLED=false")
        _initialized = True
        return None
    if "pytest" in sys.modules:
        log.debug("OTel suppressed: running under pytest")
        _initialized = True
        return None

    exporter_mode, endpoint = _exporter_mode()
    if exporter_mode is None:
        _initialized = True
        return None
    started = _start_tracing(exporter_mode, endpoint)
    if started is None:
        _initialized = True
        return None
    provider, resource, log_exporter = started
    _tracer_provider = provider

    # Metrics go where the spans go: straight into ClickHouse, or to the
    # OTLP endpoint (a collector in front of ClickStack, say).
    if enable_metrics:
        _init_metrics(resource, exporter_mode, endpoint)

    # Attach a LoggingHandler to the root logger: it stamps the active
    # span's trace_id/span_id on each record, so logs emitted inside a
    # request correlate with their parent trace in HyperDX.
    if log_exporter is not None:
        _attach_log_handler(resource, log_exporter)

    _instrument_http(app, exporter_mode, endpoint)

    _initialized = True
    return provider


def _exporter_mode() -> tuple[str | None, str]:
    """(`ch` | `otlp`, the OTLP endpoint); the mode is None when
    `LOOM_OTEL_EXPORTER` names neither."""
    exporter_mode = settings.otel_exporter.strip().lower()
    endpoint = settings.otel_exporter_otlp_endpoint
    # Resolve mode: explicit `ch` or `otlp`, else infer from endpoint.
    if not exporter_mode:
        exporter_mode = "ch" if not endpoint else "otlp"
    if exporter_mode not in ("ch", "otlp"):
        log.warning("invalid LOOM_OTEL_EXPORTER=%r; OTel disabled", exporter_mode)
        return None, endpoint
    return exporter_mode, endpoint


def _start_tracing(exporter_mode: str, endpoint: str) -> tuple[Any, Any, Any] | None:
    """Build the resource, the exporters and the TracerProvider (the orphan-root
    census, the ClickHouse processor, then Langfuse) and install it. Returns (provider,
    resource, log exporter or None), or None when the ClickHouse exporters fail to build."""
    global _langfuse_processor
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    from server.observability.instance import resource_attributes as _instance_attrs

    # `service.instance.id` is hostname:pid (`$HOSTNAME` alone is set only
    # inside a container), plus loom.build_commit and the launcher's
    # loom.instance_label.
    resource = Resource.create(
        {
            "service.name": settings.otel_service_name,
            "service.namespace": SERVICE_NAMESPACE,
            "deployment.environment.name": settings.otel_environment,
            **_instance_attrs(),
        }
    )

    if exporter_mode == "ch":
        try:
            span_exporter = _make_clickhouse_span_exporter(settings.otel_service_name)
            log_exporter = _make_clickhouse_log_exporter(settings.otel_service_name)
        except Exception as e:  # noqa: BLE001 — OTel is optional; disable on failure
            log.warning("ClickHouse OTel exporter init failed (%s); OTel disabled", e)
            return None
        log.info(
            "OTel SDK initialized — writing spans+logs directly to %s/%s",
            settings.ch_host,
            otel_table("otel_{traces,logs}"),
        )
    else:  # otlp
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )

        headers = _parse_headers(settings.otel_exporter_otlp_headers)
        span_exporter = OTLPSpanExporter(
            endpoint=endpoint.rstrip("/") + "/v1/traces",
            headers=headers if headers else None,
        )
        log_exporter = None  # OTLP log exporter — wire when needed
        log.info("OTel SDK initialized — exporting via OTLP/HTTP to %s", endpoint)

    from server.observability.otel_privacy import public_span_processor

    # The sampler OTEL_TRACES_SAMPLER names, except under `roots.untraced()` and, for an
    # undeclared root, `roots.declared_only()`.
    provider = TracerProvider(resource=resource, sampler=roots.LoomSampler(roots.env_sampler()))
    # First: an orphan root is marked before any exporter sees it.
    roots.install(provider)
    # 3000ms (vs the 5000ms default) bounds the span-loss window before
    # SIGTERM while still batching enough per export to be efficient.
    provider.add_span_processor(
        public_span_processor(
            BatchSpanProcessor(
                span_exporter,
                schedule_delay_millis=_SPAN_SCHEDULE_DELAY_MS,
            )
        )
    )
    # Second, independent processor. Deliberately after the ClickHouse one and
    # deliberately not an `otel_exporter` mode — see `_LangfuseSpanProcessor`.
    _langfuse_processor = _add_langfuse_processor(provider)

    trace.set_tracer_provider(provider)
    return provider, resource, log_exporter


def _make_metric_exporter(exporter_mode: str, endpoint: str) -> Any:
    """The ClickHouse metric exporter, or OTLP/HTTP to `endpoint`'s
    `/v1/metrics` with the same temporality."""
    if exporter_mode == "ch":
        return _make_clickhouse_metric_exporter(settings.otel_service_name)
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter

    headers = _parse_headers(settings.otel_exporter_otlp_headers)
    return OTLPMetricExporter(
        endpoint=endpoint.rstrip("/") + "/v1/metrics",
        headers=headers if headers else None,
        preferred_temporality=_metric_preferred_temporality(),
    )


def _init_metrics(resource: Any, exporter_mode: str, endpoint: str) -> None:
    """The MeterProvider, the per-op request instruments, the domain metrics and
    the state gauges. Never raises: metrics must not stop startup."""
    global _meter_provider, _metrics_started
    try:
        from opentelemetry import metrics
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

        metric_exporter = _make_metric_exporter(exporter_mode, endpoint)
        # One export a minute per process: a counter is read at minute
        # resolution, and the 3 s trace cadence would cost millions of rows
        # and hundreds of parts an hour per table.
        reader = PeriodicExportingMetricReader(metric_exporter, **_metric_reader_kwargs())
        _meter_provider = MeterProvider(
            resource=resource,
            metric_readers=[reader],
            views=_quality_histogram_views(),
        )
        metrics.set_meter_provider(_meter_provider)
        _metrics_started = True
        # The scope name stays "loom.handlers": dashboards and alerts filter on it.
        meter = metrics.get_meter("loom.handlers")
        init_request_instruments(meter)
        # Domain metrics (retrieval quality, lifecycle) + state gauges.
        # Kept in separate modules so cardinality rules live in one place;
        # see server/observability/metrics.py for why.
        try:
            from server.observability import metrics as _domain
            from server.observability import metrics_gauges as _gauges

            _domain.init_domain_metrics(meter)
            _gauges.register_state_gauges(meter, **_state_gauge_probes())
        except Exception as e:  # noqa: BLE001 — domain metrics must not stop OTel
            log.warning("domain metric wiring failed: %s", e)

        # The gauge heartbeat is the ClickHouse exporter's filter; OTLP has none.
        heartbeat = (
            f", gauge heartbeat {settings.otel_gauge_heartbeat_s}s" if exporter_mode == "ch" else ""
        )
        log.info(
            "OTel metrics initialized — emitting every %ds (%s temporality%s) to %s",
            settings.otel_metrics_export_interval_s,
            "delta" if settings.otel_metrics_delta_temporality else "cumulative",
            heartbeat,
            otel_table("otel_metrics_{sum,histogram,gauge}") if exporter_mode == "ch" else endpoint,
        )
    except Exception as e:  # noqa: BLE001 — metrics must not stop startup
        log.warning("OTel metrics init failed: %s", e)


def _attach_log_handler(resource: Any, log_exporter: Any) -> None:
    """A LoggerProvider on `log_exporter` and its LoggingHandler on the root
    logger. Never raises: log export must not stop startup."""
    global _logger_provider, _log_handler
    try:
        import logging as stdlogging

        from opentelemetry.instrumentation.logging.handler import LoggingHandler
        from opentelemetry.logs import set_logger_provider
        from opentelemetry.sdk.logs import LoggerProvider
        from opentelemetry.sdk.logs.export import BatchLogRecordProcessor

        logger_provider = LoggerProvider(resource=resource)
        logger_provider.add_log_record_processor(BatchLogRecordProcessor(log_exporter))
        set_logger_provider(logger_provider)

        from server.core.diagnostics import public_log

        handler = LoggingHandler(
            level=stdlogging.INFO, logger_provider=logger_provider, log_code_attributes=True
        )
        handler.addFilter(public_log)
        stdlogging.getLogger().addHandler(handler)
        _logger_provider = logger_provider
        _log_handler = handler
        log.info("OTel logs handler attached to root logger")
    except Exception as e:  # noqa: BLE001 — log export must not stop startup
        log.warning("OTel log handler init failed: %s", e)


def _instrument_http(app: Any | None, exporter_mode: str, endpoint: str) -> None:
    """FastAPI server spans (when a traces backend exists) and httpx client spans."""
    # Auto-instrument FastAPI: one parent `POST /v1/<op>` span per request.
    # loom.* attributes are attached in `_make_endpoint`. Skipped when no traces
    # backend is reachable — instrumenting then is pointless and crashes the CORS
    # preflight on CI's OTel-asgi version (see _traces_backend_available).
    if app is not None and _traces_backend_available(exporter_mode, endpoint):
        _instrument_fastapi(app)
    elif app is not None:
        log.info(
            "OTel: no traces backend (no %s / OTLP endpoint) — "
            "skipping FastAPI auto-instrumentation",
            otel_table("otel_traces"),
        )

    # Auto-instrument outbound httpx calls as child spans of the request.
    try:
        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

        # BaseInstrumentor.__new__ has no type annotations.
        instrumentor = HTTPXClientInstrumentor()  # type: ignore[no-untyped-call]
        instrumentor.instrument(request_hook=_span_url, async_request_hook=_async_span_url)
    except Exception as e:  # noqa: BLE001 — httpx spans are optional
        log.warning("HTTPXClientInstrumentor failed: %s", e)


# The attributes an httpx client span holds its URL in, under the old and the stable HTTP
# conventions.
_URL_ATTRIBUTES = ("http.url", "url.full")


def _span_url(span: Any, request: Any) -> None:
    """An httpx request hook: a request that names the URL its span records (the
    `SPAN_URL` extension, for a path that names a person or a query that carries a page
    token) has that URL in its client span in place of the one sent."""
    shown = (request.extensions or {}).get(SPAN_URL)
    if not shown or not span.is_recording():
        return
    held = getattr(span, "attributes", None) or {}
    for key in _URL_ATTRIBUTES:
        if key in held:
            span.set_attribute(key, shown)


async def _async_span_url(span: Any, request: Any) -> None:
    """`_span_url` for an async client's requests."""
    _span_url(span, request)


def metrics_on() -> bool:
    """Whether this process exports metrics (`_init_metrics` made its provider), even
    after `shutdown` flushed them."""
    return _metrics_started


def shutdown() -> None:
    """Flush pending spans + logs + metrics before process exit. Called from lifespan."""
    global _tracer_provider, _logger_provider, _meter_provider
    if _meter_provider is not None:
        try:
            _meter_provider.shutdown()
        except Exception as e:  # noqa: BLE001 — a failed flush must not block exit
            log.warning("OTel meter shutdown failed: %s", e)
        finally:
            _meter_provider = None
    if _tracer_provider is not None:
        try:
            _tracer_provider.shutdown()
            log.info("OTel tracer provider shut down (pending spans flushed)")
        except Exception as e:  # noqa: BLE001 — a failed flush must not block exit
            log.warning("OTel tracer shutdown failed: %s", e)
        finally:
            _tracer_provider = None
    if _logger_provider is not None:
        global _log_handler
        # Detach first: anything logged after the provider is gone (aiohttp's
        # connector __del__ at interpreter teardown, for one) would otherwise
        # route into a shut-down exporter and die with "sys.meta_path is
        # None" — pure noise on every CLI exit.
        if _log_handler is not None:
            try:
                import logging as stdlogging

                stdlogging.getLogger().removeHandler(_log_handler)
            except Exception:  # noqa: BLE001 — a failed detach must not block exit
                pass
            _log_handler = None
        try:
            _logger_provider.shutdown()
        except Exception as e:  # noqa: BLE001 — a failed flush must not block exit
            log.warning("OTel logger shutdown failed: %s", e)
        finally:
            _logger_provider = None


def langfuse_processor_status() -> dict[str, Any]:
    """Health of the Langfuse span processor, for `/v1/health`.

    Exists because containment is not the same as correctness: every method on that
    processor now swallows its exceptions so telemetry can never fail a request, and
    a fully-swallowing processor that silently drops everything is its own failure
    mode. `errors > 0` means telemetry is degraded while requests are fine — which
    is exactly the state that would otherwise be invisible.
    """
    proc = _langfuse_processor
    if proc is None:
        return {"attached": False}
    return {
        "attached": True,
        "forwarded": int(getattr(proc, "forwarded", 0)),
        "dropped": int(getattr(proc, "dropped", 0)),
        "errors": int(getattr(proc, "errors", 0)),
    }


def init_request_instruments(meter: Any) -> None:
    """The request instruments, ticked from the ledger row of every request
    `loom_telemetry.sli_minute` counts (`ledger._record_request`)."""
    global _request_counter, _request_duration, _request_errors
    _request_counter = meter.create_counter(
        name="loom.requests",
        description=(
            "Requests, by operation, transport, SLO class, status class and whether an ok"
            " call passed its latency budget"
        ),
        unit="1",
    )
    _request_duration = meter.create_histogram(
        name="loom.request.duration",
        description="Wall-clock duration of requests (refusals too: filter status class ok)",
        unit="ms",
    )
    _request_errors = meter.create_counter(
        name="loom.request.errors",
        description="Requests that did not end ok, by error code, transport and status class",
        unit="1",
    )


@public_only
def record_op(
    op_name: str,
    *,
    transport: str,
    slo_class: str,
    status_class: str,
    duration_ms: float,
    budget_ms: int,
    error_code: str = "",
) -> None:
    """One request on `loom.requests` and `loom.request.duration`, and on
    `loom.request.errors` when its status class is not ok. No-op when OTel metrics are
    disabled.

    Every attribute is closed, so the series are bounded by the registry: ops x 3
    transports x 3 status classes (the SLO class is a function of the op), and on the
    counter `loom.over_budget` splits ok in two. The ledger ticks only a row with an SLO
    class, which only a registered op has. The error code sits on its own instrument,
    without the op, so however many codes the server raises an overflow can never reach the
    status-class counts the server-fault SLO reads.

    `loom.over_budget` is `sli_minute.slow`'s predicate: "true" for an ok call whose
    duration passes `budget_ms`, the budget its ledger row is judged by, else "false". The
    latency objective's burn-rate rules read it.
    """
    try:
        transport = transport if transport in TRANSPORTS else "other"
        attrs = {
            "loom.operation": op_name,
            "loom.transport": transport,
            "loom.slo_class": slo_class,
            "loom.status_class": status_class,
        }
        if _request_counter is not None:
            over = status_class == "ok" and duration_ms > budget_ms
            counted = {**attrs, "loom.over_budget": "true" if over else "false"}
            _request_counter.add(1, attributes=counted)
        if _request_duration is not None:
            _request_duration.record(duration_ms, attributes=attrs)
        if _request_errors is not None and status_class != "ok":
            _request_errors.add(
                1,
                attributes={
                    "loom.error_code": error_code,
                    "loom.transport": transport,
                    "loom.status_class": status_class,
                },
            )
    except Exception:  # noqa: BLE001 — telemetry must never fail a request
        pass


def traced(name: str, **attrs: Any) -> Any:
    """Context manager that emits a child span of the active request.

    Use inside async handlers to make latency hot-spots visible in the
    HyperDX trace waterfall:

        with traced("ch.insert.memory", table="loom.memory"):
            await ch.insert(...)

    The block's wall is also charged to the running step's or request's `span_ms`
    (`request_work.timed`), which loom.write_trace reads. The span is a no-op when OTel is
    disabled or no parent span is recording. Never raises.
    """
    import contextlib

    from server.core import request_work
    from server.core.diagnostics import codes_only

    if codes_only():
        return contextlib.nullcontext()
    try:
        from opentelemetry import trace

        # The scope name stays "loom.handlers": dashboards and alerts filter on it.
        tracer = trace.get_tracer("loom.handlers")

        @contextlib.contextmanager
        def _cm() -> Iterator[trace.Span]:
            with request_work.timed(name), tracer.start_as_current_span(name) as span:
                try:
                    for k, v in attrs.items():
                        if v is not None:
                            span.set_attribute(k, v)
                    # Langfuse turns ANY span carrying a `model` attribute into a
                    # GENERATION. Several call sites pass `model=` purely as
                    # context — `traced("embed.compute.query", model=...)` — and
                    # those would arrive as generations with 0 tokens and $0 cost,
                    # inflating the generation count with empty rows and dragging
                    # down every per-generation average. Real generations come
                    # from `genai.py`, which sets this to "generation" itself.
                    if "model" in attrs:
                        span.set_attribute("langfuse.observation.type", "span")
                except Exception:  # noqa: BLE001 — span attrs must not fail the op
                    pass
                yield span

        return _cm()
    except Exception:  # noqa: BLE001 — tracing must never fail the op
        return contextlib.nullcontext()


def worker_pass_span(name: str) -> Any:
    """Root span `worker.<name>.pass` for one background worker pass.

    Workers have no request parent, so `traced()`'s child span would be a
    root anyway — this exists to give the pass a stable name and identity
    (`loom.worker`, `loom.operation=worker.<name>`) so the CH/LLM/embed spans
    it makes nest under something findable, and to skip the `model`
    special-case that only request handlers need. `loom.root = worker`, set when
    it starts, registers it as a trace root. Returns a context manager
    yielding the span (a no-op span when OTel is disabled). Never raises.
    """
    import contextlib

    try:
        from opentelemetry import trace

        tracer = trace.get_tracer("loom.workers")

        @contextlib.contextmanager
        def _cm() -> Iterator[Any]:
            with invocation.bind({"origin": "worker", "caller_type": "worker"}):
                with tracer.start_as_current_span(
                    f"worker.{name}.pass", attributes={roots.ROOT_ATTR: "worker"}
                ) as span:
                    try:
                        span.set_attribute("loom.worker", name)
                        span.set_attribute("loom.operation", f"worker.{name}")
                        span.set_attribute("langfuse.trace.name", f"worker.{name}")
                        invocation.stamp(span)
                    except Exception:  # noqa: BLE001 — span attrs must not fail the pass
                        pass
                    yield span

        return _cm()
    except Exception:  # noqa: BLE001 — tracing must never fail the pass
        return contextlib.nullcontext()


def set_loom_attributes(
    *,
    op_name: str,
    org: str,
    namespace: str,
    agent: str,
    user_id: str | None,
    request_id: str,
    session_id: str | None = None,
    capture_level: str = "",
) -> None:
    """Set loom.* attributes on the active span and the span a call runs under.

    Called by the transports for each call: stamps the call span and the span
    it runs under, so both filter in HyperDX by tenant or op. No-op when no
    span is active (OTel disabled or exporter unconfigured).

    Also publishes the identity to a ContextVar that the spans the request opens
    read (each model-call span, and with Langfuse configured every span).
    OTel children do NOT inherit a parent's attributes, so without that every
    `llm.*` and `embed.*` span would carry an empty `loom.operation`, and "which
    namespace is burning LLM spend" would be unanswerable from traces.
    """
    try:
        from server.observability import genai as _genai

        _genai.set_identity(
            org=org,
            namespace=namespace,
            agent=agent,
            user_id=user_id or "",
            session_id=session_id or "",
            operation=op_name,
            # Before the handler the transports pass "off" and grant the
            # namespace's level after the replay gate (`genai.set_capture_level`);
            # later calls pass the level in force. Empty falls back to the
            # operator level.
            capture_level=capture_level,
        )
    except Exception:  # noqa: BLE001 — identity is additive; never fail a request
        pass
    try:
        from opentelemetry import trace

        # The span a call runs under is stamped too, so ClickStack's per-span
        # erasure finds it by the same identity as the call's own trace.
        for span in (trace.get_current_span(), invocation.enclosing_span()):
            if span is None or not span.is_recording():
                continue
            span.set_attribute("loom.operation", op_name)
            span.set_attribute("loom.org", org)
            span.set_attribute("loom.namespace", namespace)
            span.set_attribute("loom.agent", agent)
            span.set_attribute("loom.request_id", request_id)
            if user_id:
                span.set_attribute("loom.user_id", user_id)
                # OTel semconv attribute — HyperDX filters by user out of the box.
                span.set_attribute("enduser.id", user_id)
                # Langfuse groups traces by its own key.
                span.set_attribute("langfuse.user.id", user_id)
            if session_id:
                span.set_attribute("loom.session_id", session_id)
                # The real conversation session from `identity`, not the tenant
                # triple: otherwise every conversation would read as one session per
                # agent, and per-conversation drill-down would be impossible.
                span.set_attribute("langfuse.session.id", session_id)
            span.set_attribute("langfuse.trace.tags", invocation.trace_tags(org, namespace))
            # Name the trace explicitly: left implicit, a trace whose children
            # arrive before its root gets an empty name.
            span.set_attribute("langfuse.trace.name", op_name)
    except Exception:  # noqa: BLE001 — trace attrs must never fail a request
        pass


def stamp_token_identity(auth: Any, operation: str, request_id: str = "") -> None:
    """Make an early refusal findable by the token's org and subject; the
    requested namespace is not trusted yet."""
    if auth is None:
        return
    set_loom_attributes(
        op_name=operation,
        org=org_or_sentinel(auth.org),
        namespace="-",
        agent="-",
        user_id=auth.subject,
        request_id=request_id,
        capture_level="off",
    )


def _quality_histogram_views() -> list[Any]:
    """Explicit bucket boundaries for the retrieval-quality histograms.

    OTel's default boundaries are `[0, 5, 10, 25, … 10000]` — sized for
    millisecond latencies. `loom.search.top_similarity` and
    `loom.search.confidence` are valued 0..1, so with the defaults every
    observation lands in the first bucket and *every* quantile over them
    returns that bucket's midpoint (2.5) no matter what the data says; only
    `Sum/Count` would carry real signal.

    Decile buckets for the 0..1 metrics and a small-count ladder for
    `loom.search.results` make p50/p95 meaningful, so "the median search is
    fine but the 5th percentile is terrible" becomes a question you can ask.

    Returns `[]` if the SDK view API is unavailable, leaving default
    aggregation.
    """
    try:
        from opentelemetry.sdk.metrics import Histogram
        from opentelemetry.sdk.metrics.view import (
            ExplicitBucketHistogramAggregation,
            View,
        )
    except ImportError as e:  # pragma: no cover — SDK shape guard
        log.warning("histogram views unavailable, using default buckets: %s", e)
        return []

    unit_scale = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    # Result counts are small and the interesting boundary is "did it return
    # anything at all", so the ladder is dense at the bottom.
    count_scale = [0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 34.0, 55.0, 100.0]
    return [
        View(
            instrument_type=Histogram,
            instrument_name=name,
            aggregation=ExplicitBucketHistogramAggregation(boundaries=bounds),
        )
        for name, bounds in (
            ("loom.search.top_similarity", unit_scale),
            ("loom.search.confidence", unit_scale),
            ("loom.search.judged_relevance", unit_scale),
            ("loom.search.results", count_scale),
        )
    ]


def set_search_attributes(
    *,
    hits: int,
    confidence: float | None,
    top_similarity: float | None,
    abstain: bool,
    abstain_reason: str,
    assists: list[str],
) -> None:
    """Mirror a search's retrieval outcome onto the currently-active span.

    The same numbers already land in `loom.search.*` metrics, but a histogram
    can only be read in aggregate: a falling top-similarity line tells you
    retrieval got worse and gives you no way to reach the requests that made it
    worse. These attributes are what make the quality panels clickable, and
    they are the only way to answer "show me the searches that abstained" —
    an abstention is invisible in latency and error rate, which both look
    healthy while Loom returns nothing useful.

    Bounded values only, same discipline as the metric attributes: counts,
    floats, a capped reason string and a closed set of assist names. No query
    text — spans are sampled but not private, and the query is user content.
    """
    try:
        from opentelemetry import trace

        span = trace.get_current_span()
        if span is None or not span.is_recording():
            return
        span.set_attribute("loom.search.results", int(hits))
        span.set_attribute("loom.search.abstain", bool(abstain))
        if abstain and abstain_reason:
            span.set_attribute("loom.search.abstain_reason", abstain_reason[:48])
        if confidence is not None:
            span.set_attribute("loom.search.confidence", float(confidence))
        if top_similarity is not None:
            span.set_attribute("loom.search.top_similarity", float(top_similarity))
        if assists:
            # Comma-joined rather than an array: HyperDX filters string
            # attributes with `contains`, and Map(String,String) columns can't
            # hold an array anyway.
            span.set_attribute("loom.search.assists", ",".join(sorted(assists)))
    except Exception:  # noqa: BLE001 — span attrs must never fail a search
        pass


def set_session_attributes(*, results: int, truncated: bool = False) -> None:
    """Put the size of a session read's answer (`session.receipt`, `session.list`) on the
    active span. Counts alone: a memory key or a recall's cause can name a file."""
    try:
        from opentelemetry import trace

        span = trace.get_current_span()
        span.set_attribute("loom.session.results", results)
        span.set_attribute("loom.session.truncated", truncated)
    except Exception:  # noqa: BLE001 — span attrs must never fail a read
        pass


__all__ = [
    "init_otel",
    "init_request_instruments",
    "record_op",
    "langfuse_processor_status",
    "set_loom_attributes",
    "set_search_attributes",
    "set_session_attributes",
    "shutdown",
    "traced",
    "worker_pass_span",
]
