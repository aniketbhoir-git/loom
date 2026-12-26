"""Spans as a server process exports them, for the tracing tests. `capture` builds a fresh
provider with the production sampler (`LoomSampler(env_sampler())`) and the orphan-root
census installed first, an in-memory exporter behind the privacy gate, and
`trace.get_tracer` patched to it; given an app, it instruments that app as the server
does. It resets the census window and counter afterwards."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from server.observability import roots
from server.observability.otel_privacy import public_span_processor


@dataclass
class Capture:
    exporter: InMemorySpanExporter
    provider: TracerProvider

    def spans(self) -> list[ReadableSpan]:
        return list(self.exporter.get_finished_spans())

    def roots(self) -> list[ReadableSpan]:
        return [s for s in self.spans() if roots.is_root(s)]

    def unit_roots(self, origin: str | None = None) -> list[ReadableSpan]:
        """Roots that declared an origin (`origin`'s alone when given)."""
        return [
            s
            for s in self.roots()
            if (found := (s.attributes or {}).get(roots.ROOT_ATTR)) is not None
            and (origin is None or found == origin)
        ]

    def orphans(self) -> list[ReadableSpan]:
        return [s for s in self.spans() if (s.attributes or {}).get(roots.ORPHAN_ATTR)]

    def named(self, name: str) -> list[ReadableSpan]:
        return [s for s in self.spans() if s.name == name]


@contextmanager
def capture(monkeypatch: pytest.MonkeyPatch, app: Any = None, **options: Any) -> Iterator[Capture]:
    """`options` go to the FastAPI instrumentor with `app` (`excluded_urls`)."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider(sampler=roots.LoomSampler(roots.env_sampler()))
    monkeypatch.setattr(roots, "_installed", False)
    monkeypatch.setattr(roots, "_minutes", {})
    monkeypatch.setattr(roots, "_counter", None)
    roots.install(provider)
    provider.add_span_processor(public_span_processor(SimpleSpanProcessor(exporter)))

    def get_tracer(
        name: str,
        version: str | None = None,
        tracer_provider: trace.TracerProvider | None = None,
        schema_url: str | None = None,
        attributes: Any = None,
    ) -> trace.Tracer:
        return (tracer_provider or provider).get_tracer(name, version, schema_url, attributes)

    monkeypatch.setattr(trace, "get_tracer", get_tracer)
    instrumented = app is not None
    if instrumented:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app, tracer_provider=provider, **options)
    try:
        yield Capture(exporter, provider)
    finally:
        if instrumented:
            from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

            FastAPIInstrumentor.uninstrument_app(app)
        provider.shutdown()
