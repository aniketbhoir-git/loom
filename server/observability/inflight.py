"""Requests, answers and live legs in flight in this process, and how long each has run
against its budget.

- A request's age is its Loom time: its wall time less its waits on model providers, live
  upstreams and gates, which its op's budget does not price. Its budget is the largest its
  op can hold a call of its consumer to, over the op's base budget and every shape it
  prices: a handler notes its shape once it knows it, often after its work, and the stuck
  signal is for work that never ends, which an upper bound still finds.
- An answer's age is its wall time, from admission until its slot is given back, against
  `assistant_answer_ttl_s`.
- A live leg's age is its wall time against its deadline.

`register` exports, per `kind` and `loom.transport`, the oldest age, the count and the
largest age-to-budget ratio; `LoomStuckWork` fires on the ratio. The first metrics export
that reads an entry at twice its budget logs one warning naming the kind, the op and the
request id, so stuck work shows while it runs and not only in the row it writes when it
ends; a process that exports no metrics logs none. Private work opens no entry, and work
whose call or HTTP request is marked for a mirror is left out, as `public_diagnostics`
leaves it out: in an MCP batch, a mark made by an earlier entry covers the later ones. The
registry holds this process's work only.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Final, Literal, get_args

from opentelemetry.metrics import Observation

from server.core.diagnostics import codes_only
from server.core.logging_config import request_id_var
from server.core.request_work import RequestWork, http_owner_bag

log = logging.getLogger(__name__)

InflightKind = Literal["request", "answer", "live_leg"]
KINDS: Final[tuple[InflightKind, ...]] = get_args(InflightKind)
STUCK_LOG_RATIO: Final = 2.0  # not a setting: the chart's default stuckWorkBudgetFactor


@dataclass(eq=False, slots=True)
class Entry:
    """One unit of work in flight, registered until `close`."""

    kind: InflightKind
    transport: str  # http, mcp or other: `metrics.TRANSPORTS`
    # A `time.perf_counter()` reading, the clock of `RequestWork.provider_since`, so
    # `age_s` subtracts readings of one clock.
    started: float
    budget_s: float | None  # None: no budget, so no ratio
    work: RequestWork | None = None  # a request's bag: its waits and its mirror mark
    # The bag of the HTTP request it runs in, which a mark on any of its calls marks too.
    owner: RequestWork | None = None
    op: str = ""  # a request's op, once its call resolves it
    request_id: str = ""
    closed: bool = False
    logged: bool = False  # its stuck line was written

    def close(self) -> None:
        """Unregister the entry; a second call does nothing."""
        with _lock:
            _entries.discard(self)
            self.closed = True

    def age_s(self, now: float) -> float:
        """Seconds run at `now`: a request's Loom time, else the wall time. The bag's
        floats are read without its lock; a torn read costs one sample."""
        wall = now - self.started
        w = self.work
        if w is None:
            return max(0.0, wall)
        return max(0.0, wall - (w.provider_wait_ms_at(now) + w.gate_wait_ms) / 1000.0)

    def marked(self) -> bool:
        """Marked for a mirror, by its own call or by another call of its HTTP request."""
        return any(bag is not None and bag.mirror_marked for bag in (self.work, self.owner))


@dataclass(frozen=True, slots=True)
class Reading:
    count: int = 0
    oldest_age_s: float = 0.0
    max_ratio: float = 0.0


_lock = threading.Lock()
_entries: set[Entry] = set()
# The entry of the request this context runs, which its call's hooks update.
_request: ContextVar[Entry | None] = ContextVar("loom_inflight_request", default=None)


def _transport(value: str) -> str:
    from server.observability.metrics import TRANSPORTS

    return value if value in TRANSPORTS else "other"


def open_entry(kind: InflightKind, *, transport: str, budget_s: float | None) -> Entry | None:
    """Register work in flight until its entry is closed; None under private work, which
    exports no gauge. A request's id is noted once its transport binds it (`note_request`):
    a batch's earlier entry still holds the context's."""
    if codes_only():
        return None
    entry = Entry(
        kind,
        _transport(transport),
        time.perf_counter(),
        budget_s if budget_s and budget_s > 0 else None,
        owner=http_owner_bag(),
        request_id="" if kind == "request" else request_id_var.get() or "",
    )
    with _lock:
        _entries.add(entry)
    return entry


@contextlib.contextmanager
def track(
    kind: InflightKind, transport: str, budget_s: float | None = None
) -> Iterator[Entry | None]:
    """The block registered as work in flight, closed however it ends. A request's entry is
    the one this module's hooks update inside the block."""
    entry = open_entry(kind, transport=transport, budget_s=budget_s)
    token = _request.set(entry) if kind == "request" else None
    try:
        yield entry
    finally:
        if token is not None:
            _request.reset(token)
        if entry is not None:
            entry.close()


def _open_request() -> Entry | None:
    entry = _request.get()
    return entry if entry is not None and not entry.closed else None


def detach_request() -> None:
    """This context no longer updates its request's entry: a copy of the call's context that
    binds a row of its own (`mcp_ledger.emit_token_refusal`) would otherwise give the call
    its fresh bag and its consumer's budget."""
    _request.set(None)


def attach_work(bag: RequestWork) -> None:
    """The request's bag, whose waits its age leaves out."""
    if (entry := _open_request()) is not None:
        entry.work = bag


def note_request(request_id: str) -> None:
    """The request's id, once its transport binds it, for the stuck line."""
    if (entry := _open_request()) is not None:
        entry.request_id = request_id


def set_budget(op_name: str) -> None:
    """The request's op once its call resolves it, and its budget (`resolve_budget`). A
    label that names no op changes nothing."""
    if (entry := _open_request()) is None:
        return
    from server.operations.registry import OPERATIONS_BY_NAME

    if op_name in OPERATIONS_BY_NAME:
        entry.op = op_name
        resolve_budget()


def resolve_budget() -> None:
    """The request's budget: the largest of its op's base and shape budgets, held for its
    consumer as its ledger row's is (`budgets.held_budget_ms`: overrides,
    `latency_budget_multiplier`). `set_current_consumer` calls it again once the consumer is
    bound."""
    if (entry := _open_request()) is None or not entry.op:
        return
    from server.observability.budgets import held_budget_ms
    from server.observability.consumer import current_consumer
    from server.operations.registry import OPERATIONS_BY_NAME

    if (op := OPERATIONS_BY_NAME.get(entry.op)) is None:
        return
    priced = max((op.budget_p99_ms, *op.shape_budgets_p99_ms.values()))
    ms = held_budget_ms(op.name, priced, consumer=current_consumer())
    entry.budget_s = ms / 1000.0 if ms > 0 else None


def end_request() -> None:
    """Close the request's entry: its answer's entry tracks the call from here."""
    if (entry := _request.get()) is not None:
        entry.close()


def snapshot(now: float | None = None) -> dict[tuple[str, str], Reading]:
    """Every (kind, transport) pair, zero when none is in flight, so each series is
    continuous. Logs the stuck line of each entry it first finds at `STUCK_LOG_RATIO`."""
    from server.observability.metrics import TRANSPORTS

    t = time.perf_counter() if now is None else now
    with _lock:
        live = list(_entries)
    readings: dict[tuple[str, str], Reading] = {
        (kind, transport): Reading() for kind in KINDS for transport in TRANSPORTS
    }
    for e in live:
        if e.marked():
            continue
        age = e.age_s(t)
        budget = e.budget_s  # read once: its request may resolve it again meanwhile
        ratio = age / budget if budget else 0.0
        if ratio >= STUCK_LOG_RATIO and not e.logged:
            e.logged = True
            log.warning(
                "work in flight at %.1f times its budget: kind=%s op=%s request=%s "
                "age_s=%.3f budget_s=%.3f",
                ratio,
                e.kind,
                e.op or "-",
                e.request_id or "-",
                age,
                budget,
            )
        key = (e.kind, e.transport)
        r = readings[key]
        readings[key] = Reading(r.count + 1, max(r.oldest_age_s, age), max(r.max_ratio, ratio))
    return readings


def register(meter: Any) -> None:
    """Three observable gauges (called from `metrics.init_domain_metrics`), read from one
    snapshot per metrics export, so an export's three series describe one instant: a gauge
    that already read the current snapshot takes the next. The SDK runs an export's
    callbacks one at a time."""
    current: dict[tuple[str, str], Reading] | None = None
    read: set[str] = set()  # the gauges that read `current`

    def readings(field: str) -> dict[tuple[str, str], Reading]:
        nonlocal current
        if current is None or field in read:
            current = None  # a snapshot that raises leaves none to the export's other gauges
            read.clear()
            current = snapshot()
        read.add(field)
        return current

    def observe(field: str) -> Callable[[Any], Iterable[Observation]]:
        def callback(_options: Any) -> Iterable[Observation]:
            try:
                return [
                    Observation(getattr(r, field), {"kind": kind, "loom.transport": transport})
                    for (kind, transport), r in readings(field).items()
                ]
            except Exception:  # noqa: BLE001 — a gauge read must not fail the export
                return []

        return callback

    meter.create_observable_gauge(
        name="loom.inflight.oldest_age_s",
        unit="s",
        callbacks=[observe("oldest_age_s")],
        description="Age of the oldest request (Loom time), answer or live leg in flight, "
        "by kind and loom.transport",
    )
    meter.create_observable_gauge(
        name="loom.inflight.count",
        unit="{call}",
        callbacks=[observe("count")],
        description="Requests, answers and live legs in flight, by kind and loom.transport",
    )
    meter.create_observable_gauge(
        name="loom.inflight.oldest_budget_ratio",
        unit="1",
        callbacks=[observe("max_ratio")],
        description="Largest age-to-budget ratio among the work in flight, by kind and "
        "loom.transport; LoomStuckWork fires on it",
    )
