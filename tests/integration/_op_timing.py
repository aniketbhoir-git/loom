"""The timed method for an op's latency budget: sequential calls against a live server,
p50 and p99 over the measured ones, and the ClickHouse statements each call ran, found in
`system.query_log` by the transport's `<op> <request_id>` tag
(`server/transport/_common.py`)."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from tests.integration._resources import past_rate_limit

WARM_UP, MEASURED = 20, 200


@dataclass(frozen=True)
class Timing:
    p50_ms: float
    p99_ms: float
    request_ids: list[str]  # the measured calls' X-Request-Id headers, in order


async def timed_post(
    c: httpx.AsyncClient, tok: str, op: str, body: dict[str, Any]
) -> tuple[httpx.Response, float]:
    """POST /v1/<op> with `body`: the answer and its milliseconds. A call the op's rate
    limit refuses is sent again after its wait, and only the send that was served is
    timed, so the wait is never counted."""
    took_ms = 0.0

    async def send() -> httpx.Response:
        nonlocal took_ms
        started = time.perf_counter()
        r = await c.post(f"/v1/{op}", json=body, headers={"Authorization": f"Bearer {tok}"})
        took_ms = (time.perf_counter() - started) * 1000
        return r

    r = await past_rate_limit(send)
    return r, took_ms


async def time_op(
    c: httpx.AsyncClient, tok: str, op: str, body: Callable[[int], dict[str, Any]]
) -> Timing:
    """POST /v1/<op> with body(n) for n in range(WARM_UP + MEASURED), one call at a time
    (`timed_post`), each asserted 200; p50 and p99 over the last MEASURED."""
    took: list[float] = []
    request_ids: list[str] = []
    for n in range(WARM_UP + MEASURED):
        r, ms = await timed_post(c, tok, op, body(n))
        assert r.status_code == 200, (op, n, r.status_code, r.text[:400])
        if n >= WARM_UP:
            took.append(ms)
            request_ids.append(r.headers["X-Request-Id"])
    cuts = statistics.quantiles(took, n=100)
    return Timing(p50_ms=cuts[49], p99_ms=cuts[98], request_ids=request_ids)


@dataclass(frozen=True)
class Statement:
    kind: str  # system.query_log query_kind: "Select", "Insert", ...
    tables: frozenset[str]  # system.query_log tables, such as "loom.session_briefs"
    query: str
    duration_ms: int = 0  # system.query_log query_duration_ms


def statements_by_call(
    ch_client: Any, op: str, request_ids: Sequence[str]
) -> dict[str, list[Statement]]:
    """The finished statements each call ran, by request id. A statement digest may follow
    the tag, so the request id is its second word."""
    ch_client.command("SYSTEM FLUSH LOGS query_log")
    rows = ch_client.query(
        "SELECT splitByChar(' ', log_comment)[2] AS request_id, query_kind, tables, query,"
        " query_duration_ms"
        " FROM system.query_log"
        " WHERE event_date >= yesterday() AND type = 'QueryFinish'"
        " AND startsWith(log_comment, {prefix:String})",
        parameters={"prefix": f"{op} "},
    ).result_rows
    out: dict[str, list[Statement]] = {rid: [] for rid in request_ids}
    for rid, kind, tables, query, ms in rows:
        if rid in out:
            out[rid].append(Statement(kind, frozenset(tables), query, int(ms)))
    return out


def count(stmts: Sequence[Statement], kind: str, table: str) -> int:
    """How many of `stmts` are of `kind` and name `table`."""
    return sum(1 for s in stmts if s.kind == kind and table in s.tables)
