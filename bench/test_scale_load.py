"""Pure-function tests for the scale harness — no server, no store, no spend."""

from __future__ import annotations

import argparse
import asyncio
import math
from typing import Any

import httpx
import pytest

from bench.scale_load import (
    _error_code,
    _outcomes,
    _partition_sample,
    _pct,
    _summary,
    backlog,
    fleet,
    op_reads,
    open_loop,
    part_rates,
    published,
    tenant_sql,
)


def test_the_single_shape_puts_every_key_in_one_namespace() -> None:
    assert tenant_sql("single", 10, 2) == ("'scale-one'", "'big'")


def test_the_zipf_shape_names_orgs_and_namespaces_by_tenant_rank() -> None:
    org, ns = tenant_sql("zipf", 10000, 1000)
    # 10 namespaces per org; the rank is floor((T + 1)^u) - 1 for u in [0, 1): 0 to T - 1
    assert "intDiv(" in org and ", 10))" in org and "% 10" in ns
    assert "pow(10001, (n * 0.6180339887498949) % 1)" in org


def test_the_zipf_ranks_reach_every_tenant() -> None:
    # The same arithmetic as the SQL, in Python: every rank from 0 to T - 1 is drawn.
    t = 10
    ranks = {math.floor(pow(t + 1, (n * 0.6180339887498949) % 1)) - 1 for n in range(5000)}
    assert ranks == set(range(t))


def test_a_percentile_is_nearest_rank() -> None:
    assert _pct([], 0.5) == 0.0
    assert _pct([5.0, 1.0, 3.0], 0.5) == 3.0
    assert _pct([float(i) for i in range(1, 101)], 0.99) == 99.0
    assert _summary([1.0, 2.0], {"503:X": 1}) == {
        "n": 2,
        "p50_ms": 1.0,
        "p99_ms": 2.0,
        "mean_ms": 1.5,
        "errors": {"503:X": 1},
    }


def test_a_writes_outcome_is_read_from_its_answer() -> None:
    assert _outcomes("/v1/memory.set", {"noop": True}) == ["noop"]
    assert _outcomes("/v1/memory.set", {"duplicate_of": "m1"}) == ["duplicate"]
    assert _outcomes("/v1/memory.set", {"status": "active"}) == ["written"]
    # a skipped entry (a pinned or locked key) is in `written` with version 0
    written = [{"version": 1}, {"version": 2}, {"version": 0}]
    bulk = {"written": written, "duplicates": ["k1"], "merged": [], "unchecked": 2}
    assert sorted(_outcomes("/v1/memory.bulk_set", bulk)) == [
        "duplicate",
        "unchecked",
        "unchecked",
        "written",
        "written",
    ]
    assert _outcomes("/v1/memory.search", {"results": [{}, {}]}) == ["hits", "hits"]


def test_a_refusals_code_is_its_loom_error_code() -> None:
    body = {"detail": {"code": "ADMISSION_CONTENDED", "message": "busy"}}
    assert _error_code(httpx.Response(503, json=body)) == "ADMISSION_CONTENDED"
    assert _error_code(httpx.Response(502, text="bad gateway")) == ""
    assert _error_code(httpx.Response(500, json={"error": "x"})) == ""


class _Rows:
    def __init__(self, row: list[Any]) -> None:
        self.result_rows = [row]


class _Ch:
    def __init__(self, row: list[Any], flush_row: list[Any] | None = None) -> None:
        self.row = row
        self.flush_row = flush_row

    def query(self, sql: str, parameters: dict[str, Any]) -> _Rows:
        assert parameters["op"] == "memory.set "
        if (
            parameters["flushes"]
            and self.flush_row
            and "({flushes:Bool} AND startsWith(log_comment, 'pg_batch.flush'))" in sql
        ):
            # the publication batch's statements in the window, counted with the op's
            return _Rows([a + b for a, b in zip(self.row, self.flush_row, strict=True)])
        return _Rows(self.row)


def test_op_reads_divides_by_the_calls_sent() -> None:
    # 40 statements, 80 MiB, 3 s of CPU over 20 calls sent, refused ones included
    got = op_reads(_Ch([40, 80 * 2**20, 2**20, 2, 3_000_000]), "memory.set", 0.0, 1.0, 20)
    assert got == {
        "statements_per_call": 2.0,
        "read_mib_per_call": 4.0,
        "max_statement_memory_mib": 1.0,
        "failed_statements": 2,
        "clickhouse_cpu_ms_per_call": 150.0,
    }
    # under the Postgres authority a write also counts the publication batch's statements
    fake = _Ch([2, 0, 0, 0, 1000], flush_row=[3, 0, 0, 0, 4000])
    assert op_reads(fake, "memory.set", 0.0, 1.0, 1)["statements_per_call"] == 2.0
    flushed = op_reads(fake, "memory.set", 0.0, 1.0, 1, flushes=True)
    assert flushed["statements_per_call"] == 5.0 and flushed["clickhouse_cpu_ms_per_call"] == 5.0
    # no call sent: the window's totals, not a division by zero
    assert (
        op_reads(_Ch([0, None, None, 0, None]), "memory.set", 0.0, 1.0, 0)[
            "clickhouse_cpu_ms_per_call"
        ]
        == 0.0
    )


def test_the_open_loop_starts_each_send_on_time_and_counts_those_past_the_cap() -> None:
    started: list[int] = []

    async def held() -> tuple[int, float]:
        # The held sends wait on an event set a second after the 0.1 s schedule, so the
        # first five hold the cap through the schedule however late the loop runs.
        release = asyncio.Event()
        asyncio.get_running_loop().call_later(1.0, release.set)

        async def slow(i: int) -> None:
            started.append(i)
            await release.wait()

        return await open_loop(20, 200.0, 5, slow)

    # 20 sends due over 0.1 s, at most 5 in flight: 5 start, 15 are counted
    skipped, took = asyncio.run(held())
    # the last send is due at 19 / 200 s, and the schedule never starts one early
    assert started == [0, 1, 2, 3, 4] and skipped == 15 and took >= 19 / 200

    async def fast(i: int) -> None:
        started.append(i)

    started.clear()
    # a slot for every send: none is past the cap however late the loop runs
    assert asyncio.run(open_loop(10, 1000.0, 10, fast))[0] == 0 and len(started) == 10


class _PartLog:
    def __init__(self, rows: list[list[Any]]) -> None:
        self.rows = rows
        self.parameters: dict[str, Any] = {}
        self.sql = ""

    def query(self, sql: str, parameters: dict[str, Any] | None = None) -> Any:
        self.sql = sql
        self.parameters = parameters or {}
        out = _Rows([])
        out.result_rows = self.rows
        return out


def test_part_rates_are_per_second_over_the_window_and_skip_tables_with_no_new_part() -> None:
    # (table, new parts, merges, parts merged away) over a 10 s window
    ch = _PartLog([["memory", 20, 4, 24], ["audit_log", 0, 1, 6]])
    got = part_rates(ch, 100.0, 110.0)
    # 20 new parts, and 4 merges that took 24 away and made 4: no net change
    assert got == {
        "memory": {
            "new_parts_per_s": 2.0,
            "merges_per_s": 0.4,
            "parts_merged_per_s": 2.4,
            "net_parts_per_s": 0.0,
        }
    }
    # merging away more parts than it makes still grows when the merges' own parts count
    growing = part_rates(_PartLog([["audit_log", 20, 10, 25]]), 0.0, 10.0)
    assert growing["audit_log"]["net_parts_per_s"] == 0.5
    # the window is sent in microseconds, the unit of event_time_microseconds
    assert ch.parameters == {"a": 100_000_000, "b": 110_000_000}
    # new parts, merges and the parts each merge took, of loom's tables, in that order
    assert (
        "countIf(event_type = 'NewPart'), countIf(event_type = 'MergeParts'), "
        "sumIf(length(merged_from), event_type = 'MergeParts')" in ch.sql
    )
    assert "database = 'loom'" in ch.sql
    # rounded to hundredths: 7 new parts over 3 s
    assert part_rates(_PartLog([["m", 7, 0, 0]]), 0.0, 3.0)["m"]["new_parts_per_s"] == 2.33


def _sample(parts: dict[str, tuple[int, int]], merges: dict[str, int]) -> dict[str, Any]:
    return {
        "parts": {t: {"max_in_partition": m, "active": a} for t, (m, a) in parts.items()},
        "merges": merges,
    }


def test_the_backlog_keeps_the_peak_of_every_sample_and_the_parts_before_and_after() -> None:
    before = _sample({"memory": (3, 5)}, {})
    samples = [
        _sample({"memory": (9, 14)}, {"memory": 2}),
        _sample({"memory": (12, 18), "audit_log": (4, 4)}, {"memory": 1, "audit_log": 3}),
        _sample({"memory_drops": (2, 2)}, {}),
    ]
    after = _sample({"memory": (4, 6), "audit_log": (1, 1)}, {})
    got = backlog(before, samples, after)
    # the peak is a sample's, not the end state's
    assert got["memory"] == {
        "active_before": 5,
        "active_after": 6,
        "max_in_partition": 12,
        "max_merges": 2,
    }
    # a table the run created starts at no part
    assert list(got) == ["audit_log", "memory", "memory_drops"]
    assert got["audit_log"] == {
        "active_before": 0,
        "active_after": 1,
        "max_in_partition": 4,
        "max_merges": 3,
    }
    # no sample: the end state is the peak, and no merge was seen
    assert backlog(before, [], after)["memory"]["max_in_partition"] == 4
    assert backlog(before, [], after)["memory"]["max_merges"] == 0
    # a table seen only in a sample, merged away by the end, is kept
    assert got["memory_drops"] == {
        "active_before": 0,
        "active_after": 0,
        "max_in_partition": 2,
        "max_merges": 0,
    }


def test_published_counts_the_orgs_keys() -> None:
    ch = _PartLog([[1920]])
    assert published(ch, "scale-fleet-r1") == 1920
    assert ch.parameters == {"org": "scale-fleet-r1"}


def test_the_fleet_writes_only_under_the_harness_orgs() -> None:
    # refused before any store is read: own_stores keeps to scale- orgs
    with pytest.raises(SystemExit, match="scale-"):
        fleet(argparse.Namespace(org="fleet-r1"))


class _Sampler:
    """Answers `_partition_sample`'s two reads: parts per table, then merges per table."""

    def __init__(self) -> None:
        self.sqls: list[str] = []

    def query(self, sql: str, parameters: dict[str, Any] | None = None) -> Any:
        self.sqls.append(sql)
        if "system.merges" in sql:
            return _rows_of([["memory", 2], ["audit_log", 1]])
        return _rows_of([["memory", 9, 14], ["audit_log", 3, 3]])


def _rows_of(rows: list[list[Any]]) -> Any:
    out = _Rows([])
    out.result_rows = rows
    return out


def test_a_partition_sample_is_each_tables_peak_partition_active_parts_and_merges() -> None:
    ch = _Sampler()
    assert _partition_sample(ch) == {
        "parts": {
            "memory": {"max_in_partition": 9, "active": 14},
            "audit_log": {"max_in_partition": 3, "active": 3},
        },
        "merges": {"memory": 2, "audit_log": 1},
    }
    parts_sql = ch.sqls[0]
    # active parts of loom's tables, counted per partition and then per table
    assert "database = 'loom' AND active" in parts_sql
    assert "GROUP BY table, partition" in parts_sql and "max(c), sum(c)" in parts_sql
