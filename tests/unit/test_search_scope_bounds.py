"""Bounded search cost per tenant: an org's memory searches scanning vectors are capped
per process at its share of LOOM_MEMORY_SEARCH_ORG_VECTOR_SLOTS (429 past it, before a
vector leg runs), and a write into a namespace whose vectors pass
LOOM_NAMESPACE_SCAN_CEILING_ROWS says so on `degraded` without waiting for the count."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from server.core import tenant_slots
from server.core.errors import RateLimitedError
from server.memory.api.models_search import MemorySearchInput
from server.memory.app import scan_ceiling
from server.observability import degradations
from server.settings import settings
from tests.unit.clickhouse_local import CLICKHOUSE, EMBEDDINGS, run
from tests.unit.clock_fake import ManualClock
from tests.unit.memory_search_fakes import install_search_fakes


@pytest.fixture(autouse=True)
def _one_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "memory_search_org_vector_slots", 2)
    monkeypatch.setattr(settings, "replica_count", 1)
    monkeypatch.setattr(settings, "web_workers", 1)
    monkeypatch.setattr(tenant_slots, "_VECTOR_SCANS", {})


# ---------------------------------------------------------------------------
# The per-org vector-scan slots.
# ---------------------------------------------------------------------------


def test_the_cap_is_the_deployments_divided_by_its_processes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "memory_search_org_vector_slots", 32)
    monkeypatch.setattr(settings, "replica_count", 4)
    monkeypatch.setattr(settings, "web_workers", 2)
    assert tenant_slots.vector_scan_cap() == 4
    monkeypatch.setattr(settings, "replica_count", 64)  # never below one
    assert tenant_slots.vector_scan_cap() == 1
    monkeypatch.setattr(settings, "memory_search_org_vector_slots", 0)  # no cap
    assert tenant_slots.vector_scan_cap() == 0


async def _request(org: str, entered: asyncio.Event, release: asyncio.Event) -> None:
    """One request (`hold` binds its scan count) running one scan until `release`."""
    with tenant_slots.hold(org), tenant_slots.vector_scan(org):
        entered.set()
        await release.wait()


async def test_admits_the_share_and_refuses_one_more_with_429() -> None:
    release = asyncio.Event()
    entered = [asyncio.Event(), asyncio.Event()]
    holders = [asyncio.create_task(_request("acme", e, release)) for e in entered]
    await asyncio.gather(*(e.wait() for e in entered))
    with tenant_slots.hold("acme"):
        with pytest.raises(RateLimitedError) as caught:
            with tenant_slots.vector_scan("acme"):
                pass
    assert caught.value.status_code == 429 and caught.value.code == "RATE_LIMITED"
    assert caught.value.extra["retry_after_s"] == 1
    with tenant_slots.hold("other"), tenant_slots.vector_scan("other"):  # its own share
        assert tenant_slots._VECTOR_SCANS == {"acme": 2, "other": 1}
    release.set()
    await asyncio.gather(*holders)
    assert tenant_slots._VECTOR_SCANS == {}


async def test_a_requests_concurrent_scans_share_one_slot() -> None:
    """A search's namespaces, its sub-queries, and sibling searches one request starts as
    tasks before any scan runs (loom_search's repository decisions, context.pack's
    sections) run on one slot."""
    gate = asyncio.Event()
    seen: list[int] = []

    async def search() -> None:
        with tenant_slots.vector_scan("acme"):
            seen.append(tenant_slots._VECTOR_SCANS["acme"])
            await gate.wait()

    with tenant_slots.hold("acme"):
        siblings = [asyncio.create_task(search()) for _ in range(3)]
        await asyncio.sleep(0)
        assert seen == [1, 1, 1] and tenant_slots._VECTOR_SCANS == {"acme": 1}
        gate.set()
        await asyncio.gather(*siblings)
        # between scans the request holds none
        assert tenant_slots._VECTOR_SCANS == {}
        with tenant_slots.vector_scan("acme"):  # a later scan takes it again
            assert tenant_slots._VECTOR_SCANS == {"acme": 1}
    assert tenant_slots._VECTOR_SCANS == {}


async def test_a_later_scan_finds_the_share_full_and_answers_429() -> None:
    release = asyncio.Event()
    entered = [asyncio.Event(), asyncio.Event()]
    with tenant_slots.hold("acme"):
        with tenant_slots.vector_scan("acme"):
            pass  # the request's first scan ran and gave the slot back
        holders = [asyncio.create_task(_request("acme", e, release)) for e in entered]
        await asyncio.gather(*(e.wait() for e in entered))
        with pytest.raises(RateLimitedError), tenant_slots.vector_scan("acme"):
            pass
    release.set()
    await asyncio.gather(*holders)
    assert tenant_slots._VECTOR_SCANS == {}


def test_a_failing_scan_releases_its_slot() -> None:
    with tenant_slots.hold("acme"):
        for _ in range(3):
            with pytest.raises(ValueError), tenant_slots.vector_scan("acme"):
                raise ValueError("leg failed")
        assert tenant_slots._VECTOR_SCANS == {}


def test_a_scan_outside_a_request_is_not_capped() -> None:
    """A worker's search (source sync's decision mining, the curator) runs outside any
    request, so a busy org never makes a worker give up its pass."""
    with tenant_slots.vector_scan("acme"), tenant_slots.vector_scan("acme"):
        with tenant_slots.vector_scan("acme"):
            assert tenant_slots._VECTOR_SCANS == {}


async def test_the_transport_gate_binds_the_requests_scans() -> None:
    from server.auth.jwt import AuthInfo
    from server.operations.base import Role
    from server.transport import gates

    auth = AuthInfo(
        subject="s", org="acme", namespaces=("n",), roles=(Role.VIEWER,), is_service_account=False
    )
    target = gates.Target(org="acme", namespace="n", named_namespace="n", register_namespace="n")
    with gates.tenant_slot(auth, target), tenant_slots.vector_scan("acme"):
        assert tenant_slots._VECTOR_SCANS == {"acme": 1}
    assert tenant_slots._VECTOR_SCANS == {}


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    return install_search_fakes(monkeypatch)


def _input(org: str = "o", query: str = "q") -> MemorySearchInput:
    return MemorySearchInput(
        org=org, namespace="ns", agent="a", query=query, namespace_scope="this", auto_touch=False
    )


async def _search(inp: MemorySearchInput) -> Any:
    from server.memory.app.search import handle_memory_search

    with tenant_slots.hold(inp.org):  # as the transport holds it around the op
        return await handle_memory_search(inp)


async def test_memory_search_scans_on_its_requests_slot(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from server.memory.app import retrieval

    held: list[dict[str, int]] = []
    scan = retrieval.vector_search

    async def recording(q: Any, *, ch: Any = None) -> Any:
        held.append(dict(tenant_slots._VECTOR_SCANS))
        return await scan(q, ch=ch)

    monkeypatch.setattr(retrieval, "vector_search", recording)
    await _search(_input())
    # the main leg and the sub-queries of a comparative question, each on the one slot
    await _search(_input(query="is the red plan cheaper than the blue plan"))
    assert len(held) >= 2 and all(h == {"o": 1} for h in held)
    assert tenant_slots._VECTOR_SCANS == {}


async def test_memory_search_past_the_share_answers_429_before_any_vector_scan(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(tenant_slots._VECTOR_SCANS, "o", 2)  # the org's share is in use
    with pytest.raises(RateLimitedError):
        await _search(_input())
    assert env.search_queries == []
    assert tenant_slots._VECTOR_SCANS == {"o": 2}
    await _search(_input("another"))  # another org still searches
    assert env.search_queries


# ---------------------------------------------------------------------------
# The scope-size flag on a write.
# ---------------------------------------------------------------------------


@pytest.fixture
def counts(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The namespace's vector rows the flag's count reads, and the counts it made."""
    state: dict[str, Any] = {"rows": 0, "calls": 0, "fail": False}

    async def count(org: str, namespace: str, *, ch: Any = None) -> int:
        state["calls"] += 1
        if state["fail"]:
            raise RuntimeError("clickhouse down")
        return int(state["rows"])

    monkeypatch.setattr(scan_ceiling.embeddings, "namespace_vector_rows", count)
    monkeypatch.setattr(settings, "namespace_scan_ceiling_rows", 1000)
    monkeypatch.setattr(settings, "namespace_scan_size_ttl_s", 300)
    clock = ManualClock()
    monkeypatch.setattr(scan_ceiling.time, "monotonic", clock.monotonic)
    state["clock"] = clock
    scan_ceiling.reset()
    degradations.begin()
    return state


async def _refreshed() -> None:
    """Let the refreshes the flag started finish, and their done callbacks run."""
    await asyncio.gather(*scan_ceiling._refreshing.values())
    await asyncio.sleep(0)


def _flagged() -> bool:
    return any("namespace_over_scan_ceiling" in d for d in degradations.current())


async def test_a_write_is_flagged_from_the_kept_count_and_never_waits_for_it(
    counts: dict[str, Any],
) -> None:
    counts["rows"] = 1001
    scan_ceiling.flag_write("o", "n")
    # nothing kept yet: the count starts beside the answer, which says nothing
    assert not _flagged() and set(scan_ceiling._refreshing) == {("o", "n")}
    await _refreshed()
    scan_ceiling.flag_write("o", "n")
    assert _flagged() and counts["calls"] == 1 and not scan_ceiling._refreshing
    assert "past 1000 rows" in degradations.current()[0]
    assert "1001" not in degradations.current()[0]  # the reason names no count
    # and the response carries it on `degraded`
    body = degradations.on_response({"version": 1})
    assert any("search: namespace_over_scan_ceiling" in d for d in body["degraded"])

    degradations.begin()
    scan_ceiling.flag_write("o", "other")  # each namespace its own
    assert not _flagged()


async def test_the_count_is_kept_for_its_ttl_then_counted_again(counts: dict[str, Any]) -> None:
    clock = counts["clock"]
    counts["rows"] = 5000
    scan_ceiling.flag_write("o", "n")
    await _refreshed()
    clock.advance(299)
    scan_ceiling.flag_write("o", "n")
    assert counts["calls"] == 1
    clock.advance(1)
    counts["rows"] = 10  # the namespace shrank
    degradations.begin()
    scan_ceiling.flag_write("o", "n")
    scan_ceiling.flag_write("o", "n")  # one refresh at a time
    assert _flagged()  # judged on the kept count until the new one lands
    await _refreshed()
    assert counts["calls"] == 2
    degradations.begin()
    scan_ceiling.flag_write("o", "n")
    assert not _flagged()


async def test_a_failed_count_keeps_the_old_one_and_is_retried(counts: dict[str, Any]) -> None:
    clock = counts["clock"]
    counts["rows"] = 5000
    scan_ceiling.flag_write("o", "n")
    await _refreshed()
    clock.advance(400)
    counts["fail"] = True
    scan_ceiling.flag_write("o", "n")
    await _refreshed()
    degradations.begin()
    scan_ceiling.flag_write("o", "n")
    assert _flagged()  # the old count still judges the write
    await _refreshed()
    assert counts["calls"] == 3  # and the expired count is asked for again


async def test_the_flag_is_off_at_zero(
    counts: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "namespace_scan_ceiling_rows", 0)
    scan_ceiling.flag_write("o", "n")
    assert not scan_ceiling._refreshing and counts["calls"] == 0 and not _flagged()


async def test_memory_set_flags_its_namespace_and_a_dry_run_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from server.memory.api.models_crud import MemorySetInput, MemorySetOutput
    from server.memory.app import write

    flagged: list[tuple[str, str]] = []

    async def stored(input: MemorySetInput, **_: Any) -> MemorySetOutput:
        return MemorySetOutput(version=1, namespace=input.namespace, memory_key=input.memory_key)

    monkeypatch.setattr(write, "_handle_memory_set", stored)
    monkeypatch.setattr(scan_ceiling, "flag_write", lambda org, ns: flagged.append((org, ns)))
    base = {"org": "o", "namespace": "n", "agent": "a", "memory_key": "k", "value": "v"}
    await write.handle_memory_set(MemorySetInput(**base))
    await write.handle_memory_set(MemorySetInput(**base, dry_run=True))
    assert flagged == [("o", "n")]


class _Recorder:
    """A ClickHouse client that keeps the statement it is sent and answers nothing."""

    def __init__(self) -> None:
        self.sql = ""
        self.params: dict[str, Any] = {}

    async def query_one(self, sql: str, params: dict[str, Any]) -> None:
        self.sql, self.params = sql, params


@pytest.mark.skipif(CLICKHOUSE is None, reason="needs the clickhouse binary")
async def test_the_count_is_the_namespaces_live_vector_rows_every_version_included() -> None:
    from server.memory.store.embeddings import namespace_vector_rows

    ch = _Recorder()
    await namespace_vector_rows("o", "n", ch=ch)
    assert "FINAL" not in ch.sql
    rows = [
        ("o", "n", "a", 1, "NULL"),
        ("o", "n", "a", 2, "NULL"),  # a version not merged away yet: the scan reads it
        ("o", "n", "b", 1, "now()"),  # tombstoned
        ("o", "other", "a", 1, "NULL"),
        ("x", "n", "a", 1, "NULL"),
    ]
    inserts = [
        "INSERT INTO loom.memory_embeddings (org, namespace, memory_key, version, "
        "tombstoned_at, embedding, memory_key_embedding) "
        f"SELECT '{o}', '{n}', '{k}', {v}, {t}, arrayWithConstant(3072, 0.5), "
        "arrayWithConstant(3072, 0.5)"
        for o, n, k, v, t in rows
    ]
    out = run([*EMBEDDINGS, *inserts], ch.sql, ch.params)
    assert [int(r["vector_rows"]) for r in out] == [2]


async def test_the_kept_counts_are_bounded(
    counts: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = counts["clock"]
    monkeypatch.setattr(scan_ceiling, "_MAX_ENTRIES", 2)
    for ns in ("a", "b", "c"):
        await scan_ceiling.refresh("o", ns)
        clock.advance(1)
    assert set(scan_ceiling._counts) == {("o", "b"), ("o", "c")}  # the oldest went
