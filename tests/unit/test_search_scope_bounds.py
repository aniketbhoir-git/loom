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


async def _hold_until(org: str, entered: asyncio.Event, release: asyncio.Event) -> None:
    with tenant_slots.vector_scan(org):
        entered.set()
        await release.wait()


async def test_admits_the_share_and_refuses_one_more_with_429() -> None:
    release = asyncio.Event()
    entered = [asyncio.Event(), asyncio.Event()]
    holders = [asyncio.create_task(_hold_until("acme", e, release)) for e in entered]
    await asyncio.gather(*(e.wait() for e in entered))
    with pytest.raises(RateLimitedError) as caught:
        with tenant_slots.vector_scan("acme"):
            pass
    assert caught.value.status_code == 429 and caught.value.code == "RATE_LIMITED"
    assert caught.value.extra["retry_after_s"] == 1
    with tenant_slots.vector_scan("other"):  # another org has its own share
        assert tenant_slots._VECTOR_SCANS == {"acme": 2, "other": 1}
    release.set()
    await asyncio.gather(*holders)
    assert tenant_slots._VECTOR_SCANS == {}


async def test_a_request_takes_one_slot_however_often_it_reenters_the_search() -> None:
    with tenant_slots.vector_scan("acme"):
        # a re-entered pass and a child task of the request run on its slot
        with tenant_slots.vector_scan("acme"):
            assert tenant_slots._VECTOR_SCANS == {"acme": 1}

        async def child() -> int:
            with tenant_slots.vector_scan("acme"):
                return tenant_slots._VECTOR_SCANS["acme"]

        assert await asyncio.gather(child(), child()) == [1, 1]
    assert tenant_slots._VECTOR_SCANS == {}


def test_a_failing_search_releases_its_slot() -> None:
    for _ in range(3):
        with pytest.raises(ValueError), tenant_slots.vector_scan("acme"):
            raise ValueError("leg failed")
    assert tenant_slots._VECTOR_SCANS == {}
    with tenant_slots.vector_scan("acme"):  # and the request's mark is gone with it
        assert tenant_slots._VECTOR_SCANS == {"acme": 1}


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    return install_search_fakes(monkeypatch)


def _input(org: str = "o") -> MemorySearchInput:
    return MemorySearchInput(
        org=org, namespace="ns", agent="a", query="q", namespace_scope="this", auto_touch=False
    )


async def test_memory_search_holds_the_slot_while_its_vector_legs_scan(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from server.memory.app import retrieval
    from server.memory.app.search import handle_memory_search

    held: list[dict[str, int]] = []
    scan = retrieval.vector_search

    async def recording(q: Any, *, ch: Any = None) -> Any:
        held.append(dict(tenant_slots._VECTOR_SCANS))
        return await scan(q, ch=ch)

    monkeypatch.setattr(retrieval, "vector_search", recording)
    await handle_memory_search(_input())
    assert held and all(h == {"o": 1} for h in held)
    assert tenant_slots._VECTOR_SCANS == {}


async def test_memory_search_past_the_share_answers_429_before_any_vector_leg(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from server.memory.app.search import handle_memory_search

    monkeypatch.setitem(tenant_slots._VECTOR_SCANS, "o", 2)  # the org's share is in use
    with pytest.raises(RateLimitedError):
        await handle_memory_search(_input())
    assert env.search_queries == []
    assert tenant_slots._VECTOR_SCANS == {"o": 2}
    await handle_memory_search(_input("another"))  # another org still searches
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

    monkeypatch.setattr(scan_ceiling, "namespace_vector_rows", count)
    monkeypatch.setattr(settings, "namespace_scan_ceiling_rows", 1000)
    monkeypatch.setattr(settings, "namespace_scan_size_ttl_s", 300)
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
    clock = [0.0]
    counts["rows"] = 1001
    scan_ceiling.flag_write("o", "n", clock=lambda: clock[0])
    # nothing kept yet: the count starts beside the answer, which says nothing
    assert not _flagged() and set(scan_ceiling._refreshing) == {("o", "n")}
    await _refreshed()
    scan_ceiling.flag_write("o", "n", clock=lambda: clock[0])
    assert _flagged() and counts["calls"] == 1 and not scan_ceiling._refreshing
    assert "past 1000 rows" in degradations.current()[0]
    assert "1001" not in degradations.current()[0]  # the reason names no count

    degradations.begin()
    scan_ceiling.flag_write("o", "other", clock=lambda: clock[0])  # each namespace its own
    assert not _flagged()


async def test_the_count_is_kept_for_its_ttl_then_counted_again(counts: dict[str, Any]) -> None:
    clock = [0.0]
    counts["rows"] = 5000
    scan_ceiling.flag_write("o", "n", clock=lambda: clock[0])
    await _refreshed()
    clock[0] = 299.0
    scan_ceiling.flag_write("o", "n", clock=lambda: clock[0])
    assert counts["calls"] == 1
    clock[0] = 300.0
    counts["rows"] = 10  # the namespace shrank
    degradations.begin()
    scan_ceiling.flag_write("o", "n", clock=lambda: clock[0])
    scan_ceiling.flag_write("o", "n", clock=lambda: clock[0])  # one refresh at a time
    assert _flagged()  # judged on the kept count until the new one lands
    await _refreshed()
    assert counts["calls"] == 2
    degradations.begin()
    scan_ceiling.flag_write("o", "n", clock=lambda: clock[0])
    assert not _flagged()


async def test_a_failed_count_keeps_the_old_one_and_is_retried(counts: dict[str, Any]) -> None:
    clock = [0.0]
    counts["rows"] = 5000
    scan_ceiling.flag_write("o", "n", clock=lambda: clock[0])
    await _refreshed()
    clock[0] = 400.0
    counts["fail"] = True
    scan_ceiling.flag_write("o", "n", clock=lambda: clock[0])
    await _refreshed()
    degradations.begin()
    scan_ceiling.flag_write("o", "n", clock=lambda: clock[0])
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
