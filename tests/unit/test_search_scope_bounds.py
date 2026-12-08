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
    entered = [asyncio.Event() for _ in range(3)]

    async def search(started: asyncio.Event) -> None:
        with tenant_slots.vector_scan("acme"):
            seen.append(tenant_slots._VECTOR_SCANS["acme"])
            started.set()
            await gate.wait()

    with tenant_slots.hold("acme"):
        siblings = [asyncio.create_task(search(e)) for e in entered]
        await asyncio.gather(*(e.wait() for e in entered))
        assert seen == [1, 1, 1] and tenant_slots._VECTOR_SCANS == {"acme": 1}
        gate.set()
        await asyncio.gather(*siblings)
        # between scans the request holds none
        assert tenant_slots._VECTOR_SCANS == {}
        with tenant_slots.vector_scan("acme"):  # a later scan takes it again
            assert tenant_slots._VECTOR_SCANS == {"acme": 1}
    assert tenant_slots._VECTOR_SCANS == {}


async def test_only_a_requests_first_scan_is_refused() -> None:
    """A search refused halfway would throw away the scans it ran: once admitted, a
    request's later scan takes the slot again over the cap."""
    release = asyncio.Event()
    entered = [asyncio.Event(), asyncio.Event()]
    with tenant_slots.hold("acme"):
        with tenant_slots.vector_scan("acme"):
            pass  # the request's first scan ran and gave the slot back
        holders = [asyncio.create_task(_request("acme", e, release)) for e in entered]
        await asyncio.gather(*(e.wait() for e in entered))
        with tenant_slots.vector_scan("acme"):
            assert tenant_slots._VECTOR_SCANS == {"acme": 3}
            with tenant_slots.hold("acme"):  # a new request's first scan is refused
                with pytest.raises(RateLimitedError), tenant_slots.vector_scan("acme"):
                    pass
    release.set()
    await asyncio.gather(*holders)
    assert tenant_slots._VECTOR_SCANS == {}


async def test_a_wide_search_keeps_its_place_between_read_windows() -> None:
    """`each` reads namespaces four at a time, and the request holds no slot between two
    windows: another request that takes the last slot there does not refuse the second
    window."""
    from server.core.vectors.private_first import each

    release = asyncio.Event()
    entered = [asyncio.Event(), asyncio.Event()]
    scanned: list[str] = []
    holder: list[asyncio.Task[None]] = []

    async def scan(ns: str) -> str:
        with tenant_slots.vector_scan("acme"):
            scanned.append(ns)
        if ns == "ns3":  # the first window's last read: fill the share before the next
            holder.extend(asyncio.create_task(_request("acme", e, release)) for e in entered)
            await asyncio.gather(*(e.wait() for e in entered))
            assert tenant_slots._VECTOR_SCANS == {"acme": 2}
        return ns

    with tenant_slots.hold("acme"):
        got = await each(scan)([f"ns{i}" for i in range(8)])
    assert got == scanned == [f"ns{i}" for i in range(8)]
    release.set()
    await asyncio.gather(*holder)
    assert tenant_slots._VECTOR_SCANS == {}


def test_no_scan_is_capped_at_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "memory_search_org_vector_slots", 0)
    for _ in range(3):
        with tenant_slots.hold("acme"), tenant_slots.vector_scan("acme"):
            with tenant_slots.hold("acme"), tenant_slots.vector_scan("acme"):
                assert tenant_slots._VECTOR_SCANS == {}


async def test_hold_gives_the_outer_request_its_scans_back() -> None:
    """A nested request (an assistant's tool call) counts its own scans, and the outer
    one's are back when it ends, in this context or another."""
    with tenant_slots.hold("acme"):
        outer = tenant_slots._REQUEST_SCANS.get()
        with tenant_slots.hold("acme"):
            assert tenant_slots._REQUEST_SCANS.get() is not outer
        assert tenant_slots._REQUEST_SCANS.get() is outer
        inner = tenant_slots.hold("acme")
        inner.__enter__()

        async def end_elsewhere() -> None:
            inner.__exit__(None, None, None)

        # ended in a task's copy of the context, as a streamed answer ends: no error (a
        # token reset would raise there)
        await asyncio.create_task(end_elsewhere())
    assert tenant_slots._REQUEST_SCANS.get() is None


async def test_a_nested_request_ended_elsewhere_leaves_the_outer_one_counting() -> None:
    """A streamed tool call ends its `hold` in another context, so this context still
    sees its ended counter: the scans here count on the outer request again."""
    with tenant_slots.hold("acme"):
        inner = tenant_slots.hold("acme")
        inner.__enter__()

        async def end_elsewhere() -> None:
            inner.__exit__(None, None, None)

        await asyncio.create_task(end_elsewhere())
        with tenant_slots.vector_scan("acme"):
            assert tenant_slots._VECTOR_SCANS == {"acme": 1}


def test_a_requests_scan_of_another_org_takes_that_orgs_slot() -> None:
    with tenant_slots.hold("acme"), tenant_slots.vector_scan("acme"):
        tenant_slots._VECTOR_SCANS["beta"] = 2  # beta's share is in use
        with pytest.raises(RateLimitedError), tenant_slots.vector_scan("beta"):
            pass
        assert tenant_slots._VECTOR_SCANS == {"acme": 1, "beta": 2}


def test_a_cap_change_mid_request_keeps_the_slot_until_its_last_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with tenant_slots.hold("acme"):
        first = tenant_slots.vector_scan("acme")
        first.__enter__()
        monkeypatch.setattr(settings, "memory_search_org_vector_slots", 0)
        with tenant_slots.vector_scan("acme"):
            monkeypatch.setattr(settings, "memory_search_org_vector_slots", 2)
            first.__exit__(None, None, None)
            assert tenant_slots._VECTOR_SCANS == {"acme": 1}  # the second still scans
        assert tenant_slots._VECTOR_SCANS == {}


def test_a_cap_raised_mid_request_does_not_refuse_its_next_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "memory_search_org_vector_slots", 0)
    with tenant_slots.hold("acme"):
        with tenant_slots.vector_scan("acme"):
            pass
        monkeypatch.setattr(settings, "memory_search_org_vector_slots", 1)
        tenant_slots._VECTOR_SCANS["acme"] = 1  # the org's share is in use
        tenant_slots.check_vector_scan("acme")
        with tenant_slots.vector_scan("acme"):
            assert tenant_slots._VECTOR_SCANS == {"acme": 2}


async def test_the_up_front_check_refuses_only_what_a_first_scan_would() -> None:
    tenant_slots._VECTOR_SCANS["acme"] = 2  # the org's share is in use
    tenant_slots.check_vector_scan("acme")  # a worker's search, outside any request
    with tenant_slots.hold("acme"):
        with pytest.raises(RateLimitedError):
            tenant_slots.check_vector_scan("acme")
        started, go_on = asyncio.Event(), asyncio.Event()

        async def deferred() -> None:
            started.set()
            await go_on.wait()
            tenant_slots.check_vector_scan("acme")  # after its request ended: a worker's

        task = asyncio.create_task(deferred())
        await started.wait()
        with tenant_slots.hold("acme"):  # a nested request ended in another context
            inner = tenant_slots.hold("acme")
            inner.__enter__()

            async def end_elsewhere() -> None:
                inner.__exit__(None, None, None)

            await asyncio.create_task(end_elsewhere())
            with pytest.raises(RateLimitedError):  # judged as the outer request
                tenant_slots.check_vector_scan("acme")
    go_on.set()
    await task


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


async def test_a_scan_a_request_task_runs_after_the_request_ended_is_not_capped() -> None:
    """A task the request started and did not join keeps its request's counter; once the
    request ended it scans as a worker does, neither refused nor counted."""
    started = asyncio.Event()
    go_on = asyncio.Event()
    seen: list[dict[str, int]] = []

    async def deferred() -> None:
        started.set()
        await go_on.wait()
        with tenant_slots.vector_scan("acme"):
            seen.append(dict(tenant_slots._VECTOR_SCANS))

    with tenant_slots.hold("acme"):
        task = asyncio.create_task(deferred())
        await started.wait()
    tenant_slots._VECTOR_SCANS["acme"] = 2  # the org's share is in use
    go_on.set()
    await task
    assert seen == [{"acme": 2}]


async def test_the_scan_cap_holds_with_the_in_flight_cap_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "tenant_max_concurrent_requests", 0)
    monkeypatch.setattr(settings, "memory_search_org_vector_slots", 1)
    release = asyncio.Event()
    entered = asyncio.Event()
    holder = asyncio.create_task(_request("acme", entered, release))
    await entered.wait()
    with tenant_slots.hold("acme"):
        with pytest.raises(RateLimitedError), tenant_slots.vector_scan("acme"):
            pass
    release.set()
    await holder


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
    """The search fakes, with the fake scan under the real `vector_search`, which takes
    the slot."""
    from server.memory.app import retrieval
    from server.memory.app.retrieval import search as retrieval_search

    state = install_search_fakes(monkeypatch)
    fake = retrieval.vector_search

    async def scan(q: Any, ch: Any) -> Any:
        state.slots_held.append(dict(tenant_slots._VECTOR_SCANS))
        return await fake(q)

    state.slots_held = []
    state.scan = scan
    state.search_module = retrieval_search
    monkeypatch.setattr(retrieval_search, "_vector_search", scan)
    monkeypatch.setattr(retrieval, "vector_search", retrieval_search.vector_search)
    return state


def _input(org: str = "o", query: str = "q") -> MemorySearchInput:
    return MemorySearchInput(
        org=org, namespace="ns", agent="a", query=query, namespace_scope="this", auto_touch=False
    )


async def _search(inp: MemorySearchInput) -> Any:
    from server.memory.app.search import handle_memory_search

    with tenant_slots.hold(inp.org):  # as the transport holds it around the op
        return await handle_memory_search(inp)


async def test_memory_search_scans_on_its_requests_slot(env: SimpleNamespace) -> None:
    await _search(_input())
    assert env.slots_held and all(h == {"o": 1} for h in env.slots_held)
    assert tenant_slots._VECTOR_SCANS == {}


async def test_a_searchs_sub_queries_are_not_refused_once_its_main_leg_ran(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from server.memory.app.search import handler

    subs = ["red plan price", "blue plan price"]
    enrichment = handler._resolve_query_enrichment

    async def with_sub_queries(*args: Any, **kwargs: Any) -> Any:
        obs_date, intent, parts = await enrichment(*args, **kwargs)
        return obs_date, intent, (*parts[:5], subs, parts[6])

    monkeypatch.setattr(handler, "_resolve_query_enrichment", with_sub_queries)
    texts: list[str] = []
    scan = env.scan

    async def other_requests_fill_the_share(q: Any, ch: Any) -> Any:
        texts.append(q.query_text)
        if len(texts) == 1:  # while the main leg runs, two other requests take the share
            tenant_slots._VECTOR_SCANS["o"] += 2
        return await scan(q, ch)

    monkeypatch.setattr(env.search_module, "_vector_search", other_requests_fill_the_share)
    await _search(_input())
    assert {t for t in texts if t in subs} == set(subs)
    # each sub-query scan took the slot again over the full share rather than answer 429
    sub_scans = [h for h, t in zip(env.slots_held, texts, strict=True) if t in subs]
    assert sub_scans and all(h == {"o": 3} for h in sub_scans)
    assert tenant_slots._VECTOR_SCANS == {"o": 2}  # the other requests' slots


async def test_memory_search_past_the_share_answers_429_before_any_model_call_or_scan(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from server.memory.app.search import handler

    enriched: list[str] = []
    enrichment = handler._resolve_query_enrichment

    async def model_calls(inp: Any, *args: Any, **kwargs: Any) -> Any:
        enriched.append(inp.org)  # query enrichment, then HyDE and the query embedding
        return await enrichment(inp, *args, **kwargs)

    monkeypatch.setattr(handler, "_resolve_query_enrichment", model_calls)
    monkeypatch.setitem(tenant_slots._VECTOR_SCANS, "o", 2)  # the org's share is in use
    with pytest.raises(RateLimitedError):
        await _search(_input())
    assert env.search_queries == [] and enriched == []  # refused before any model call
    assert tenant_slots._VECTOR_SCANS == {"o": 2}
    await _search(_input("another"))  # another org still searches
    assert env.search_queries


async def test_the_derived_probes_scan_on_the_requests_slot() -> None:
    """The current-state leg and the temporal-diff operand probe read memory vectors
    beside the legs; each takes the slot, and a refusal fails it open as any error."""
    from server.memory.app.retrieval import derived

    held: list[dict[str, int]] = []

    class _Ch:
        async def query_all(self, sql: str, params: dict[str, Any]) -> list[Any]:
            held.append(dict(tenant_slots._VECTOR_SCANS))
            return []

    common = {"org": "o", "namespace": "n", "agent": "a", "user_id": None}
    with tenant_slots.hold("o"):
        await derived.fetch_current_state_observation(
            _Ch(), **common, query_vec=[0.1], embedding_model="m", entity_filter=["x"]
        )
        await derived._resolve_operand_event_date(
            _Ch(), **common, operand_vec=[0.1], embedding_model="m"
        )
    assert held == [{"o": 1}, {"o": 1}]
    tenant_slots._VECTOR_SCANS["o"] = 2  # the org's share is in use
    degradations.begin()
    with tenant_slots.hold("o"):
        assert (
            await derived._resolve_operand_event_date(
                _Ch(), **common, operand_vec=[0.1], embedding_model="m"
            )
            is None
        )
    with tenant_slots.hold("o"):
        assert (
            await derived.fetch_current_state_observation(
                _Ch(), **common, query_vec=[0.1], embedding_model="m", entity_filter=["x"]
            )
            == []
        )
    assert len(held) == 2  # neither refused probe sent its statement
    dropped = " ".join(degradations.current())
    assert "temporal_diff_dropped" in dropped and "current_state_leg_dropped" in dropped


def _search_query() -> Any:
    from server.memory.domain.search_types import SearchQuery

    return SearchQuery(
        org="o",
        namespace="n",
        scope="shared",
        agent="a",
        embedding_model="m",
        query_vec=[0.1],
        top_k=5,
    )


async def test_the_dashboards_trace_scans_on_the_requests_slot() -> None:
    from server.memory.app.retrieval import search as retrieval_search

    held: list[dict[str, int]] = []

    class _Ch:
        async def query_all(self, sql: str, params: dict[str, Any]) -> list[Any]:
            held.append(dict(tenant_slots._VECTOR_SCANS))
            return []

    q = _search_query()
    with tenant_slots.hold("o"):
        assert await retrieval_search.vector_search_trace(q, ch=_Ch()) == []
    assert held == [{"o": 1}]


async def test_a_writes_read_of_the_rows_it_may_restate_is_not_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`memory.set_from_messages` reads the stored rows nearest each fact to drop what is
    already stored and find what a forget names; a refusal there would store a duplicate,
    so the read runs outside the count, as a write's conflict check does."""
    from server.memory.app import handlers
    from server.memory.app.retrieval import search as retrieval_search
    from server.memory.store import Identity

    held: list[dict[str, int]] = []

    async def scan(q: Any, ch: Any) -> list[Any]:
        held.append(dict(tenant_slots._VECTOR_SCANS))
        return []

    monkeypatch.setattr(retrieval_search, "_vector_search", scan)
    monkeypatch.setattr(handlers, "get_embedder", lambda: SimpleNamespace(model_name="m"))
    tenant_slots._VECTOR_SCANS["o"] = 2  # the org's share is in use
    identity = Identity(org="o", namespace="n", agent="a")
    with tenant_slots.hold("o"):
        assert await handlers.nearest_existing_rows(identity, "x", 5, query_vec=[0.1]) == []
        # and the request's own count is back after it
        with pytest.raises(RateLimitedError):
            await retrieval_search.vector_search(SimpleNamespace(org="o"))  # type: ignore[arg-type]
    assert held == [{"o": 2}]


async def test_a_failing_fact_leg_stops_the_legs_beside_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fact leg fails: the chunk, lexical and record legs beside it are cancelled
    before the slot goes back, so no scan runs on uncounted."""
    from server.memory.app.retrieval import search as retrieval_search
    from server.memory.domain.search_types import SearchQuery

    stopped = asyncio.Event()

    async def chunks(*args: Any) -> list[Any]:
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
        return []

    async def failing() -> list[Any]:
        await asyncio.sleep(0)
        raise RuntimeError("fact leg failed")

    q = SearchQuery(
        org="o",
        namespace="n",
        agent="a",
        scope="private",
        embedding_model="m",
        query_vec=[0.1],
        top_k=5,
        search_mode="semantic",
        execution_planes=("fact", "chunk"),
    )
    monkeypatch.setattr(retrieval_search, "_search_memory_chunks", chunks)
    with pytest.raises(RuntimeError, match="fact leg failed"):
        await retrieval_search._gather_legs(None, q, {}, failing())  # type: ignore[arg-type]
    assert stopped.is_set()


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


async def test_a_namespace_at_the_ceiling_is_not_flagged(counts: dict[str, Any]) -> None:
    counts["rows"] = 1000  # at the ceiling, not past it, as namespace.audit counts it
    scan_ceiling.flag_write("o", "n")
    await _refreshed()
    scan_ceiling.flag_write("o", "n")
    assert counts["calls"] == 1 and not _flagged()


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
async def test_the_count_is_every_vector_row_of_the_namespaces_larger_scope() -> None:
    from server.memory.store.embeddings import namespace_vector_rows

    ch = _Recorder()
    await namespace_vector_rows("o", "n", ch=ch)
    assert "FINAL" not in ch.sql
    rows = [
        ("o", "n", "a", 1, "NULL", "m", 3072, "private"),
        # The scan reads all four under FINAL and filters after it: a version not merged
        # away yet, a tombstone, a re-embed's old model and a row with no vector yet.
        ("o", "n", "a", 2, "NULL", "m", 3072, "private"),
        ("o", "n", "b", 1, "now()", "m", 3072, "private"),
        ("o", "n", "a", 1, "NULL", "old", 3072, "private"),
        ("o", "n", "c", 1, "NULL", "m", 0, "private"),
        # the other scope: a statement reads one scope, so the larger one is counted
        ("o", "n", "s", 1, "NULL", "m", 3072, "shared"),
        ("o", "n", "t", 1, "NULL", "m", 3072, "shared"),
        ("o", "other", "a", 1, "NULL", "m", 3072, "private"),
        ("x", "n", "a", 1, "NULL", "m", 3072, "private"),
    ]
    inserts = [
        "INSERT INTO loom.memory_embeddings (org, namespace, memory_key, version, "
        "tombstoned_at, embedding_model, embedding_dim, scope, embedding, "
        f"memory_key_embedding) SELECT '{o}', '{n}', '{k}', {v}, {t}, '{m}', {d}, '{sc}', "
        "arrayWithConstant(3072, 0.5), arrayWithConstant(3072, 0.5)"
        for o, n, k, v, t, m, d, sc in rows
    ]
    # no merge may fold the two versions into one before the count
    setup = [*EMBEDDINGS, "SYSTEM STOP MERGES loom.memory_embeddings", *inserts]
    out = run(setup, ch.sql, ch.params)
    assert [int(r["vector_rows"]) for r in out] == [5]
    empty = run(setup, ch.sql, {**ch.params, "ns": "none"})
    assert [int(r["vector_rows"]) for r in empty] == [0]


async def test_the_kept_counts_are_bounded(
    counts: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = counts["clock"]
    monkeypatch.setattr(scan_ceiling, "_MAX_ENTRIES", 2)
    for ns in ("a", "b", "c"):
        await scan_ceiling.refresh("o", ns)
        clock.advance(1)
    assert set(scan_ceiling._counts) == {("o", "b"), ("o", "c")}  # the oldest went
    clock.advance(1)
    await scan_ceiling.refresh("o", "c")  # a kept namespace counted again evicts none
    assert set(scan_ceiling._counts) == {("o", "b"), ("o", "c")}
    clock.advance(1)
    await scan_ceiling.refresh("o", "b")  # b is now the newer count, kept first in order
    await scan_ceiling.refresh("o", "d")
    assert set(scan_ceiling._counts) == {("o", "b"), ("o", "d")}  # the oldest count went


async def test_the_counts_running_at_once_are_bounded(
    counts: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(scan_ceiling, "_MAX_REFRESHING", 2)
    for ns in ("a", "b", "c"):
        scan_ceiling.flag_write("o", ns)
    # the third write found two counts running and sent none
    assert set(scan_ceiling._refreshing) == {("o", "a"), ("o", "b")}
    await _refreshed()
    scan_ceiling.flag_write("o", "c")  # a later write counts it
    await _refreshed()
    assert counts["calls"] == 3 and ("o", "c") in scan_ceiling._counts
