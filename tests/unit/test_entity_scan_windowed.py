"""The entity extractor's candidate read is a queue — fresh
keys (memories created in the last `recent_seconds`) on every pass, backlog
keys from one slice of the walk over every memory when the queue runs dry, and
one phase-two read (type + value under FINAL with the sort key in PREWHERE,
emptiness re-checked) for exactly the keys the pass works on."""

from __future__ import annotations

import json
from typing import Any

import pytest

from server.memory import store as memory_repo
from server.memory.domain.repair_walk import KeySlice
from server.memory.workers import entity_extractor as w
from server.settings import settings
from tests.unit.supervisor_fake import Passes


def _key(i: int, ns: str = "n") -> dict[str, Any]:
    return {
        "org": "o",
        "namespace": ns,
        "agent": "a",
        "user_id": "u",
        "session_id": "s",
        "memory_key": f"k{i}",
        "label_set_id": 0,
        "reach_removed": [],
    }


class _CH:
    def __init__(self, answers: list[list[dict[str, Any]]]) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._answers = list(answers)

    async def query_all(self, sql: str, params: dict[str, Any] | None = None) -> list[dict]:
        self.calls.append((sql, dict(params or {})))
        return self._answers.pop(0) if self._answers else []


@pytest.mark.asyncio
async def test_phase_one_has_no_value_and_phase_two_reads_by_key_under_prewhere() -> None:
    ch = _CH([[_key(1)], [{**_key(1), "memory_type": "semantic", "value": "v", "created_at": 1}]])
    rows = await memory_repo.find_unentitied_memories(
        batch_size=50, ch=ch, exclude_orgs=frozenset()
    )
    p1, p1_params = ch.calls[0]
    assert "value" not in p1.split("FROM", 1)[0] and "FINAL" not in p1
    assert "HAVING argMax(empty(m.entities), version) = 1" in p1
    assert p1_params["lim"] == 50 and "since_s" not in p1_params
    p2, p2_params = ch.calls[1]
    assert "FROM loom.memory FINAL" in p2
    assert "PREWHERE (org, namespace, agent, user_id, session_id, memory_key)" in p2
    assert "empty(entities)" in p2.split("WHERE", 1)[1]
    assert p2_params["keys"] == [("o", "n", "a", "u", "s", "k1")]
    assert rows == [{**_key(1), "memory_type": "semantic", "value": "v"}]


@pytest.mark.asyncio
async def test_window_narrows_phase_one_and_no_keys_means_no_phase_two() -> None:
    ch = _CH([[]])
    assert (
        await memory_repo.find_unentitied_keys(
            batch_size=10, since_seconds=7200, ch=ch, exclude_orgs=frozenset()
        )
        == []
    )
    sql, params = ch.calls[0]
    assert "m.created_at > now() - toIntervalSecond({since_s:UInt32})" in sql
    assert params["since_s"] == 7200
    assert await memory_repo.read_unentitied_rows([], ch=ch) == []
    assert len(ch.calls) == 1


class _Repo:
    """Fake repo: the windowed one-shot read answers with fresh rows; the walk sees one
    org whose slices are `slices` (a list of key lists, a slice each step), and the
    slice read answers the slice's keys; phase two answers a value per key."""

    def __init__(self, fresh: list[dict[str, Any]], slices: list[list[dict[str, Any]]]) -> None:
        self.fresh, self.slices = fresh, slices
        self.key_calls: list[dict[str, Any]] = []
        self.row_calls: list[list[dict[str, Any]]] = []
        self.ends: list[Any] = []

    async def find_unentitied_memories(self, **kw: Any) -> list[dict[str, Any]]:
        self.key_calls.append(kw)
        assert kw.get("since_seconds"), "the one-shot read runs only over the window"
        return [{**k, "memory_type": "semantic", "value": "v"} for k in self.fresh]

    async def find_unentitied_keys(self, **kw: Any) -> list[dict[str, Any]]:
        self.key_calls.append(kw)
        assert kw["key_slice"] is not None, "a backlog read without a slice reads every key"
        return list(self.slices[len(self.ends) - 1])

    async def read_unentitied_rows(
        self, keys: list[dict[str, Any]], **kw: Any
    ) -> list[dict[str, Any]]:
        self.row_calls.append(list(keys))
        return [{**k, "memory_type": "semantic", "value": "v"} for k in keys]

    async def next_memory_org(self, after: str, **kw: Any) -> str | None:
        return "o" if after < "o" else None

    async def slice_end(self, org: str, after: Any, **kw: Any) -> Any:
        """Each slice ends at a key named after its index; the last runs to the org's end."""
        self.ends.append(after)
        i = len(self.ends)
        return None if i >= len(self.slices) else ("n", "a", "u", "s", f"end{i}")


def _patch(monkeypatch: pytest.MonkeyPatch, repo: _Repo) -> None:
    import server.memory.store as memory_repo

    names = (
        "find_unentitied_memories",
        "find_unentitied_keys",
        "read_unentitied_rows",
        "next_memory_org",
        "slice_end",
    )
    for name in names:
        monkeypatch.setattr(memory_repo, name, getattr(repo, name))
    monkeypatch.setattr(settings, "entity_extract_recent_seconds", 7200)


@pytest.mark.asyncio
async def test_a_pass_reads_fresh_rows_then_queues_one_slice_and_later_passes_drain_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _Repo(fresh=[_key(0, "fresh")], slices=[[_key(i) for i in range(1, 6)], [_key(9)]])
    _patch(monkeypatch, repo)
    monkeypatch.setattr(settings, "entity_extract_pass_rows", 3)
    cfg = w.EntityExtractorConfig()
    passes = Passes("entity_extractor")

    rows = await passes.run(lambda: w._next_candidates(cfg, []))
    # pass 1: the window, then one slice of the walk fills the queue
    assert [k.get("since_seconds") for k in repo.key_calls] == [7200, None]
    assert repo.key_calls[1]["key_slice"] == KeySlice("o", None, ("n", "a", "u", "s", "end1"))
    assert [r["memory_key"] for r in rows] == ["k0", "k1", "k2"]
    assert len(w._backlog_keys) == 3
    assert passes.stored == []  # the walk moves past the slice once the queue drains

    rows = await passes.run(lambda: w._next_candidates(cfg, []))
    # pass 2: the window only; the queue supplies the rest, the fresh key is not taken twice
    assert [k.get("since_seconds") for k in repo.key_calls[2:]] == [7200]
    assert [r["memory_key"] for r in rows] == ["k0", "k3", "k4"]
    assert repo.row_calls[-1] == [_key(3), _key(4)]  # phase two only for the backlog keys

    await passes.run(lambda: w._next_candidates(cfg, []))
    await passes.run(lambda: w._next_candidates(cfg, []))
    # the queue ran dry: the walk moved past the first slice and read the next
    assert repo.ends == [None, ("n", "a", "u", "s", "end1")]
    assert repo.key_calls[-1]["key_slice"].after == ("n", "a", "u", "s", "end1")
    assert json.loads(passes.stored[0])[1:4] == ["o", "n", "a"]


@pytest.mark.asyncio
async def test_an_empty_slice_moves_the_walk_and_reads_nothing_else(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _Repo(fresh=[], slices=[[], [_key(1)]])
    _patch(monkeypatch, repo)
    monkeypatch.setattr(settings, "entity_extract_pass_rows", 2)
    passes = Passes("entity_extractor")
    assert await passes.run(lambda: w._next_candidates(w.EntityExtractorConfig(), [])) == []
    assert len(passes.stored) == 1 and len(repo.ends) == 1
    rows = await passes.run(lambda: w._next_candidates(w.EntityExtractorConfig(), []))
    assert [r["memory_key"] for r in rows] == ["k1"]
    assert repo.ends == [None, ("n", "a", "u", "s", "end1")]


async def _passes_failing(
    monkeypatch: pytest.MonkeyPatch,
    repo: _Repo,
    fails: Any,
    passes: int,
    window: int = 0,
    *,
    unparseable: bool = False,
) -> list[Any]:
    """`passes` entity passes over `repo`, where the model call raises for a value that
    `fails(value, attempt)` names (a slice key's value is its key, a fresh row's is "v"), or
    answers a reply that does not parse when `unparseable`; the slice each backlog read
    took."""
    import server.memory.store as memory_repo

    _patch(monkeypatch, repo)
    monkeypatch.setattr(settings, "entity_extract_recent_seconds", window)
    attempts: dict[str, int] = {}

    async def rows(keys: list[dict[str, Any]], **kw: Any) -> list[dict[str, Any]]:
        row = {"memory_type": "semantic", "version": 1, "content_sha256": ""}
        return [{**k, **row, "value": k["memory_key"]} for k in keys]

    async def extract(value: str) -> w.Named | None:
        attempts[value] = attempts.get(value, 0) + 1
        if fails(value, attempts[value]):
            if unparseable:
                return None
            raise RuntimeError("provider unavailable")
        return w.Named(["entity"], {})

    async def apply(items: Any, **kw: Any) -> dict[str, int]:
        return {}

    async def under_cap(pairs: Any) -> dict[Any, bool]:
        return dict.fromkeys(pairs, False)

    monkeypatch.setattr(memory_repo, "read_unentitied_rows", rows)
    monkeypatch.setattr(memory_repo, "apply_entities_batch", apply)
    monkeypatch.setattr(w, "_extract", extract)
    monkeypatch.setattr(w, "namespaces_over_cap", under_cap)
    monkeypatch.setattr(w, "emit_split_cost_events", lambda *a, **kw: None)
    monkeypatch.setattr(w, "_heal_due", lambda: False)
    monkeypatch.setattr(settings, "entity_extract_pass_rows", 2)
    supervised = Passes("entity_extractor")
    for _ in range(passes):
        await supervised.run(lambda: w.run_pass(w.EntityExtractorConfig()))
    return [k["key_slice"] for k in repo.key_calls if "key_slice" in k]


@pytest.mark.asyncio
@pytest.mark.parametrize("unparseable", [False, True])
async def test_a_key_left_for_another_attempt_has_its_slice_read_again(
    monkeypatch: pytest.MonkeyPatch, unparseable: bool
) -> None:
    # a streak an earlier test left for k1, or a lower cap, would stamp it on the first reply
    monkeypatch.setattr(settings, "memory_entity_extract_parse_fail_max", 3)
    monkeypatch.setattr(w, "_parse_fail_streaks", {})
    repo = _Repo(fresh=[], slices=[[_key(1), _key(2)], [_key(9)]])
    read = await _passes_failing(
        monkeypatch, repo, lambda key, n: key == "k1" and n == 1, 3, unparseable=unparseable
    )
    first, second = KeySlice("o", None, ("n", "a", "u", "s", "end1")), repo.ends[-1]
    # pass 1 reads the slice and k1 fails; pass 2 reads it again; pass 3 moves on
    assert read == [first, first, KeySlice("o", second, None)]


@pytest.mark.asyncio
async def test_a_fresh_row_that_keeps_failing_leaves_the_walk_to_move_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _Repo(fresh=[_key(0, "fresh")], slices=[[_key(1)], [_key(9)]])
    read = await _passes_failing(monkeypatch, repo, lambda value, n: value == "v", 2, 7200)
    # k1 was written in pass 1: pass 2 moves on, though the fresh k0 failed in both
    first = KeySlice("o", None, ("n", "a", "u", "s", "end1"))
    assert read == [first, KeySlice("o", first.upto, None)]


@pytest.mark.asyncio
async def test_a_key_that_keeps_failing_holds_its_slice_for_the_parse_fail_max_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "memory_entity_extract_parse_fail_max", 3)
    repo = _Repo(fresh=[], slices=[[_key(1)], [_key(9)]])
    read = await _passes_failing(monkeypatch, repo, lambda key, n: key == "k1", 4)
    first = KeySlice("o", None, ("n", "a", "u", "s", "end1"))
    assert read == [first] * 3 + [KeySlice("o", first.upto, None)]


@pytest.mark.asyncio
async def test_a_zero_window_turns_the_windowed_read_off_and_leaves_the_walk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _Repo(fresh=[_key(0, "fresh")], slices=[[_key(1)]])
    _patch(monkeypatch, repo)
    monkeypatch.setattr(settings, "entity_extract_recent_seconds", 0)
    rows = await w._next_candidates(w.EntityExtractorConfig(), [])
    assert [k.get("key_slice") is not None for k in repo.key_calls] == [True]
    assert [r["memory_key"] for r in rows] == ["k1"]


@pytest.mark.asyncio
async def test_a_switched_off_org_is_passed_over_by_the_entity_walk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from server.llm import customer

    repo = _Repo(fresh=[], slices=[[_key(1)]])
    _patch(monkeypatch, repo)

    async def off() -> frozenset[str]:
        return frozenset({"o"})

    monkeypatch.setattr(customer, "switched_off_orgs", off)
    monkeypatch.setattr(settings, "entity_extract_pass_rows", 2)
    passes = Passes("entity_extractor")
    assert await passes.run(lambda: w._next_candidates(w.EntityExtractorConfig(), [])) == []
    assert repo.ends == [] and all(k.get("key_slice") is None for k in repo.key_calls)
    assert len(passes.stored[-1].split(",")) == 1  # past "o", and no org follows: ended


@pytest.mark.asyncio
async def test_fresh_rows_the_authority_no_longer_serves_leave_their_slots_to_the_backlog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under Postgres a fresh row ClickHouse still shows but the authority does not (a
    parked delivery) takes no slot: the backlog fills the batch."""
    import server.memory.store as memory_repo

    stale = [_key(i, "stale") for i in range(3)]
    repo = _Repo(fresh=stale, slices=[[_key(i) for i in range(3, 6)]])
    _patch(monkeypatch, repo)

    async def served_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [r for r in rows if r["namespace"] != "stale"]

    monkeypatch.setattr(memory_repo, "served_rows", served_rows)
    monkeypatch.setattr(settings, "entity_extract_pass_rows", 3)
    rows = await w._next_candidates(w.EntityExtractorConfig(), [])
    assert [r["memory_key"] for r in rows] == ["k3", "k4", "k5"]


def test_run_pass_draws_its_rows_from_the_queue() -> None:
    src = open(w.__file__).read()
    assert "await _next_candidates(cfg, refused)" in src
    assert "find_unentitied_memories(" not in src.split("async def run_pass", 1)[1]
    # the fresh read stays on the one-shot function so a fake of it still drives run_pass
    assert "memory_repo.find_unentitied_memories(" in src.split("async def _next_candidates", 1)[1]
