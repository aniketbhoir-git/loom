"""A graph expansion reads which of its namespaces are read under the support test once
(`graph_support.applying`) and passes the answer to every namespace's neighbour search,
which tests the same scope. The answer is the request's alone: the next search reads
again, so it follows a format another writer recorded since."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from server.memory.api.models_search import MemorySearchInput
from server.memory.app import graph_support
from server.memory.app.search import graph

_NAMESPACES = [f"ns-{i:02d}" for i in range(32)]
_KEYED = frozenset(_NAMESPACES[::2])


class _Edges:
    """A client that holds no edge and records the namespaces each hop tests."""

    def __init__(self) -> None:
        self.tested: list[list[str]] = []

    async def query_all(self, sql: str, params: Any = None, **_: Any) -> list[dict[str, Any]]:
        if "ns_scope" in (params or {}) and "seeds" in params and "exclude" in params:
            self.tested.append(list(params.get("tested") or []))
        return []

    async def query_one(self, sql: str, params: Any = None, **_: Any) -> None:
        return None


def _ctx() -> Any:
    return SimpleNamespace(
        input=MemorySearchInput(org="o", namespace=_NAMESPACES[0], query="q", search_mode="graph"),
        actual_work={},
        effective_entity_filter=["alice"],
        entity_filter_by_ns={},
        identity_by_ns={},
        namespaces=list(_NAMESPACES),
        query_anchor_iso=None,
        obs_date=None,
        graph_paths_by_ns={},
        graph_expanded_by_ns={},
    )


async def test_an_expansion_asks_each_namespaces_support_once_and_the_next_asks_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fails when every namespace's neighbour search asks about every namespace of the
    # scope again (32 searches of 32 namespaces: 1,024 answers, each up to two reads),
    # or when an expansion reuses the one before's answer.
    asked: list[str] = []

    async def applies(org: str, namespace: str) -> bool:
        asked.append(namespace)
        return namespace in _KEYED

    ch = _Edges()
    monkeypatch.setattr(graph_support, "applies", applies)
    monkeypatch.setattr(graph, "get_client", lambda: ch)
    monkeypatch.setattr("server.core.ch.get_client", lambda: ch)

    await graph._run_graph_expansion(_ctx())
    assert sorted(asked) == _NAMESPACES
    # Every search tested the same scope, by the one answer.
    assert len(ch.tested) == len(_NAMESPACES)
    assert all(tested == sorted(_KEYED) for tested in ch.tested)

    await graph._run_graph_expansion(_ctx())
    assert sorted(asked) == sorted(_NAMESPACES * 2)


async def test_an_expansion_whose_support_cannot_be_read_expands_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fails when a refused read of a namespace's format fails the search, or when the
    # walk runs without the support test: the graph leg is additive.
    async def applies(org: str, namespace: str) -> bool:
        raise RuntimeError("refused")

    ch = _Edges()
    monkeypatch.setattr(graph_support, "applies", applies)
    monkeypatch.setattr(graph, "get_client", lambda: ch)
    monkeypatch.setattr("server.core.ch.get_client", lambda: ch)
    ctx = _ctx()
    await graph._run_graph_expansion(ctx)
    assert ctx.graph_expanded_by_ns == {ns: [] for ns in _NAMESPACES}
    assert ch.tested == []


async def test_applying_names_the_namespaces_the_support_test_holds_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[str] = []

    async def applies(org: str, namespace: str) -> bool:
        asked.append(namespace)
        return namespace == "keyed"

    monkeypatch.setattr(graph_support, "applies", applies)
    assert await graph_support.applying("o", ["plain", "keyed", "keyed"]) == {"keyed"}
    assert sorted(asked) == ["keyed", "plain"]
    assert await graph_support.applying("o", []) == frozenset()
