"""The typed-triple matcher and the graph arm's flat triple boost.

CH-free: the matcher against a stub client and the graph-arm SQL.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest


class _CH:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def query_all(self, sql: str, params: dict[str, Any] | None = None):
        self.calls.append((sql, params or {}))
        return [{"memory_key": "k1", "matches": 2}, {"memory_key": "k2", "matches": 2}]


@pytest.mark.asyncio
async def test_matcher_returns_keys_in_one_read() -> None:
    from server.memory.app.retrieval import fetch_triple_matched_memories

    ch = _CH()
    keys = await fetch_triple_matched_memories(
        ch,
        org="o",
        namespace="n",
        query_triples=[("alice", "works_at", "acme")],
    )
    assert keys == ["k1", "k2"] and len(ch.calls) == 1


@pytest.mark.asyncio
async def test_graph_arm_boosts_a_matched_key_flat() -> None:
    from server.memory.app.retrieval import vector_search
    from server.memory.domain.search_types import SearchQuery

    class _SQL:
        def __init__(self) -> None:
            self.sql: list[str] = []
            self.params: list[dict[str, Any]] = []

        async def query_all(self, sql, params=None):
            self.sql.append(sql)
            self.params.append(params or {})
            return []

    base = dict(
        org="o",
        namespace="n",
        agent="a",
        scope="private",
        embedding_model="fake",
        query_vec=[0.1] * 4,
        top_k=5,
        search_mode="graph",
        triple_matched_keys=["k1", "k2"],
    )
    ch = _SQL()
    await vector_search(SearchQuery(**base), ch=ch)
    main = [s for s in ch.sql if "FROM loom.memory_embeddings AS e" in s][0]
    assert "if(has({triple_keys:Array(String)}, memory_key)" in main


@pytest.mark.asyncio
async def test_matcher_statement_is_one_parseable_line() -> None:
    """A `-- comment` spliced into the one-line UNION would swallow the
    closing parenthesis; ClickHouse would answer "Unmatched parentheses" and
    the fail-open leg would return nothing on every graph-mode query."""
    from server.memory.app.retrieval import fetch_triple_matched_memories

    ch = _CH()
    await fetch_triple_matched_memories(
        ch,
        org="o",
        namespace="n",
        query_triples=[("alice", "works_at", "acme"), ("?", "lives_in", "paris")],
    )
    sql, _ = ch.calls[0]
    assert "--" not in sql
    assert sql.count("(") == sql.count(")")
    assert sql.count("SELECT tm.memory_key") == 2 and " UNION ALL " in sql
    assert sql.rstrip().endswith("LIMIT 200") or "LIMIT" in sql


class _SynonymLLM:
    """Counts the verb-synonym completions; `answer` None makes each fail."""

    def __init__(self, answer: str | None) -> None:
        self.answer = answer
        self.verbs: list[str] = []

    async def complete(self, system: str = "", user: str = "", **kw: Any) -> Any:
        self.verbs.append(user)
        if self.answer is None:
            raise RuntimeError("synonym call failed")
        return SimpleNamespace(text=self.answer)


_TWO_VERBS = [("alice", "works_at", "acme"), ("?", "lives_in", "paris")]


def _registered(monkeypatch: pytest.MonkeyPatch, verbs: dict[str, tuple[Any, ...]]) -> None:
    """Each namespace of `verbs` registers those relation verbs; any other none. A value
    that is an exception is raised by the namespace's snapshot read."""
    from server.identity.app import namespace_ontology
    from server.identity.domain import relation_map, relations

    async def load(org: str, ns: str) -> namespace_ontology.OntologySnapshot:
        defs = verbs.get(ns, ())
        if defs and isinstance(defs[0], Exception):
            raise defs[0]
        return namespace_ontology.OntologySnapshot(
            relations=relations.index(defs), relation_map=relation_map.build(defs)
        )

    monkeypatch.setattr(namespace_ontology, "load_snapshot", load)


async def _triple_matching_over_three_namespaces(
    monkeypatch: pytest.MonkeyPatch,
    llm: _SynonymLLM,
    triples: list[tuple[str, str, str]] = _TWO_VERBS,
    verbs: dict[str, tuple[Any, ...]] | None = None,
) -> tuple[_CH, list[int]]:
    """Run the graph stage's triple matching with `triples` and no request
    org bound, so the synonym cache is neither read nor stored. Each namespace registers
    the relation verbs `verbs` names for it (`_registered`), none by default."""
    import server.core.ch as ch_mod
    import server.llm.client as llm_client
    from server.memory.app import search_llm
    from server.memory.app.search.graph import _run_triple_matching

    _registered(monkeypatch, verbs or {})

    async def extracted(query: str, **kw: Any) -> list[tuple[str, str, str]]:
        return triples

    ch = _CH()
    counted: list[int] = []
    search_llm._VERB_SYNONYM_CACHE.clear()
    monkeypatch.setattr(search_llm, "extract_query_triples_llm", extracted)
    monkeypatch.setattr(llm_client, "get_llm_client", lambda: llm)
    monkeypatch.setattr(ch_mod, "get_client", lambda: ch)
    ctx = SimpleNamespace(
        input=SimpleNamespace(org="o", query="where does alice work", search_mode="graph"),
        llm_free=False,
        actual_work={},
        search_budget=SimpleNamespace(note_llm_call=counted.append),
        query_triples=[],
        namespaces=["n1", "n2", "n3"],
        triple_matched_by_ns={},
    )
    await _run_triple_matching(ctx)
    assert set(ctx.triple_matched_by_ns) == {"n1", "n2", "n3"}
    return ch, counted


@pytest.mark.asyncio
async def test_a_failing_synonym_call_runs_once_per_verb_not_per_namespace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from server.memory.domain.search_text import canonicalize_verb

    llm = _SynonymLLM(answer=None)
    ch, counted = await _triple_matching_over_three_namespaces(monkeypatch, llm)
    assert len(llm.verbs) == 2
    assert sum(counted) == 2
    assert len(ch.calls) == 3
    for _sql, params in ch.calls:
        assert params["rels0"] == [canonicalize_verb("works_at")]
        assert params["rels1"] == [canonicalize_verb("lives_in")]


@pytest.mark.asyncio
async def test_every_namespace_binds_the_one_expanded_relation_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _SynonymLLM(answer='["employed_at", "located_in"]')
    ch, counted = await _triple_matching_over_three_namespaces(monkeypatch, llm)
    assert len(llm.verbs) == 2 and sum(counted) == 2
    first = ch.calls[0][1]
    assert len(first["rels0"]) > 1 and len(first["rels1"]) > 1
    for _sql, params in ch.calls[1:]:
        assert params["rels0"] == first["rels0"] and params["rels1"] == first["rels1"]


@pytest.mark.asyncio
async def test_a_verb_shared_by_two_triples_is_expanded_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _SynonymLLM(answer='["employed_at"]')
    triples = [("alice", "works_at", "?"), ("bob", "works_at", "?")]
    ch, counted = await _triple_matching_over_three_namespaces(monkeypatch, llm, triples)
    assert len(llm.verbs) == 1 and sum(counted) == 1
    for _sql, params in ch.calls:
        assert params["rels0"] == params["rels1"] and len(params["rels0"]) > 1


@pytest.mark.asyncio
async def test_a_namespace_reads_a_registered_verbs_aliases_and_never_its_inverse(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from server.identity.domain.relations import RelationDef
    from server.observability import degradations

    # n1 registers `works_at` with an alias and an inverse; n2 registers nothing; n3's
    # ontology cannot be read, and its leg reads the verbs as sent, says so in `degraded`
    # and logs it.
    works = RelationDef("works_at", inverse="employs", aliases=("employed_by_company",))
    llm = _SynonymLLM(answer=None)
    verbs = {"n1": (works,), "n3": (RuntimeError("ontology down"),)}
    with degradations.unit(), caplog.at_level("WARNING", logger="server.memory.app.search.graph"):
        ch, _ = await _triple_matching_over_three_namespaces(monkeypatch, llm, verbs=verbs)
        notes = degradations.current()
    assert [n for n in notes if "ontology_unread" in n] == [
        "memory.search: ontology_unread (RuntimeError)"
    ]
    assert [r.getMessage() for r in caplog.records] == [
        "memory.search: ontology unread (RuntimeError); matching the verbs sent"
    ]
    by_ns = [params for _sql, params in ch.calls]
    assert sorted(by_ns[0]["rels0"]) == sorted(["work_at", "employ_by_company"])
    assert "employ" not in by_ns[0]["rels0"]
    assert by_ns[0]["rels1"] == ["live_in"]
    assert by_ns[1]["rels0"] == by_ns[2]["rels0"] == ["work_at"]


@pytest.mark.asyncio
async def test_matcher_binds_the_given_verb_sets_else_each_triples_own_verb() -> None:
    from server.memory.app.retrieval import fetch_triple_matched_memories

    triples = [("alice", "works_at", "acme"), ("?", "lives_in", "paris")]
    ch = _CH()
    await fetch_triple_matched_memories(ch, org="o", namespace="n", query_triples=triples)
    await fetch_triple_matched_memories(
        ch,
        org="o",
        namespace="n",
        query_triples=triples,
        verb_sets=[["works_at", "employed_at"], ["lives_in"]],
    )
    own, given = ch.calls[0][1], ch.calls[1][1]
    assert own["rels0"] == ["works_at"] and own["rels1"] == ["lives_in"]
    assert given["rels0"] == ["works_at", "employed_at"] and given["rels1"] == ["lives_in"]
