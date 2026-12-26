"""Location searches can leave unused indexed source out of the scan."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from server.code.app.search import search
from server.code.store.index.search import SearchMixin

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize(
    ("mode", "rerank", "compact_lexical", "compact_vector"),
    [
        ("preview", "none", False, True),
        ("paths", "none", True, True),
        ("preview", "", False, False),
        ("auto", "none", False, False),
    ],
)
async def test_location_scans_keep_the_inputs_of_every_active_ranker(
    mode, rerank, compact_lexical, compact_vector, monkeypatch
):
    row = dict(
        chunk_id="a",
        path="src/app.py",
        scope="app::write",
        kind="function",
        start_line=1,
        end_line=2,
        symbol_ids=[],
    )
    lex = AsyncMock(return_value=[dict(row, lex_score=4.0, content="def write(): pass")])
    vec = AsyncMock(return_value=[dict(row, distance=0.1)])
    repo = SimpleNamespace(
        code_corpus_stats=AsyncMock(return_value=({}, 100, 50.0)),
        lexical_search_chunks=lex,
        vector_search_chunks=vec,
        symbols_fuzzy=AsyncMock(return_value=[]),
        unit_signals=AsyncMock(return_value={}),
    )
    monkeypatch.setattr("server.code.app.search.preview._verify", AsyncMock(return_value=False))
    embedder = SimpleNamespace(model="local", embed=AsyncMock(return_value=[1.0, 0.0]))
    res = await search(
        repo,
        "o",
        "n",
        query="message dispatch",
        bodies=mode,
        rerank_endpoint=rerank,
        embedder=embedder,
        legs="hybrid",
        llm_legs="none",
    )
    assert lex.await_count == vec.await_count == 1
    assert lex.await_args.kwargs.get("locations_only", False) is compact_lexical
    assert vec.await_args.kwargs.get("locations_only", False) is compact_vector
    assert res.units[0].via == "both"
    if mode == "auto":
        assert res.units[0].body == "def write(): pass"
    else:
        assert res.units[0].body == ""


@pytest.mark.parametrize("leg", ["lexical", "vector"])
async def test_location_projection_changes_only_the_selected_columns(leg):
    client = SimpleNamespace(query_all=AsyncMock(return_value=[]))
    repo = SimpleNamespace(_ch=client)
    for compact in (False, True):
        if leg == "lexical":
            await SearchMixin.lexical_search_chunks(
                repo, "o", "n", "local", ["file"], [0.9], path_prefix="lib/", locations_only=compact
            )
        else:
            await SearchMixin.vector_search_chunks(
                repo, "o", "n", "local", [1.0, 0.0], path_prefix="lib/", locations_only=compact
            )
    full, lean = client.query_all.await_args_list
    assert full.args[1:] == lean.args[1:]
    assert full.kwargs == lean.kwargs
    assert "content" in full.args[0] and "content" not in lean.args[0]
    assert "symbol_ids" in lean.args[0] and "context_description" not in lean.args[0]
    assert full.args[0].split("FROM", 1)[1] == lean.args[0].split("FROM", 1)[1]
