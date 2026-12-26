"""knowledge.search's ranked lexical leg against the single statement it replaces, on a
live ClickHouse: the leg ranks over the text columns and reads rows at the page's keys
(`server.knowledge.app.lexical_leg`), and its pages equal the ones a statement ordered
by `(BM25 DESC, distance ASC)` returns (`tests/integration/lexical_reference.py`).
Skips without LOOM_CH_HOST; the one case through the wire also needs LOOM_BASE_URL."""

from __future__ import annotations

import math
import os
import secrets
from collections import Counter
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.integration import _copy_vectors, lexical_reference
from tests.integration._resources import past_rate_limit, unique_org

pytestmark = pytest.mark.oldest_clickhouse

ROOT = Path(__file__).resolve().parents[2]
NS = "docs"
DIM = 3072
# Chunks of the namespace `test_the_ranking_reads_no_vector_column` measures.
MEASURED_CHUNKS = 4096
# Pages of `docs/` the real-text case chunks, and the chunks it keeps of them.
REAL_PAGES, REAL_CHUNKS = 40, 1500
# The table of the chunks' copy rows, as the query log names it.
COPY = "loom.chunk_ivf"


@pytest.fixture
async def ch() -> AsyncIterator[Any]:
    os.environ.get("LOOM_CH_HOST") or pytest.skip("LOOM_CH_HOST not set")
    from server.core.ch import CHClient

    client = CHClient()
    await client.connect()
    yield client
    await client.disconnect()


@pytest.fixture
def exact_group_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """The statement that orders a tie group runs as a plain scan, as on a deployment
    with the compact-code read off: its order is exact, so a page has one right answer
    whatever the group's size."""
    from server.settings import settings

    monkeypatch.setattr(settings, "vector_search_quantized_codes", False)


@pytest.fixture
async def server_group_order(ch: Any) -> None:
    """The statement that orders a tie group runs as a started server sends it: with
    the compact-code read where the vector column is coded."""
    from server.core.vectors import codes_state

    await codes_state.probe(ch)


@pytest.fixture
def resolutions(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """How the leg ordered the tie group of each page it ranked, as its counter names it."""
    from server.knowledge.app import lexical_leg

    seen: list[str] = []
    monkeypatch.setattr(lexical_leg, "_count", seen.append)
    return seen


@pytest.fixture
def tie_fills(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """For each page whose tie group the reference filled from the leg's page
    (`lexical_reference._filled`), whether it holds another row than the key order's."""
    seen: list[bool] = []
    fill = lexical_reference._filled

    def counted(top: list[Any], ranked: list[Any], served: list[Any]) -> list[Any]:
        page = fill(top, ranked, served)
        seen.append(page != top)
        return page

    monkeypatch.setattr(lexical_reference, "_filled", counted)
    return seen


def _vector_sql(row: str, *, clusters: int = 0) -> str:
    """A distinct vector for each `row` (SQL), around one of `clusters` centres when
    asked: ClickHouse computes it, so no vector crosses the wire."""
    centre = f"sin(({row} % {clusters}) * 1.7 + i * 0.013) + 0.25 * " if clusters else ""
    return f"arrayMap(i -> toFloat32({centre}sin({row} * 0.731 + i * 0.37)), range({DIM}))"


def _vector(phase: float, *, cluster: int | None = None) -> list[float]:
    """A query vector of the family `_vector_sql` writes, near `cluster`'s centre."""
    centre = (
        (lambda i: math.sin(cluster * 1.7 + i * 0.013)) if cluster is not None else (lambda i: 0.0)
    )
    scale = 0.25 if cluster is not None else 1.0
    return [round(centre(i) + scale * math.sin(phase + i * 0.37), 4) for i in range(DIM)]


async def _seed(ch: Any, org: str, model: str, *, uri: str, text: str, vector: str, n: int) -> None:
    """`n` embedded chunks, one a document, whose address, text and vector are SQL over
    `number`."""
    await ch.execute(
        f"""
        INSERT INTO loom.chunks (org, namespace, source_uri, chunk_idx, content, context,
            doc_version, embedding_model, embedding_dim, embedding)
        SELECT {{org:String}}, {{ns:String}}, {uri}, 0, {text}, 'Runbook', 1,
            {{model:String}}, {DIM}, {vector}
        FROM numbers({int(n)})
        """,
        params={"org": org, "ns": NS, "model": model},
        settings={"async_insert": 0},
    )
    await _copy_vectors.copy_written(org, NS, ch=ch)


async def _query(
    ch: Any, org: str, model: str, tokens: list[str], *, vector: list[float], top_k: int
) -> Any:
    """The leg's query for `tokens`, with the statistics the namespace holds."""
    from server.knowledge.app import bm25 as knowledge_bm25
    from server.knowledge.app.search import HybridSearchQuery

    avgdl, idfs = await knowledge_bm25.lexical_stats(
        ch, org=org, namespaces=[NS], embedding_model=model, tokens=tokens
    )
    assert avgdl > 0 and len(idfs) == len(tokens), "the namespace has no lexical statistics"
    return HybridSearchQuery(
        org=org,
        namespaces=(NS,),
        embedding_model=model,
        query_vec=vector,
        top_k=top_k,
        tokens=tokens,
        idfs=idfs,
        avgdl=avgdl,
    )


async def test_pages_equal_the_reference_on_tied_synthetic_text(
    ch: Any, exact_group_order: None, resolutions: list[str]
) -> None:
    """Seven groups of chunks, each of one score (the same count of the query word in
    the same length) and of distinct vectors, sized 1, 2, 3, 5, 8, 13 and 28. Fails when
    a page whose cut falls between two groups, or inside one, differs from the single
    statement's in a row, its order, a score, a distance or a hit column."""
    from server.core.ch import set_query_tag
    from server.knowledge.app import lexical_leg

    org, model = unique_org("lexical-tied"), "tied-fixture"
    set_query_tag("test.lexical_parity.tied")
    # The group of row `number`: 0 for the first row, 1 for the next two, and so on;
    # a higher group holds the word fewer times in the same nine words.
    group = "multiIf(number < 1, 0, number < 3, 1, number < 6, 2, number < 11, 3, " + (
        "number < 19, 4, number < 32, 5, 6)"
    )
    text = (
        f"concat(repeat('deploy ', 7 - {group}), repeat('filler ', 2 + {group}), "
        "if(number % 2 = 0, 'window', 'door'))"
    )
    uri = "concat('kb://tied/', leftPad(toString(number), 3, '0'))"
    await _seed(ch, org, model, uri=uri, text=text, vector=_vector_sql("number"), n=60)

    by_page: dict[int, str] = {}
    for top_k in (1, 2, 3, 4, 5, 6, 7, 10, 11, 14, 20, 32, 45, 60, 80):
        q = await _query(ch, org, model, ["deploy"], vector=_vector(2.2), top_k=top_k)
        page = await lexical_leg.rank(q, ch=ch)
        assert page.hits == await lexical_reference.page(q, ch=ch), top_k
        assert len(page.hits) == min(top_k, 60) and not page.shortlisted
        by_page[top_k] = resolutions[-1]
    # A cut between two groups reads the page alone; a cut inside a group that ends
    # within twice the page reads that group's rows.
    assert {k for k, how in by_page.items() if how == "none"} == {1, 3, 6, 11, 32, 60, 80}
    assert {k for k, how in by_page.items() if how == "rows"} == {2, 4, 5, 7, 10, 14, 20, 45}

    # Two words: the second splits each group in two scores.
    for top_k in (3, 5, 9, 16, 25):
        q = await _query(ch, org, model, ["deploy", "window"], vector=_vector(0.4), top_k=top_k)
        page = await lexical_leg.rank(q, ch=ch)
        assert page.hits == await lexical_reference.page(q, ch=ch), top_k


def _real_pages(pages: int = REAL_PAGES) -> list[tuple[str, str]]:
    """`(address, text)` of `pages` pages of `docs/`, spread over its folders."""
    paths = sorted(p for p in (ROOT / "docs").rglob("*.md") if p.stat().st_size > 2000)
    step = max(len(paths) // pages, 1)
    return [(str(p.relative_to(ROOT)), p.read_text()) for p in paths[::step][:pages]]


def _real_rows(
    org: str, model: str, *, pages: int = REAL_PAGES, chunks_kept: int = REAL_CHUNKS, dim: int = DIM
) -> tuple[list[dict[str, Any]], list[str]]:
    """The chunks of `pages` pages, `chunks_kept` at most, as a write stores them: the
    product's chunker, context, row builder and fake embedder at `dim`. Also every
    heading of the pages."""
    from server.embedding.fake import FakeNGramEmbedder
    from server.knowledge.app.writes import chunk_text
    from server.knowledge.domain.chunking import TextShape, embedding_text
    from server.knowledge.store.chunks import build_chunk_rows

    embedder = FakeNGramEmbedder(dim=dim)
    rows: list[dict[str, Any]] = []
    headings: list[str] = []
    for uri, text in _real_pages(pages):
        title = uri.rsplit("/", 1)[-1].removesuffix(".md")
        chunks = chunk_text(text, shape=TextShape(title=title, name=uri), counter=embedder)[
            : max(chunks_kept - len(rows), 0)
        ]
        contexts = [c.context for c in chunks]
        headings += [c.section_path[-1] for c in chunks if c.section_path]
        rows += build_chunk_rows(
            org=org,
            namespace=NS,
            source_uri=uri,
            title=title,
            chunks=chunks,
            contexts=contexts,
            embeddings=[
                embedder._embed_raw(embedding_text(context, c.text))
                for c, context in zip(chunks, contexts, strict=True)
            ],
            tags=["docs"],
            metadata="{}",
            doc_version=1,
            revision=1,
            doc_format="markdown",
            embedding_model=model,
            embedding_dim=dim,
            now=datetime.now(UTC).replace(microsecond=0, tzinfo=None),
            author={"agent": "-", "user_id": "-", "session_id": "-", "source_class": ""},
        )
    return rows, list(dict.fromkeys(headings))


async def test_pages_equal_the_reference_on_real_text(
    ch: Any, exact_group_order: None, resolutions: list[str], tie_fills: list[bool]
) -> None:
    """Pages of this repository's `docs/`, chunked and embedded as a write does, asked
    for their own headings and for one and two words of them. Fails when a page differs
    from the single statement's on text whose ties nobody arranged. The pages hold chunks
    of one text and context, the padding of a wide table, which tie in score and in
    distance: of those the group statement ordered at a cut, the page holds any
    (`lexical_reference.page`). Prints the share of pages whose cut split a tie group, by
    the number of words asked, and how many pages hold such a chunk that the key order
    does not name."""
    from server.core.ch import set_query_tag
    from server.embedding.fake import FakeNGramEmbedder
    from server.knowledge.app import bm25 as knowledge_bm25
    from server.knowledge.app import lexical_leg
    from server.knowledge.store.chunks import insert_chunks

    org, model = unique_org("lexical-real"), "fake-ngram-fixture"
    set_query_tag("test.lexical_parity.real")
    rows, headings = _real_rows(org, model)
    assert len(rows) > 200 and len(headings) > 60
    for at in range(0, len(rows), 250):
        await insert_chunks(rows[at : at + 250], ch=ch)  # type: ignore[arg-type]
    await _copy_vectors.copy_written(org, NS, ch=ch)

    worded = [(h, knowledge_bm25.tokenize(h)) for h in headings]
    many = [tokens for _h, tokens in worded if len(tokens) >= 3][::3][:30]
    one = list(dict.fromkeys(t for _h, tokens in worded for t in tokens[:1]))[:30]
    two = list(dict.fromkeys(tuple(tokens[:2]) for _h, tokens in worded if len(tokens) >= 2))[:30]
    asked: dict[str, list[list[str]]] = {
        "one word": [[t] for t in one],
        "two words": [list(pair) for pair in two],
        "many words": many,
    }
    assert all(len(queries) >= 20 for queries in asked.values())
    embedder = FakeNGramEmbedder(dim=DIM)
    for words, queries in asked.items():
        seen: Counter[str] = Counter()
        for tokens in queries:
            # The query's own vector, as a search embeds it.
            vector = [round(x, 4) for x in embedder._embed_raw(" ".join(tokens))]
            for top_k in (5, 20):
                q = await _query(ch, org, model, tokens, vector=vector, top_k=top_k)
                page = await lexical_leg.rank(q, ch=ch)
                expected = await lexical_reference.page(q, ch=ch, beside=page)
                assert page.hits == expected, (tokens, top_k)
                seen[resolutions[-1]] += 1
        total = sum(seen.values())
        print(
            f"\n{words}: {total} pages over {len(rows)} chunks; tie group read as rows "
            f"{seen['rows'] / total:.2f}, ordered by the group statement "
            f"{seen['shortlist'] / total:.2f}"
        )
    print(
        f"\nthe group statement ordered the tie group of {len(tie_fills)} pages, and "
        f"{sum(tie_fills)} of them hold a tied chunk the key order does not name"
    )


async def test_a_tie_group_of_500_chunks_is_ordered_by_distance(
    ch: Any, server_group_order: None, resolutions: list[str]
) -> None:
    """500 chunks of one text, so of one score, with distinct vectors around five
    centres. Fails when the group's places are filled in key order or by rows that are
    not its nearest. The statement that orders the group runs as the server sends it:
    on a ClickHouse with the compact-code read, the page equals the single statement's
    when the read's short list holds the group, and at least 0.99 of the page's rows
    are the nearest otherwise."""
    from server.core.ch import set_query_tag
    from server.knowledge.app import lexical_leg

    org, model = unique_org("lexical-group"), "group-fixture"
    set_query_tag("test.lexical_parity.group")
    uri = "concat('kb://group/', leftPad(toString(number), 3, '0'))"
    await _seed(
        ch,
        org,
        model,
        uri=uri,
        text="'the deploy window opens at noon'",
        vector=_vector_sql("number", clusters=5),
        n=500,
    )
    # A page of 200: the group fills every place, and a short list of three times the
    # page holds all 500 rows.
    q = await _query(ch, org, model, ["deploy"], vector=_vector(0.3, cluster=2), top_k=200)
    page = await lexical_leg.rank(q, ch=ch)
    assert page.shortlisted and resolutions[-1] == "shortlist"
    assert page.hits == await lexical_reference.page(q, ch=ch)

    # A page of 10: the short list is 30 of the 500.
    found = wanted = 0
    for cluster in range(5):
        for phase in (0.3, 1.1, 2.9, 4.4):
            vector = _vector(phase, cluster=cluster)
            q = await _query(ch, org, model, ["deploy"], vector=vector, top_k=10)
            page = await lexical_leg.rank(q, ch=ch)
            nearest = await lexical_reference.page(q, ch=ch)
            assert page.shortlisted and len(page.hits) == 10
            assert page.hits == sorted(page.hits, key=lexical_reference.page_order)
            found += len({h.source_uri for h in page.hits} & {h.source_uri for h in nearest})
            wanted += len(nearest)
    assert found / wanted >= 0.99, (found, wanted)


def _one_a_key(hits: list[Any]) -> list[Any]:
    """`hits` in the leg's order, the first of each key kept."""
    kept: dict[tuple[str, str, int, int], Any] = {}
    for hit in sorted(hits, key=lexical_reference.page_order):
        kept.setdefault((hit.namespace, hit.source_uri, hit.chunk_idx, hit.doc_version), hit)
    return list(kept.values())


async def test_a_key_that_holds_several_rows_is_one_hit_of_a_page(
    ch: Any, exact_group_order: None, resolutions: list[str]
) -> None:
    """Chunks whose key holds two or three identical rows, as a moved document's do
    when two writes of its source numbered one revision. Fails when a page repeats a
    key, holds fewer hits than it was asked for while a lower chunk exists, or leaves
    out a chunk the single statement returns: the page is that statement's rows, one a
    key, cut at `top_k`."""
    from server.core.ch import set_query_tag
    from server.knowledge.app import lexical_leg

    model = "repeated-fixture"
    set_query_tag("test.lexical_parity.repeated")
    # Ten keys of twelve words: key 0 holds `deploy` twelve times, key 9 three times.
    scored = "concat(repeat('deploy ', 12 - {key}), repeat('filler ', {key}))"
    # Four keys of one score, then six of another.
    grouped = "concat(repeat('deploy ', if({key} < 4, 6, 3)), repeat('filler ', 6))"
    every = {top_k: "none" for top_k in (1, 2, 3, 4, 5, 6, 8, 10, 12)}
    cases = [
        # Key 0 holds three rows, key 1 two, keys 2 to 9 one each.
        ("multiIf(number < 3, 0, number < 5, 1, number - 3)", scored, 13, every),
        # Every key holds two rows.
        ("intDiv(number, 2)", scored, 20, every),
        # A cut inside a group that ends within the ranked keys reads the group's rows.
        ("intDiv(number, 2)", grouped, 20, {3: "rows", 4: "none", 6: "rows", 8: "rows"}),
    ]
    for key, text, rows, pages in cases:
        org = unique_org("lexical-repeated")
        uri = f"concat('kb://repeated/', leftPad(toString({key}), 3, '0'))"
        await _seed(
            ch, org, model, uri=uri, text=text.format(key=key), vector=_vector_sql(key), n=rows
        )
        for top_k, resolution in pages.items():
            q = await _query(ch, org, model, ["deploy"], vector=_vector(2.2), top_k=top_k)
            page = await lexical_leg.rank(q, ch=ch)
            single = _one_a_key(await lexical_reference.hits(q, ch=ch, limit=rows))
            assert len(single) == 10
            assert page.hits == single[:top_k], (key, top_k)
            assert resolutions[-1] == resolution, (key, top_k)

    # Twelve keys of one score, two rows each: the tie group runs past the ranked keys
    # and one statement orders its copy rows by distance. A key's two copy rows are
    # equally near, and the statement reads spare rows past the page's five places
    # (`CANDIDATE_SPARE_KEYS`), so the page is the group's five nearest keys, each once.
    org = unique_org("lexical-repeated")
    key = "intDiv(number, 2)"
    uri = f"concat('kb://repeated/', leftPad(toString({key}), 3, '0'))"
    text = "'the deploy window opens at noon'"
    await _seed(ch, org, model, uri=uri, text=text, vector=_vector_sql(key), n=24)
    q = await _query(ch, org, model, ["deploy"], vector=_vector(2.2), top_k=5)
    page = await lexical_leg.rank(q, ch=ch)
    assert page.shortlisted and resolutions[-1] == "shortlist"
    assert page.hits == _one_a_key(await lexical_reference.hits(q, ch=ch, limit=24))[:5]


def _words_sql(row: str, n: str) -> str:
    """`n` words (SQL) for `row` (SQL) out of 2,000, the low numbers the common ones:
    word `wd1` is in nearly every chunk and `wd1990` in about one of a hundred."""
    return (
        "arrayStringConcat(arrayMap(i -> concat('wd', toString(toUInt32(pow(2000, "
        f"(cityHash64({row}, i) % 10000) / 10000.)))), range({n})), ' ')"
    )


async def _logged(ch: Any, tag: str, *, table: str = "loom.chunks") -> list[dict[str, Any]]:
    """The finished statements on `table` a query tag sent, oldest first."""
    await ch.execute("SYSTEM FLUSH LOGS query_log")
    return await ch.query_all(
        """
        SELECT query, read_rows, read_bytes, columns,
            ProfileEvents['OSCPUVirtualTimeMicroseconds'] AS cpu_us
        FROM system.query_log
        WHERE type = 'QueryFinish' AND query_kind = 'Select' AND has(tables, {table:String})
          AND (log_comment = {tag:String} OR startsWith(log_comment, {tag_sp:String}))
          AND event_time > now() - INTERVAL 1 HOUR
        ORDER BY event_time_microseconds
        """,
        params={"tag": tag, "tag_sp": f"{tag} ", "table": table},
    )


def _chunk_columns(statement: dict[str, Any]) -> set[str]:
    prefix = "loom.chunks."
    return {c.removeprefix(prefix) for c in statement["columns"] if c.startswith(prefix)}


def _cost(statements: list[dict[str, Any]], runs: int) -> str:
    """What `statements` read and the CPU time they took, as a mean over `runs`."""
    read = sum(int(s["read_bytes"]) for s in statements) // runs
    cpu = sum(int(s["cpu_us"]) for s in statements) // runs
    return f"{len(statements) // runs} a search, {read} B, {cpu} us CPU"


async def test_the_ranking_reads_no_vector_column(
    ch: Any, server_group_order: None, resolutions: list[str]
) -> None:
    """A namespace of `MEASURED_CHUNKS` chunks of 180 to 259 words. Fails when the
    ranking statement reads the vector or the stored text of a chunk, or more than
    2.0 KB a chunk, or when a statement of the leg reads a chunk's own vector and not
    its copy row's. Prints what each statement of the leg and the single statement
    read, and the CPU time each took, for a query of common words and one of rare
    words."""
    from server.core.ch import set_query_tag
    from server.knowledge.app import lexical_leg

    org, model, run = unique_org("lexical-cost"), "cost-fixture", secrets.token_hex(4)
    set_query_tag("test.lexical_parity.seed")
    await _seed(
        ch,
        org,
        model,
        uri="concat('kb://cost/', leftPad(toString(number), 5, '0'))",
        text=_words_sql("number", "180 + number % 80"),
        vector=_vector_sql("number"),
        n=MEASURED_CHUNKS,
    )
    asked = {"common": ["wd1", "wd2", "wd3"], "rare": ["wd1990", "wd1987"]}
    single = {
        "candidates by the text indexes": lexical_reference.TEXT_INDEX_CANDIDATE,
        "candidates by count": lexical_reference.CANDIDATE,
    }
    runs = 5
    for name, tokens in asked.items():
        q = await _query(ch, org, model, tokens, vector=_vector(1.7), top_k=5)
        for _ in range(runs):
            set_query_tag(f"test.lexical_parity.{run}.{name}.leg")
            page = await lexical_leg.rank(q, ch=ch)
            for label, candidate in single.items():
                set_query_tag(f"test.lexical_parity.{run}.{name}.{label}")
                got = await lexical_reference.hits(q, ch=ch, limit=5, candidate=candidate)
                assert [h.lexical_score for h in got] == [h.lexical_score for h in page.hits]
        set_query_tag("")
        leg = await _logged(ch, f"test.lexical_parity.{run}.{name}.leg")
        ranking = [s for s in leg if "lexical_bits" in s["query"]]
        group = [s for s in leg if "ORDER BY distance ASC" in s["query"]]
        rows = [s for s in leg if s not in ranking and s not in group]
        assert len(ranking) == runs and len(rows) >= runs
        for statement in ranking:
            columns = _chunk_columns(statement)
            assert not columns & {"embedding", "content", "context", "chunk_metadata", "tags"}
            assert {"content_lc", "context_lc", "source_uri", "chunk_idx"} <= columns
            # By the rows read: a granule at the namespace's edge holds its neighbours',
            # and the token guard lets the text indexes skip one that holds no query token.
            assert int(statement["read_bytes"]) / int(statement["read_rows"]) <= 2000
        # Every vector the leg reads is a copy row's: the group statement orders the
        # copy rows of the group's keys, and the row read takes each row's distance from
        # its copy row, in statements of the copy alone.
        assert not any("embedding" in _chunk_columns(statement) for statement in leg)
        copied = await _logged(ch, f"test.lexical_parity.{run}.{name}.leg", table=COPY)
        distances = [s for s in copied if s not in group]
        assert len(distances) >= runs
        assert all(f"{COPY}.embedding" in statement["columns"] for statement in copied)
        print(
            f"\n{name} words, {MEASURED_CHUNKS} chunks, tie group: {resolutions[-1]}\n"
            f"  ranking: {_cost(ranking, runs)}, columns {sorted(_chunk_columns(ranking[0]))}\n"
            f"  group statement: {_cost(group, runs)}\n  row read: {_cost(rows, runs)}\n"
            f"  distance read: {_cost(distances, runs)}"
        )
        for label in single:
            logged = await _logged(ch, f"test.lexical_parity.{run}.{name}.{label}")
            assert len(logged) == runs and "embedding" in _chunk_columns(logged[0])
            columns = sorted(_chunk_columns(logged[0]))
            print(f"  single statement, {label}: {_cost(logged, runs)}, columns {columns}")


async def _send(c: httpx.AsyncClient, op: str, **body: Any) -> dict[str, Any]:
    """The op's answer, past the namespace's rate limit."""
    got = await past_rate_limit(lambda: c.post(f"/v1/{op}", json=body))
    assert got.status_code == 200, got.text
    return dict(got.json())


async def test_a_word_with_a_tilde_is_found_by_the_token_the_score_counts(
    control_plane_url: str,
) -> None:
    """`head~1` is one word of the score's split. Fails when knowledge.search in lexical
    mode returns the chunk for `head`, a token the score never counts in it, or does
    not return it for `head~1`."""
    org = unique_org("lexical-tilde")
    scope = {"org": org, "namespace": NS}
    async with httpx.AsyncClient(base_url=control_plane_url, timeout=120) as c:
        entries = [
            {"source_uri": "kb://undo", "title": "Undo", "content": "run git reset head~1 now"},
            {"source_uri": "kb://queue", "title": "Queue", "content": "the head of the queue"},
        ]
        await _send(c, "knowledge.bulk_add", **scope, entries=entries)
        search = {**scope, "search_mode": "lexical", "namespace_scope": "this", "top_k": 5}
        tilde = await _send(c, "knowledge.search", **search, query="head~1")
        assert [r["source_uri"] for r in tilde["results"]] == ["kb://undo"]
        assert tilde["results"][0]["lexical_score"] > 0
        assert "head~1" in tilde["results"][0]["content"]
        plain = await _send(c, "knowledge.search", **search, query="head")
        assert [r["source_uri"] for r in plain["results"]] == ["kb://queue"]
