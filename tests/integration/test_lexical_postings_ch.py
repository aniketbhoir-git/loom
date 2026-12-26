"""knowledge.search's lexical leg over a namespace whose postings are complete, on a
live ClickHouse: its pages equal the text statement's on real text, the ranking reads
the ranges of the query's terms and no column of loom.chunks, the key read, the row
read and the read of the row's distance stay at the keys, the retired versions cost
their own rows, a hybrid search reads stored text for the candidates of its semantic
leg and, once its legs returned, for no more keys than its page's hits ranked without
a row, and ten searches a second beside writes, a delete, an erasure and a merge
return no row they should not, through the handler `knowledge.search` runs.

A defect these fail on: a posting that scores another number than the chunk's text, a
ranking that scans a namespace's postings or its chunks, a key read that is not one, a
retired set read by address, a hybrid search that reads the row of every pooled lexical
hit, and a search that returns a retired, erased or foreign
chunk, two versions of one address or no passage of a document being replaced, while
the postings and the chunks change under it.

Each test writes an org of its own. Skips without LOOM_CH_HOST; the soak also needs
LOOM_BASE_URL."""

from __future__ import annotations

import asyncio
import dataclasses
import secrets
import time
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from server.core.ch import CHClient, set_query_tag
from server.core.vectors.index import state as index_state
from server.knowledge.app import bm25 as knowledge_bm25
from server.knowledge.app import lexical_leg, search_legs
from server.knowledge.app.search import HybridSearchQuery
from server.knowledge.domain.vector_index import CANDIDATE_SPARE_KEYS
from server.knowledge.store import chunks as chunks_repo
from tests.integration import _copy_vectors, _postings, lexical_reference
from tests.integration._resources import past_rate_limit, unique_org
from tests.integration.test_chunk_terms_ch import (
    USER_STEPS,
    _erase,
    _rows,
    ch,  # noqa: F401 — the fixture: the process's client, which reads the state
)
from tests.integration.test_lexical_ranked_parity_ch import (
    COPY,
    DIM,
    NS,
    _query,
    _real_rows,
    _vector,
    _vector_sql,
    _words_sql,
    exact_group_order,  # noqa: F401 — the fixture
    tie_fills,  # noqa: F401 — the fixture
)

pytestmark = [pytest.mark.oldest_clickhouse, pytest.mark.usefixtures("ch_target_required")]

# Rows a granule of loom.chunk_terms, of loom.chunk_supersessions and of the copy holds.
TERMS_GRANULE, RETIRED_GRANULE, COPY_GRANULE = 1024, 8192, 256
# The chunks of the namespace the read bounds and the soak are measured on.
CHUNKS = 20_000
# The chunks of the namespace a hybrid search's reads at keys are counted on.
FUSED_CHUNKS = 4_000
# What the statement of a read at exact keys of loom.chunks selects after the key.
_KEYED_READ = "doc_version, JSONExtractUInt(chunk_metadata, 'revision') AS revision"
# What the statement of a read of distances at exact keys of the copy names them by, as
# the query log writes a bound array. A ranking of the copy among the keys a scope
# selects names them by a subquery.
_KEYED_DISTANCES = "(namespace, source_uri, chunk_idx, doc_version) IN _CAST("


def _forget() -> None:
    """Drop what this process keeps of the orgs' state and statistics."""
    index_state.reset_cache()
    knowledge_bm25.reset_cache()


@pytest.fixture(autouse=True)
def _nothing_kept() -> Iterator[None]:
    _forget()
    yield
    _forget()


@pytest.fixture
def ranked_by(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    """`(method, namespaces)` of each `loom.knowledge.lexical_rank` count the leg made,
    and `("short", 1)` for a page it returned short."""
    seen: list[tuple[str, int]] = []

    def add(name: str, n: int, attributes: dict[str, str] | None = None) -> None:
        if name == "lexical_rank":
            seen.append(((attributes or {})["method"], n))
        if name == "lexical_page_short":
            seen.append(("short", n))

    monkeypatch.setattr(lexical_leg, "_add", add)
    return seen


async def _complete(ch: CHClient, org: str, model: str, ns: str = NS) -> None:  # noqa: F811
    """The postings worker's check of the namespace, which the view filled as its
    chunks were written, so its `terms` row says `complete`; and this process reads
    the state again."""
    await _postings.complete(org, ns, model=model, ch=ch)
    _forget()


async def _seed_words(ch: CHClient, org: str, model: str, *, n: int, first: int = 0) -> None:  # noqa: F811
    """`n` chunks of 30 to 39 words out of 2,000, one a document, in one block, so in
    one part of each table."""
    await ch.execute(
        f"""
        INSERT INTO loom.chunks (org, namespace, source_uri, chunk_idx, content, context,
            doc_version, embedding_model, embedding_dim, embedding)
        SELECT {{org:String}}, {{ns:String}},
            concat('kb://words/', leftPad(toString(number), 6, '0')), 0,
            {_words_sql("number", "30 + number % 10")}, 'Runbook', 1,
            {{model:String}}, {DIM}, {_vector_sql("number")}
        FROM numbers({int(first)}, {int(n)})
        """,
        params={"org": org, "ns": NS, "model": model},
        settings={
            "async_insert": 0,
            "min_insert_block_size_rows": 1_048_576,
            "min_insert_block_size_bytes": 0,
        },
    )
    await _copy_vectors.copy_written(org, NS, ch=ch)


async def _tagged(ch: CHClient, tag: str) -> list[dict[str, Any]]:  # noqa: F811
    """The finished reads a query tag sent, oldest first."""
    await ch.execute("SYSTEM FLUSH LOGS query_log")
    return await ch.query_all(
        """
        SELECT query, read_rows, read_bytes, result_rows, tables, columns, memory_usage,
            ProfileEvents['SelectedMarks'] AS marks, ProfileEvents['SelectedParts'] AS parts,
            ProfileEvents['OSCPUVirtualTimeMicroseconds'] AS cpu_us
        FROM system.query_log
        WHERE type = 'QueryFinish' AND query_kind = 'Select'
          AND (log_comment = {tag:String} OR startsWith(log_comment, {tag_sp:String}))
          AND event_time > now() - INTERVAL 1 HOUR
        ORDER BY event_time_microseconds
        """,
        params={"tag": tag, "tag_sp": f"{tag} "},
    )


def _distance_read(statement: dict[str, Any]) -> bool:
    """Whether `statement` reads distances at exact keys of the copy and names no other
    table (`vector_copy.distances`)."""
    return statement["tables"] == [COPY] and _KEYED_DISTANCES in statement["query"]


def _kinds(statements: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """The leg's statements by what each is: the ranking, the key read, the row read,
    the read of the rows' distances, and the reads of the org's state beside them."""
    names = ("ranking", "keys", "rows", "distances", "state")
    kinds: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    for s in statements:
        if "loom.chunk_terms" in s["tables"]:
            kinds["ranking" if "lexical_bits" in s["query"] else "keys"].append(s)
        elif "loom.chunks" in s["tables"]:
            kinds["rows"].append(s)
        elif _distance_read(s):
            kinds["distances"].append(s)
        else:
            kinds["state"].append(s)
    return kinds


def _columns(statement: dict[str, Any], table: str) -> set[str]:
    prefix = f"{table}."
    return {c.removeprefix(prefix) for c in statement["columns"] if c.startswith(prefix)}


async def _leg(ch: CHClient, q: Any, tag: str) -> tuple[Any, dict[str, list[dict[str, Any]]]]:  # noqa: F811
    """One search of the leg and the statements it sent, by kind."""
    set_query_tag(tag)
    page = await lexical_leg.rank(q, ch=ch)
    set_query_tag("")
    return page, _kinds(await _tagged(ch, tag))


async def test_the_real_text_replay_gives_the_text_statement_s_pages(
    ch: CHClient,  # noqa: F811
    exact_group_order: None,  # noqa: F811
    ranked_by: list[tuple[str, int]],
    tie_fills: list[bool],  # noqa: F811
) -> None:
    """Pages of this repository's `docs/`, chunked and embedded as a write does, with
    the postings the view wrote, asked for their own headings and for one and two words
    of them. Fails when a page ranked from postings differs from the page one statement
    over the chunks' text orders by `(BM25 DESC, distance ASC)`, in a row, its order, a
    score, a distance or a hit column. Of the chunks of one text and context that the
    group statement ordered at a cut, the page holds any (`lexical_reference.page`).
    Prints how many pages hold such a chunk that the key order does not name."""
    org, model = unique_org("postings-real"), "fake-ngram-fixture"
    set_query_tag("test.lexical_postings.real")
    rows, headings = _real_rows(org, model)
    assert len(rows) > 200 and len(headings) > 60
    for at in range(0, len(rows), 250):
        await chunks_repo.insert_chunks(rows[at : at + 250], ch=ch)
    await _copy_vectors.copy_written(org, NS, ch=ch)
    await _complete(ch, org, model)

    from server.embedding.fake import FakeNGramEmbedder

    worded = [(h, knowledge_bm25.tokenize(h)) for h in headings]
    many = [tokens for _h, tokens in worded if len(tokens) >= 3][::3][:30]
    one = [[t] for t in dict.fromkeys(t for _h, tokens in worded for t in tokens[:1])][:30]
    two = [
        list(pair)
        for pair in dict.fromkeys(tuple(tokens[:2]) for _h, tokens in worded if len(tokens) >= 2)
    ][:30]
    embedder = FakeNGramEmbedder(dim=DIM)
    pages = 0
    for tokens in [*one, *two, *many]:
        vector = [round(x, 4) for x in embedder._embed_raw(" ".join(tokens))]
        for top_k in (5, 20):
            q = await _query(ch, org, model, tokens, vector=vector, top_k=top_k)
            page = await lexical_leg.rank(q, ch=ch)
            expected = await lexical_reference.page(q, ch=ch, beside=page)
            assert page.hits == expected, (tokens, top_k)
            pages += 1
    assert pages >= 120 and ranked_by == [("postings", 1)] * pages
    print(
        f"\n{pages} pages over {len(rows)} chunks: the group statement ordered the tie "
        f"group of {len(tie_fills)}, and {sum(tie_fills)} of them hold a tied chunk the key "
        "order does not name"
    )


async def test_the_ranking_reads_only_the_query_terms_ranges(
    ch: CHClient,  # noqa: F811
    ranked_by: list[tuple[str, int]],
) -> None:
    """A namespace of `CHUNKS` chunks, about 35 postings each, searched for a word in
    nearly every chunk and one in few. Fails when the ranking reads more postings than
    1.2 times the two words' document frequencies and the granules at the ends of their
    ranges in each part, which a scan of the namespace's postings exceeds 25 times
    over; when it reads a column of loom.chunks; or when a filter makes it read a
    chunk's text or vector."""
    org, model, run = unique_org("postings-ranges"), "ranges-fixture", secrets.token_hex(4)
    set_query_tag("test.lexical_postings.seed")
    await _seed_words(ch, org, model, n=CHUNKS)
    await _complete(ch, org, model)
    tokens = ["wd1", "wd1990"]
    q = await _query(ch, org, model, tokens, vector=_vector(1.7), top_k=5)
    page, sent = await _leg(ch, q, f"test.lexical_postings.{run}.plain")
    assert len(page.hits) == 5 and ranked_by == [("postings", 1)]
    [ranking] = sent["ranking"]

    scope = {"org": org, "ns": NS}
    held = await ch.query_one(
        "SELECT countIf(term IN {toks:Array(String)}) AS df, count() AS postings, "
        "uniqExact(_part) AS parts FROM loom.chunk_terms "
        "WHERE org = {org:String} AND namespace = {ns:String}",
        scope | {"toks": tokens},
    )
    retired = await ch.query_one(
        "SELECT sum(least(rows, {granule:UInt32})) AS rows FROM system.parts "
        "WHERE database = currentDatabase() AND table = 'chunk_supersessions' AND active",
        {"granule": RETIRED_GRANULE},
    )
    assert held is not None and retired is not None
    df, postings, parts = int(held["df"]), int(held["postings"]), int(held["parts"])
    assert df > CHUNKS * 0.8 and postings > 25 * df
    # A range that starts or ends inside a granule reads the whole granule, and one
    # that starts at a granule's first row reads the granule before it: three a term
    # in each part that holds the namespace. The retired set is its own read.
    ends = 3 * TERMS_GRANULE * len(tokens) * parts
    assert int(ranking["read_rows"]) <= 1.2 * df + ends + int(retired["rows"] or 0), ranking
    assert "loom.chunks" not in ranking["tables"] and not _columns(ranking, "loom.chunks")
    assert _columns(ranking, "loom.chunk_supersessions") == {
        "org",
        "namespace",
        "embedding_model",
        "version_id",
    }
    print(
        f"\nranking of {tokens} over {CHUNKS} chunks, {postings} postings in {parts} "
        f"part(s): df {df}, read {ranking['read_rows']} rows, {ranking['read_bytes']} B, "
        f"{ranking['cpu_us']} us CPU, {ranking['memory_usage']} B memory"
    )

    # A filter is a key set of loom.chunks inside the ranking: the filter's columns and
    # the key's, never the text or the vector.
    narrowed = dataclasses.replace(q, uri_prefixes=["kb://words/0000"])
    page, sent = await _leg(ch, narrowed, f"test.lexical_postings.{run}.prefix")
    assert page.hits == await lexical_reference.page(narrowed, ch=ch)
    assert page.hits and all(h.source_uri.startswith("kb://words/0000") for h in page.hits)
    [ranking] = sent["ranking"]
    assert "loom.chunks" in ranking["tables"]
    assert not _columns(ranking, "loom.chunks") & {
        "embedding",
        "content",
        "context",
        "content_lc",
        "context_lc",
        "chunk_metadata",
    }
    print(
        f"the same under a source prefix of 100 chunks: read {ranking['read_rows']} rows, "
        f"{ranking['read_bytes']} B, {ranking['cpu_us']} us CPU"
    )


async def test_the_key_read_and_the_row_read_are_bounded_by_the_keys(
    ch: CHClient,  # noqa: F811
    ranked_by: list[tuple[str, int]],
) -> None:
    """The same namespace, searched for a page of one. Fails when the read that names
    the ranked ids, the read of their rows or the read of their distances from the copy
    selects more granules than two a key in each part it touches (a key's rows can lie
    across the edge of two): a scan that grows with the namespace selects more."""
    org, model, run = unique_org("postings-keys"), "keys-fixture", secrets.token_hex(4)
    set_query_tag("test.lexical_postings.seed")
    await _seed_words(ch, org, model, n=CHUNKS)
    await _complete(ch, org, model)
    # A rare word in the query makes the best chunk's score its own: no tie at the cut.
    q = await _query(ch, org, model, ["wd1990", "wd3"], vector=_vector(0.9), top_k=1)
    page, sent = await _leg(ch, q, f"test.lexical_postings.{run}.keys")
    assert len(page.hits) == 1 and ranked_by == [("postings", 1)]
    assert page.hits == await lexical_reference.page(q, ch=ch)
    # One ranking, one key read, one row read and one read of the row's distance, and
    # no other read of the postings, the chunks or the copy.
    kinds = ("ranking", "keys", "rows", "distances")
    assert [len(sent[kind]) for kind in kinds] == [1, 1, 1, 1]
    assert not any(COPY in s["tables"] for s in sent["state"])
    [keys], [rows], [distances] = sent["keys"], sent["rows"], sent["distances"]
    read = 1  # the page's one id
    assert keys["tables"] == ["loom.chunk_terms"]
    assert 0 < int(keys["marks"]) <= 2 * read * int(keys["parts"]), keys
    assert int(keys["read_rows"]) <= TERMS_GRANULE * int(keys["marks"])
    assert "loom.chunks" in rows["tables"] and "loom.chunk_terms" not in rows["tables"]
    assert 0 < int(rows["marks"]) <= 2 * read * int(rows["parts"]), rows
    # The copy sorts a row by its set and cluster before its key. The fixture's copy
    # rows are all of one set and cluster (`_copy_vectors.COPY_WRITTEN`), so they lie in
    # the order of their keys, as the chunk rows do, and a key's are in two granules at
    # most, of the `CHUNKS / COPY_GRANULE` the namespace's fill.
    assert 0 < int(distances["marks"]) <= 2 * read * int(distances["parts"]), distances
    assert int(distances["read_rows"]) <= COPY_GRANULE * int(distances["marks"])
    print(
        f"\nkey read of {read} id: {keys['marks']} granule(s) of {keys['parts']} part(s), "
        f"{keys['read_rows']} rows, {keys['read_bytes']} B, {keys['cpu_us']} us CPU\n"
        f"row read of {read} key: {rows['marks']} granule(s) of {rows['parts']} part(s), "
        f"{rows['read_rows']} rows, {rows['read_bytes']} B, {rows['cpu_us']} us CPU\n"
        f"distance read of {read} key: {distances['marks']} granule(s) of "
        f"{distances['parts']} part(s), {distances['read_rows']} rows, "
        f"{distances['read_bytes']} B, {distances['cpu_us']} us CPU"
    )


async def _fused(
    ch: CHClient,  # noqa: F811
    q: HybridSearchQuery,
    tag: str,
    *,
    pooled_rows: bool,
) -> tuple[list[Any], int, dict[str, list[dict[str, Any]]]]:
    """One hybrid search of the legs: its page, how many hits of the page were ranked
    without their row, and the reads it made at exact keys by what each names: `pool`
    (the stored text, read by a leg for hits of its own), `rows` (the stored text, read
    once the legs returned), `distances` (a vector and no stored text, of loom.chunks
    or of the copy) and `held` (neither), the last two in the legs or after them."""
    set_query_tag(f"{tag}.legs")
    legs = await search_legs.collect(
        q, "hybrid", fusion=search_legs.read_fusion(1.0), pooled_rows=pooled_rows
    )
    set_query_tag(tag)
    ranked = await legs.ranked()
    page, _ = await legs.read(ranked)
    set_query_tag("")
    keyed: dict[str, list[dict[str, Any]]] = {"pool": [], "rows": [], "distances": [], "held": []}
    sent = {"pool": await _tagged(ch, f"{tag}.legs"), "rows": await _tagged(ch, tag)}
    for text, statements in sent.items():
        for s in statements:
            if _distance_read(s):
                keyed["distances"].append(s)
            # A read at exact keys of loom.chunks returns each row's revision beside its key.
            if "loom.chunks" not in s["tables"] or _KEYED_READ not in s["query"]:
                continue
            columns = _columns(s, "loom.chunks")
            vector = "distances" if "embedding" in columns else "held"
            keyed[text if "content" in columns else vector].append(s)
    return page, sum(hit.unread for hit in ranked), keyed


def _returned(statements: list[dict[str, Any]]) -> int:
    return sum(int(s["result_rows"]) for s in statements)


async def test_a_hybrid_search_reads_at_most_one_block_per_page_hit_and_tie(
    ch: CHClient,  # noqa: F811
    ranked_by: list[tuple[str, int]],
) -> None:
    """A hybrid search of a namespace ranked from its postings, for a page of five, and
    the same search with a lexical leg that reads the row of every pooled hit. Fails
    when the two pages differ; when the legs read stored text for more keys than the
    semantic leg's candidates (the rows it fetches and `CANDIDATE_SPARE_KEYS`); when
    the second search's legs read it for fewer than a lexical pool more; when, once the
    legs returned, stored text is read for another number of keys than the page's hits
    ranked without a row, or in the second search for any; when a vector is read
    without text for more keys than the ranked window and a tie at the fused cut hold,
    or from a chunk row; or when a read at keys, the legs' reads of stored text aside,
    selects more than two granules a key in each part it touches."""
    org, model, run = unique_org("postings-fused"), "fused-fixture", secrets.token_hex(4)
    set_query_tag("test.lexical_postings.seed")
    await _seed_words(ch, org, model, n=FUSED_CHUNKS)
    await _complete(ch, org, model)
    top_k = 5
    wide = search_legs.fused_rows(top_k)
    q = HybridSearchQuery(
        org=org,
        namespaces=(NS,),
        embedding_model=model,
        query_vec=_vector(0.9),
        top_k=top_k,
        tokens=["wd1990", "wd3"],
    )
    tag = f"test.lexical_postings.{run}"
    expected, _, pooled = await _fused(ch, q, f"{tag}.pooled", pooled_rows=True)
    page, unread, late = await _fused(ch, q, f"{tag}.late", pooled_rows=False)
    assert ranked_by == [("postings", 1), ("postings", 1)]
    assert page == expected and len(page) == top_k
    # The stored text. The semantic leg reads it for the candidates it ranked from the
    # copy, and the lexical leg for every pooled key where it reads its pool. Once the
    # legs returned it is read only for the page's hits no leg returned a row for.
    semantic = wide + CANDIDATE_SPARE_KEYS
    assert 0 < _returned(late["pool"]) <= semantic
    assert _returned(pooled["pool"]) >= _returned(late["pool"]) + wide
    assert _returned(pooled["rows"]) == 0
    assert 0 < _returned(late["rows"]) == unread <= top_k
    # A vector without text is a copy row's, read for the keys that share a score, inside
    # the leg's ranked window or at the fused cut, and for the page's hits whose rows are
    # read once the legs returned. No read at keys of loom.chunks names the vector, so
    # none reads a text column beside one.
    assert 0 < _returned(late["distances"]) <= 2 * wide + wide
    keyed = [*late["pool"], *late["rows"], *late["distances"], *late["held"]]
    assert not any("embedding" in _columns(s, "loom.chunks") for s in keyed)
    # A read at keys selects two granules a key at most in each part it touches. Here
    # that tells a read of the copy from a scan, for fewer keys than half the
    # `FUSED_CHUNKS / COPY_GRANULE` granules the namespace's copy rows fill. The legs'
    # reads of stored text are left out: the namespace's chunk rows are fewer than the
    # 8,192 one granule of loom.chunks may hold, so a scan of them selects no more than
    # a read at the semantic leg's candidates does.
    # `test_the_key_read_and_the_row_read_are_bounded_by_the_keys` tells those two
    # apart, on a larger namespace.
    for s in [*late["rows"], *late["distances"], *late["held"]]:
        assert 0 < int(s["marks"]) <= 2 * int(s["result_rows"]) * int(s["parts"]), s

    def cost(statements: list[dict[str, Any]]) -> str:
        marks = sum(int(s["marks"]) for s in statements)
        rows = sum(int(s["read_rows"]) for s in statements)
        size = sum(int(s["read_bytes"]) for s in statements)
        return f"{_returned(statements)} key(s), {marks} granule(s), {rows} rows, {size} B"

    print(
        f"\nlegs, the lexical one reading its pool, text at keys: {cost(pooled['pool'])}\n"
        f"legs, the lexical one reading no row, text at keys: {cost(late['pool'])}\n"
        f"after those legs, text at keys: {cost(late['rows'])}\n"
        f"in those legs and after them, distances at keys: {cost(late['distances'])}\n"
        f"in those legs and after them, keys alone: {cost(late['held'])}"
    )


async def test_the_retired_set_costs_its_own_rows(
    ch: CHClient,  # noqa: F811
    exact_group_order: None,  # noqa: F811
    ranked_by: list[tuple[str, int]],
) -> None:
    """A namespace of 4,000 documents with 5%, then 20%, then 50% of them retired.
    Fails when a page holds a retired document or differs from the text statement's,
    when the ranking reads the retired versions by their address in place of their
    stored 8-byte id, or when what it reads grows by more than the retirements added."""
    org, model, run = unique_org("postings-retired"), "retired-fixture", secrets.token_hex(4)
    set_query_tag("test.lexical_postings.seed")
    documents = 4000
    await _seed_words(ch, org, model, n=documents)
    await _complete(ch, org, model)
    tokens = ["wd2", "wd40"]
    before, before_bytes, was = 0, 0, 0
    for share in (5, 20, 50):
        # Document `number` is retired at `share` when `number % 100 < share`.
        await ch.execute(
            """
            INSERT INTO loom.chunk_supersessions
                (org, namespace, embedding_model, source_uri, doc_version, superseded_at)
            SELECT {org:String}, {ns:String}, {model:String},
                concat('kb://words/', leftPad(toString(number), 6, '0')), 1, now()
            FROM numbers({documents:UInt32})
            WHERE number % 100 >= {was:UInt32} AND number % 100 < {share:UInt32}
            """,
            params={"org": org, "ns": NS, "model": model, "documents": documents}
            | {"was": was, "share": share},
            settings={"async_insert": 0},
        )
        was = share
        _forget()
        q = await _query(ch, org, model, tokens, vector=_vector(0.4), top_k=10)
        page, sent = await _leg(ch, q, f"test.lexical_postings.{run}.retired{share}")
        assert page.hits == await lexical_reference.page(q, ch=ch), share
        assert len(page.hits) == 10
        assert all(int(h.source_uri.rsplit("/", 1)[1]) % 100 >= share for h in page.hits)
        [ranking] = sent["ranking"]
        assert _columns(ranking, "loom.chunk_supersessions") == {
            "org",
            "namespace",
            "embedding_model",
            "version_id",
        }
        retired = documents * share // 100
        read, read_bytes = int(ranking["read_rows"]), int(ranking["read_bytes"])
        # What the read grew by since the share before is the retirements added, at the
        # 8 bytes of the id and the key columns the scope is tested on, and the granule
        # of the retired set's table each of its parts may add.
        if before:
            parts = await ch.query_one(
                "SELECT count() AS n FROM system.parts WHERE database = currentDatabase() "
                "AND table = 'chunk_supersessions' AND active"
            )
            assert parts is not None
            added = retired - documents * {20: 5, 50: 20}[share] // 100
            spare = RETIRED_GRANULE * int(parts["n"])
            assert read - before <= added + spare, (share, read)
            assert read_bytes - before_bytes <= 16 * (added + spare), (share, read_bytes)
        before, before_bytes = read, read_bytes
        print(
            f"\n{share}% retired ({retired} versions): the ranking read {read} rows, "
            f"{ranking['read_bytes']} B, {ranking['cpu_us']} us CPU"
        )
    assert ranked_by == [("postings", 1)] * 3


async def _served(org: str, query: str, mode: str, top_k: int) -> list[Any]:
    """The hits `knowledge.search` serves a reader of the namespace, one per chunk: the
    handler the op runs, called in this process, since ten calls a second are past the
    op's rate limit."""
    from server.auth.context import set_current_auth
    from server.auth.jwt import AuthInfo
    from server.knowledge.api.models_knowledge import KnowledgeSearchInput
    from server.knowledge.app.knowledge_search import handle_knowledge_search
    from server.operations.base import Role

    # Bound in the calling task's own context, which ends with it.
    set_current_auth(
        AuthInfo(
            subject="soak-reader@example.com",
            org=org,
            namespaces=(NS,),
            roles=(Role.VIEWER,),
            is_service_account=False,
        )
    )
    out = await handle_knowledge_search(
        KnowledgeSearchInput(
            org=org,
            namespace=NS,
            namespace_scope="this",
            query=query,
            search_mode=mode,
            top_k=top_k,
            # Two versions of a one-chunk document are two hits, not one folded section.
            collapse_sections=False,
        )
    )
    return list(out.results)


async def _send(c: httpx.AsyncClient, op: str, **body: Any) -> dict[str, Any]:
    """The op's answer, past the namespace's rate limit."""
    got = await past_rate_limit(lambda: c.post(f"/v1/{op}", json=body))
    assert got.status_code == 200, got.text
    return dict(got.json())


async def _merged(ch: CHClient, org: str, deadline_s: float = 120.0) -> None:  # noqa: F811
    """Merge the partition of the postings that holds the org's namespace. Another
    test's merge or mutation of the partition refuses the statement: it is sent again
    until it is taken or the deadline passes."""
    row = await ch.query_one(
        "SELECT toString(cityHash64({org:String}, {ns:String}) % 16) AS id",
        {"org": org, "ns": NS},
    )
    assert row is not None
    end = time.monotonic() + deadline_s
    while True:
        try:
            await ch.execute(f"OPTIMIZE TABLE loom.chunk_terms PARTITION ID '{row['id']}' FINAL")
            return
        except Exception:  # a concurrent merge refuses it; the deadline bounds the wait
            if time.monotonic() > end:
                raise
            await asyncio.sleep(0.5)


async def test_ten_searches_a_second_beside_writes_and_deletes(
    ch: CHClient,  # noqa: F811
    control_plane_url: str,
    ranked_by: list[tuple[str, int]],
) -> None:
    """Sixty seconds of ten lexical searches a second, and one semantic and one hybrid
    search a second beside them, over a namespace of `CHUNKS` chunks, while documents
    are added and replaced through `knowledge.bulk_add`, one is deleted, a user is
    erased and the postings are merged. Each search is the one `knowledge.search` serves
    (`_served`). Fails when a search raises, when a page holds a replaced version, two
    versions of one address, the deleted document after its delete was answered, the
    erased user's chunk after the erasure ended, or a chunk of the neighbouring
    namespace or org; when a page holds no passage of the replaced document and its
    search ran beside no write of it; and when, once the writes stop, a live chunk that
    holds the searched word is not found.

    A lexical page whose ranking ran before a replacement's postings and whose row read
    ran after its retirement holds no passage of the document: the test counts those
    pages and prints the count, before any assertion, so a failing run reports it too."""
    from server.embedding import get_embedder

    org, other_org, run = unique_org("postings-soak"), unique_org("postings-soak-other"), 0
    scope = {"org": org, "namespace": NS}
    async with httpx.AsyncClient(base_url=control_plane_url, timeout=120) as c:
        first = await _send(
            c,
            "knowledge.bulk_add",
            **scope,
            entries=[{"source_uri": "kb://soak/0", "title": "Soak", "content": "zebra round 0"}],
        )
        model = str(first["embedding_model"])
        assert int(first["embedding_dim"]) == DIM
        # The searches run in this process: they read the chunks of the server's model.
        assert get_embedder().model_name == model, "this process embeds with another model"
        set_query_tag("test.lexical_postings.soak.seed")
        await _seed_words(ch, org, model, n=CHUNKS, first=1)
        # A user's chunks, a neighbouring namespace and another org, each with the word.
        await chunks_repo.insert_chunks(
            _rows(org, NS, "notes/alice", ["zebra alice private"], user_id="alice", model=model),
            ch=ch,
        )
        await chunks_repo.insert_chunks(
            _rows(org, "neighbour", "kb://n", ["zebra neighbour"], model=model), ch=ch
        )
        await chunks_repo.insert_chunks(
            _rows(other_org, NS, "kb://o", ["zebra other org"], model=model), ch=ch
        )
        for where in ((org, NS), (org, "neighbour"), (other_org, NS)):
            await _copy_vectors.copy_written(*where, ch=ch)
        await _complete(ch, org, model)

        # What a page may hold changes as the writes are answered.
        gone: dict[str, float] = {}  # address -> when its removal was answered
        live_round: dict[str, int] = {"kb://soak/0": 0}
        errors: list[BaseException] = []
        wrong: list[str] = []
        searches = {"lexical": 0, "semantic": 0, "hybrid": 0}
        # Pages that held two versions of the replaced document, and pages with none.
        both = dict.fromkeys(searches, 0)
        none = dict.fromkeys(searches, 0)
        # When each write of the replaced document was sent and answered: the send that
        # was answered, not one the rate limit refused, which wrote nothing.
        replaced: list[list[float]] = []

        async def replace(entries: list[dict[str, str]]) -> None:
            async def send() -> httpx.Response:
                replaced.append([time.monotonic(), float("inf")])
                got = await c.post(
                    "/v1/knowledge.bulk_add", json={**scope, "entries": entries, "replace": True}
                )
                if got.status_code == 429:
                    replaced.pop()
                else:
                    replaced[-1][1] = time.monotonic()
                return got

            got = await past_rate_limit(send)
            assert got.status_code == 200, got.text

        async def search(started: float, mode: str) -> None:
            floor = live_round["kb://soak/0"]
            try:
                hits = await _served(org, "zebra wd7", mode, top_k=40)
            except BaseException as e:  # noqa: BLE001 — every failure of a search is a finding
                errors.append(e)
                return
            searches[mode] += 1
            for hit in hits:
                if hit.namespace != NS or hit.source_uri in ("kb://n", "kb://o"):
                    wrong.append(f"foreign chunk {hit.namespace} {hit.source_uri}")
                if hit.source_uri in gone and gone[hit.source_uri] < started:
                    wrong.append(f"{hit.source_uri} served after its removal")
                if hit.source_uri == "kb://soak/0" and int(hit.content.rsplit(" ", 1)[1]) < floor:
                    wrong.append(f"round {hit.content} served after round {floor} was answered")
            versions: dict[str, set[int]] = {}
            for hit in hits:
                versions.setdefault(hit.source_uri, set()).add(hit._doc_version)
            wrong.extend(
                f"two versions of {uri} ({mode})" for uri, held in versions.items() if len(held) > 1
            )
            both[mode] += len(versions.get("kb://soak/0", ())) > 1
            if "kb://soak/0" not in versions:
                none[mode] += 1
                ended = time.monotonic()
                if not any(sent <= ended and answered >= started for sent, answered in replaced):
                    wrong.append(f"no passage of kb://soak/0 beside no write of it ({mode})")

        async def writes() -> None:
            nonlocal run
            for run in range(1, 13):
                entries = [
                    {"source_uri": "kb://soak/0", "title": "Soak", "content": f"zebra round {run}"},
                    {"source_uri": f"kb://soak/{run}", "title": "Soak", "content": "zebra added"},
                ]
                await replace(entries)
                live_round["kb://soak/0"] = run
                live_round[f"kb://soak/{run}"] = run
                if run == 4:
                    await _send(c, "knowledge.delete", **scope, source_uri="kb://soak/2")
                    gone["kb://soak/2"] = time.monotonic()
                    live_round.pop("kb://soak/2")
                if run == 6:
                    assert await _erase(USER_STEPS, org, "alice") >= 1
                    gone["notes/alice"] = time.monotonic()
                if run == 8:
                    await _merged(ch, org)
                await asyncio.sleep(4)

        # The searches share this process's ClickHouse pool, and each runs several
        # statements at once: a slow stretch must queue them here, not exhaust the pool.
        slots = asyncio.Semaphore(8)

        async def bounded(mode: str) -> None:
            async with slots:
                await search(time.monotonic(), mode)

        writer = asyncio.create_task(writes())
        began = time.monotonic()
        running: list[asyncio.Task[None]] = []
        for tick in range(600):
            # Every tick a lexical search; every second a semantic and a hybrid one.
            for mode in ("lexical", "semantic", "hybrid") if tick % 10 == 0 else ("lexical",):
                running.append(asyncio.create_task(bounded(mode)))
            await asyncio.sleep(max(0.0, began + (tick + 1) * 0.1 - time.monotonic()))
        await asyncio.gather(*running)
        await writer

        print(f"\npages with two versions of the replaced document: {both}; with none: {none}")
        assert not errors, errors[:3]
        assert not wrong, sorted(set(wrong))[:10]
        assert searches == {"lexical": 600, "semantic": 60, "hybrid": 60}
        assert both == dict.fromkeys(searches, 0), both
        # Once the writes stop: every live chunk that holds the word, each once, at its
        # newest version.
        _forget()
        hits = await _served(org, "zebra", "lexical", top_k=60)
        assert sorted(h.source_uri for h in hits) == sorted(live_round)
        newest = next(h for h in hits if h.source_uri == "kb://soak/0")
        assert newest.content == "zebra round 12"
        assert set(ranked_by) == {("postings", 1)}
