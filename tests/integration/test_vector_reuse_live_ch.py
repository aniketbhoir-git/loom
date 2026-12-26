"""Every knowledge write path reuses the stored vector of an unchanged embedding input under
the same model, in this process against a live ClickHouse.

A counting embedder at the store's width is the embedder of every write here. Each write
path writes its documents, then sends them again as another replica would an hour later
(no process embedding cache, a new connection): the second send stores a new live version
of every document and sends the embedder nothing. An edit of one section embeds that one
window. Another model, namespace or org reuses nothing, and neither does a deleted, erased
or held chunk. The lookup's cost is read from `system.query_log`: a first write of many
new documents sends no lookup, a re-send reads its own addresses' granules, an edit's or a
moved text's namespace-wide probe reads what the bloom filter keeps, and a probe past its
row bound stops before reading a granule, whether the namespace's coded copy, which the
vectors are read from, is of one cluster or of many. A re-send reuses every vector from
the copy, and a text only a retired version holds is embedded again. In a mirror, a source's first copy of an item
reuses every vector another source's copy of it holds, read in the same one statement, and
no copy is read across a namespace, a mirror or an org.

Skips without LOOM_CH_HOST; the worker put and erasure cases also need LOOM_BASE_URL."""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import httpx
import pytest

from tests.integration import _copy_vectors
from tests.integration._resources import as_person, unique_org
from tests.unit.embedder_tokens import TokenEmbedder

pytestmark = pytest.mark.usefixtures("ch_target_required")

NS = "handbook"
PERSON = "ana@example.com"
# The documents each write path sends twice.
DOCS = 1000
PATHS = ("upsert", "bulk_add", "sync", "discussion", "worker_put", "ingest", "rechunk")
# The documents a write path has in flight at once.
AT_ONCE = 8
# The statement that looks digests up (`vector_copy.vectors_by_input`), and no other.
LOOKUP = "%AS sha, embedding AS vector%"
# A Drive source whose admin attested its terms keeps its copies, so its writes reuse stored
# vectors; one without is rolling and embeds again.
ATTESTED = {"terms_attestation": {"at": "2026-11-01T00:00:00+00:00", "sha256": "0" * 64}}

Docs = Sequence[tuple[str, str]]
Send = Callable[[int], Awaitable[None]]


def _uri(i: int) -> str:
    return f"doc/{100 * i:06d}/b"


def _text(i: int) -> str:
    """Document `i`: two headed sections, each its own window."""
    return (
        f"# Returns {i}\n\nRefunds for order class {i} are issued within {i % 30} days.\n\n"
        f"# Shipping {i}\n\nParcels of class {i} leave the warehouse in {i % 5} days."
    )


def _docs(n: int) -> list[tuple[str, str]]:
    return [(_uri(i), _text(i)) for i in range(n)]


class _Outcomes:
    """The reuse counter's increments, by (path, outcome)."""

    def __init__(self) -> None:
        self.added: dict[tuple[str, str], int] = {}

    def add(self, amount: int, attributes: dict[str, str] | None = None) -> None:
        at = attributes or {}
        key = (at.get("path", ""), at.get("outcome", ""))
        self.added[key] = self.added.get(key, 0) + amount


@pytest.fixture
async def ch() -> AsyncIterator[Any]:
    from server.core import pg
    from server.core.ch import get_client

    client = get_client()
    await client.connect()
    try:
        yield client
    finally:
        await client.disconnect()
        if pg.enabled():
            await pg.close_pool()


def _serve(monkeypatch: pytest.MonkeyPatch, embedder: TokenEmbedder) -> TokenEmbedder:
    from server.embedding import embedder as served

    monkeypatch.setattr(served, "_cached", embedder)
    return embedder


@pytest.fixture
def embedder(monkeypatch: pytest.MonkeyPatch) -> TokenEmbedder:
    """A counting embedder at the store's width, the embedder of every write here."""
    from server.settings import settings

    return _serve(monkeypatch, TokenEmbedder(limit=8192, dim=settings.embedding_dim))


@pytest.fixture
def reuse(monkeypatch: pytest.MonkeyPatch) -> _Outcomes:
    from server.observability import metrics

    counted = _Outcomes()
    monkeypatch.setattr(metrics, "_embed_reuse", counted)
    monkeypatch.setattr(metrics, "_embed_calls_saved", _Outcomes())
    return counted


async def _another_replica(ch: Any, embedder: TokenEmbedder, reuse: _Outcomes) -> None:
    """What a second replica holds an hour later: no process embedding cache and its own
    connection. The ledgers start empty."""
    from server.embedding import _cache

    _cache.clear_for_model_transition()
    await ch.disconnect()
    await ch.connect()
    embedder.calls.clear()
    reuse.added.clear()


async def _each(docs: Docs, write: Callable[[int, str, str], Awaitable[Any]]) -> None:
    gate = asyncio.Semaphore(AT_ONCE)

    async def one(i: int, uri: str, text: str) -> None:
        async with gate:
            await write(i, uri, text)

    await asyncio.gather(*(one(i, uri, text) for i, (uri, text) in enumerate(docs)))


async def _upsert(org: str, ns: str, docs: Docs, **fields: Any) -> None:
    from server.knowledge.api.models_knowledge import KnowledgeUpsertInput
    from server.knowledge.app import writes

    async def one(i: int, uri: str, text: str) -> None:
        body = KnowledgeUpsertInput(org=org, namespace=ns, source_uri=uri, content=text, **fields)
        assert (await writes.handle_knowledge_upsert(body)).chunks_created

    with as_person(PERSON, org, ns):
        await _each(docs, one)


async def _bulk_add(org: str, ns: str, docs: Docs) -> None:
    from server.knowledge.api.models_knowledge import KnowledgeBulkAddInput
    from server.knowledge.app import writes

    with as_person(PERSON, org, ns):
        for start in range(0, len(docs), 500):
            entries = [{"source_uri": u, "content": t} for u, t in docs[start : start + 500]]
            out = await writes.handle_knowledge_bulk_add(
                KnowledgeBulkAddInput(org=org, namespace=ns, entries=entries)
            )
            assert len(out.written) == len(entries), out


def _meeting(text: str) -> Any:
    """The turn map of a meeting whose turns are `text`'s paragraphs."""
    from server.knowledge.domain.discussion import Turn, TurnMap

    turns, at = [], 0
    for n, paragraph in enumerate(text.split("\n\n")):
        end = at + len(paragraph)
        speaker = paragraph.split(":", 1)[0]
        turns.append(
            Turn(
                turn_id=n + 1,
                speaker=speaker,
                speaker_ref=-1,
                offset_start_ms=None,
                offset_end_ms=None,
                said_at=None,
                char_start=at,
                char_end=end,
                permalink="",
                asr_confidence=None,
            )
        )
        at = end + 2
    return TurnMap(
        kind="meeting",
        item_type="meeting_transcript",
        item_time=None,
        time_precision="section",
        recording_start=None,
        recording_link="",
        topic="Weekly",
        participants=(),
        turns=tuple(turns),
        low_confidence=(),
        confidence_available=False,
    )


def _discussion(i: int) -> str:
    return (
        f"Ana: Refunds for order class {i} are issued within {i % 30} days.\n\n"
        f"Ben: Parcels of class {i} leave the warehouse in {i % 5} days."
    )


async def _sync(org: str, ns: str, docs: Docs, n: int, *, discussion: bool) -> None:
    """The documents as a source's sync writes them, at its revision `n`; a discussion as
    a meeting with its turn map."""
    from server.knowledge.app import source_sync
    from server.knowledge.domain.sources import SYNC_WORKER_ACTOR, KnowledgeSource
    from server.memory.domain.provenance import pipeline_actor

    src = KnowledgeSource(
        org=org,
        namespace=ns,
        name="handbook-sync",
        kind="recording" if discussion else "gdrive",
        source_id=str(uuid.UUID(int=1)),
        kind_options={} if discussion else dict(ATTESTED),
    )

    async def one(i: int, uri: str, text: str) -> None:
        f = {"id": f"item-{i}", "name": f"Page {i}", "modifiedTime": f"2026-01-0{n}T00:00:00Z"}
        assert await source_sync.write_document(
            src,
            f,
            uri,
            text,
            ingested_format="transcript" if discussion else "markdown",
            turn_map=_meeting(text) if discussion else None,
        )

    with pipeline_actor(SYNC_WORKER_ACTOR):
        await _each(docs, one)


async def _held(ch: Any, org: str, ns: str) -> dict[str, tuple[int, int, tuple[str, ...]]]:
    """Each live document's version, and its live chunks' count and models."""
    from server.core.ch import own_write_reads
    from server.knowledge.domain.live_chunks import live_chunk_sql

    params = {"org": org, "ns": ns}
    scope = "org = {org:String} AND namespace = {ns:String}"
    with own_write_reads():
        docs = await ch.query_all(
            f"SELECT source_uri, version FROM loom.documents FINAL WHERE {scope}"
            " AND superseded_at IS NULL",
            params=params,
        )
        chunks = await ch.query_all(
            "SELECT source_uri, count() AS n, arraySort(groupUniqArray(embedding_model)) AS m"
            f" FROM loom.chunks WHERE {scope} AND {live_chunk_sql(namespace='ns')}"
            " GROUP BY source_uri",
            params=params,
        )
    counted = {r["source_uri"]: (int(r["n"]), tuple(r["m"])) for r in chunks}
    return {
        r["source_uri"]: (int(r["version"]), *counted.get(r["source_uri"], (0, ()))) for r in docs
    }


async def _worker_put(request: pytest.FixtureRequest, count: int) -> tuple[str, str, Send]:
    """An org whose worker source is assigned and claimed: the org, the namespace and a
    put of `count` documents as the worker."""
    from server.auth.context import current_auth_var
    from server.auth.jwt import AuthInfo
    from server.knowledge.api.models_source_worker import KnowledgeSourceWorkerPutInput
    from server.knowledge.app import source_worker_turns as turns
    from server.operations.base import Role
    from tests.integration import test_source_worker_turn_ch as worker

    base = request.getfixturevalue("control_plane_url")
    org, token = worker._assigned(
        base,
        request.getfixturevalue("mint_test_token"),
        request.getfixturevalue("ch_client"),
        request.getfixturevalue("worker_source_org"),
        "vector-reuse-put",
    )
    claim = worker._claimed(base, token, org)["claim"]
    auth = AuthInfo(
        subject=worker.WORKER,
        org=org,
        namespaces=(worker.HOME,),
        roles=(Role.WRITER,),
        is_service_account=True,
    )

    async def send(n: int) -> None:
        # A new revision with other tags: the copy is written again, not kept as it is.
        async def one(i: int, uri: str, text: str) -> None:
            upload = worker._upload(f"page-{i}", text, revision=f"r{n}", tags=[f"pass-{n}"])
            body = KnowledgeSourceWorkerPutInput(
                org=org, namespace=worker.HOME, name="notes", claim=claim, **upload
            )
            assert (await turns.handle_knowledge_source_worker_put(body)).status == "stored"

        held = current_auth_var.set(auth)
        try:
            await _each(_docs(count), one)
        finally:
            current_auth_var.reset(held)

    return org, worker.HOME, send


async def _uploaded(org: str, ns: str, data: bytes, name: str) -> str:
    """`data` stored as `knowledge.upload` stores a file, in this process: the HTTP
    route's per-namespace rate would hold hundreds of uploads for minutes. The upload's
    id."""
    from server.core import pg
    from server.knowledge.app import document_rules
    from server.knowledge.app.writes import authorship_of
    from server.knowledge.store import blobs, ingestions, pg_uploads
    from server.settings import settings

    author = authorship_of(
        agent="", session_id="", source_class=None, actor=document_rules.review_actor()
    )
    row = ingestions.upload_row(
        org=org,
        namespace=ns,
        sha256=hashlib.sha256(data).hexdigest(),
        size=len(data),
        filename=name,
        content_type="",
        fmt="markdown",
        author=author,
        ttl_s=settings.knowledge_upload_ttl_seconds,
    )
    await blobs.put(org, ns, data, uploader=author["user_id"])
    await (pg_uploads.insert(row) if pg.enabled() else ingestions.insert_upload(row))
    return str(row["upload_id"])


def _ingest(request: pytest.FixtureRequest, org: str, count: int) -> Send:
    """`count` documents, each uploaded and ingested, its job run as a worker runs one."""
    from server.knowledge.api.models_knowledge import KnowledgeIngestInput
    from server.knowledge.app import ingest_run
    from server.knowledge.app.ingest import handle_knowledge_ingest
    from server.knowledge.store import ingestions

    request.getfixturevalue("reference_extractor")

    async def send(n: int) -> None:
        async def one(i: int, uri: str, text: str) -> None:
            upload_id = await _uploaded(org, NS, text.encode(), f"page-{i}.md")
            asked = KnowledgeIngestInput(org=org, namespace=NS, upload_id=upload_id, source_uri=uri)
            job = await ingestions.get_ingestion(
                org, NS, (await handle_knowledge_ingest(asked)).ingestion_id
            )
            assert job is not None and await ingest_run.take_and_run(job) == "ready"

        with as_person(PERSON, org, NS):
            await _each(_docs(count), one)

    return send


def _send(request: pytest.FixtureRequest, path: str, org: str, count: int) -> tuple[str, str, Send]:
    """The org, the namespace and a send of `count` documents through `path`; its
    argument is the send's number, a new revision for the paths that carry one."""
    from server.cli.ops import rechunk_documents

    docs = _docs(count)

    async def send(n: int) -> None:
        if path == "upsert":
            await _upsert(org, NS, docs)
        elif path == "bulk_add" or (path == "rechunk" and n == 1):
            await _bulk_add(org, NS, docs)
        elif path == "rechunk":
            with as_person(PERSON, org, NS):
                done = await rechunk_documents(org, NS, dry_run=False)
            assert (done.unchanged, done.failed) == (count, []), done
        else:
            talk = path == "discussion"
            sent = [(u, _discussion(i) if talk else t) for i, (u, t) in enumerate(docs)]
            await _sync(org, NS, sent, n, discussion=talk)

    if path == "ingest":
        return org, NS, _ingest(request, org, count)
    return org, NS, send


@pytest.mark.parametrize("path", PATHS)
async def test_reuse_every_path(
    ch: Any,
    embedder: TokenEmbedder,
    reuse: _Outcomes,
    request: pytest.FixtureRequest,
    path: str,
) -> None:
    """Fails when a write path's re-send of unchanged documents from another replica
    calls the embedder, reuses fewer windows than they hold, or writes no new version; a
    re-chunk leaves them as they are, with no lookup and no version."""
    if path == "worker_put":
        org, ns, send = await _worker_put(request, DOCS)
    else:
        org, ns, send = _send(request, path, unique_org("vector-reuse"), DOCS)
    await send(1)
    first = await _held(ch, org, ns)
    assert len(first) == DOCS and embedder.calls
    windows = sum(n for _, n, _ in first.values())
    await _another_replica(ch, embedder, reuse)
    await send(2)
    assert embedder.calls == []
    again = await _held(ch, org, ns)
    if path == "rechunk":
        assert (reuse.added, again) == ({}, first)
        return
    assert reuse.added == {(path, "hit"): windows}
    assert {u: n for u, (_, n, _) in again.items()} == {u: n for u, (_, n, _) in first.items()}
    assert all(again[u][0] > v for u, (v, _, _) in first.items()), "a write was skipped"


def _sections(edited: int = 0) -> str:
    """20 headed sections, each well under a window; section `edited` says another thing."""
    return "\n\n".join(
        f"# Rule {n}\n\nOrders of class {n} are "
        + ("reviewed by a person" if n == edited else "refunded within 14 days")
        + "."
        for n in range(1, 21)
    )


async def test_edit_one_chunk_embeds_one(
    ch: Any, embedder: TokenEmbedder, reuse: _Outcomes
) -> None:
    """Fails when an edit of one section of a 20-window document embeds another window."""
    org, uri = unique_org("vector-reuse-edit"), "doc://refund-rules.md"
    fixed = {"title": "Refund rules", "description": "How orders are refunded."}
    await _upsert(org, NS, [(uri, _sections())], **fixed)
    assert (await _held(ch, org, NS))[uri][1] == 20
    await _another_replica(ch, embedder, reuse)
    await _upsert(org, NS, [(uri, _sections(edited=11))], **fixed)
    [[embedded]] = embedder.calls
    assert "Orders of class 11 are reviewed by a person." in embedded
    assert reuse.added == {("upsert", "hit"): 19, ("upsert", "miss"): 1}


async def test_model_change_never_reuses(
    ch: Any, embedder: TokenEmbedder, reuse: _Outcomes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a write under another model of the same width reuses a vector the first
    model computed, or stores its windows under the first model's name."""
    org, docs = unique_org("vector-reuse-model"), _docs(3)
    await _upsert(org, NS, docs)
    first = sorted(text for call in embedder.calls for text in call)
    other = _serve(monkeypatch, TokenEmbedder(limit=8192, dim=embedder.dim))
    other.model_name = "token-test-embedder-next"
    await _another_replica(ch, embedder, reuse)
    await _upsert(org, NS, docs)
    assert sorted(text for call in other.calls for text in call) == first
    assert {models for _, _, models in (await _held(ch, org, NS)).values()} == {(other.model_name,)}
    assert reuse.added == {("upsert", "miss"): len(first)}


async def test_no_namespace_or_org_reuses_anothers_vectors(
    ch: Any, embedder: TokenEmbedder, reuse: _Outcomes
) -> None:
    """Fails when another namespace of the org, or another org, reuses a vector this
    namespace stored."""
    org, docs = unique_org("vector-reuse-tenant"), _docs(3)
    await _upsert(org, NS, docs)
    for where in ((org, "handbook-b"), (unique_org("vector-reuse-tenant"), NS)):
        await _another_replica(ch, embedder, reuse)
        await _upsert(*where, docs)
        assert sum(map(len, embedder.calls)) == 6, where
        assert reuse.added == {("upsert", "miss"): 6}, where


async def test_only_a_live_stored_vector_is_reused(
    ch: Any,
    embedder: TokenEmbedder,
    reuse: _Outcomes,
    control_plane_url: str,
    mint_test_token: Any,
) -> None:
    """Fails when a write reuses the vector of a deleted document, of a held chunk (a
    placeholder vector, no width) or of a namespace erased since."""
    from server.core.ch import own_write_reads
    from server.knowledge.api.models_knowledge import KnowledgeDeleteInput
    from server.knowledge.app import writes
    from server.knowledge.domain.live_chunks import live_chunk_sql

    org = unique_org("vector-reuse-live")
    [(uri, text)] = _docs(1)

    async def written_again(at: str) -> None:
        await _another_replica(ch, embedder, reuse)
        await _upsert(org, NS, [(at, text)])
        assert sum(map(len, embedder.calls)) == 2, at
        assert reuse.added == {("upsert", "miss"): 2}, at

    async def deleted(at: str) -> None:
        with as_person(PERSON, org, NS):
            gone = await writes.handle_knowledge_delete(
                KnowledgeDeleteInput(org=org, namespace=NS, source_uri=at)
            )
        assert gone.deleted

    await _upsert(org, NS, [(uri, text)])
    await deleted(uri)
    await written_again(uri)

    # A held chunk: each live window's row with no vector, as a write that could not embed
    # it stores one (a width of 0 over the full-width zero placeholder), at another
    # address; the document itself is deleted. The inner query filters on the stored
    # address, which the outer one's REPLACE would shadow.
    await ch.execute(
        "INSERT INTO loom.chunks SELECT * REPLACE ('doc/held' AS source_uri, 0 AS embedding_dim,"
        " arrayMap(x -> x * 0, embedding) AS embedding) FROM (SELECT * FROM loom.chunks"
        " WHERE org = {org:String} AND namespace = {ns:String} AND source_uri = {uri:String}"
        f" AND {live_chunk_sql(namespace='ns')})",
        params={"org": org, "ns": NS, "uri": uri},
    )
    with own_write_reads():
        [held] = await ch.query_all(
            "SELECT count() AS n FROM loom.chunks WHERE org = {org:String}"
            " AND namespace = {ns:String} AND source_uri = 'doc/held' AND embedding_dim = 0"
            " AND doc_superseded_at IS NULL",
            params={"org": org, "ns": NS},
        )
    assert held["n"] == 2, held
    await deleted(uri)
    await written_again("doc/other")

    admin = mint_test_token(org=org, namespaces=["*"], roles=["org_admin", "admin", "writer"])
    async with httpx.AsyncClient(base_url=control_plane_url, timeout=120) as c:
        erased = await c.post(
            "/v1/erasure.request",
            json={"org": org, "scope_type": "namespace", "scope_value": NS, "requester": PERSON},
            headers={"Authorization": f"Bearer {admin}"},
        )
    assert erased.status_code == 200 and erased.json()["status"] == "completed", erased.text
    await written_again("doc/other")


async def test_a_resend_reuses_the_copys_vectors_and_no_retired_one(
    ch: Any, embedder: TokenEmbedder, reuse: _Outcomes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A re-send of unchanged documents from another replica calls the embedder for none
    of their windows, each lookup reading the copy; once an edit retires a document's
    version, its old text written at another address is embedded again: only the retired
    version's copy rows hold it. Fails when a lookup reads the chunks, misses a window the
    copy holds, or reuses a retired version's vector."""
    from server.knowledge.store import vector_copy as copy_repo

    org, docs = unique_org("vector-reuse-copy"), _docs(6)
    read_from: list[bool] = []
    unread = copy_repo.vectors_by_input

    async def lookup(*args: Any, from_copy: bool, **kw: Any) -> Any:
        read_from.append(from_copy)
        return await unread(*args, from_copy=from_copy, **kw)

    monkeypatch.setattr(copy_repo, "vectors_by_input", lookup)
    await _upsert(org, NS, docs)
    windows = sum(n for _, n, _ in (await _held(ch, org, NS)).values())
    assert windows == 2 * len(docs)
    await _another_replica(ch, embedder, reuse)
    read_from.clear()
    await _upsert(org, NS, docs)
    assert embedder.calls == [] and reuse.added == {("upsert", "hit"): windows}
    assert read_from and all(read_from)

    (uri, text), edited = docs[0], _text(0).replace("Refunds", "Credits")
    await _upsert(org, NS, [(uri, edited)])
    await _another_replica(ch, embedder, reuse)
    await _upsert(org, NS, [("doc/elsewhere/b", text)])
    # The second window's text is the edit's too, so it is reused; the first is embedded.
    assert [len(call) for call in embedder.calls] == [1]
    assert "Refunds for order class 0" in embedder.calls[0][0]
    assert reuse.added == {("upsert", "hit"): 1, ("upsert", "miss"): 1}


@contextmanager
def _tagged(tag: str) -> Iterator[str]:
    from server.core.ch import query_tag

    with query_tag(tag):
        yield tag


def _lookups(ch_client: Any, tag: str) -> list[tuple[bool, int, int]]:
    """Each lookup statement sent under `tag`, in order: whether it read the listed
    addresses (else it probed the namespace), its rows read, the side table's too, and
    its error code, 0 when it finished."""
    ch_client.command("SYSTEM FLUSH LOGS query_log")
    rows = ch_client.query(
        "SELECT position(query, 'FROM listed') > 0, read_rows, exception_code"
        " FROM system.query_log WHERE event_date >= yesterday() AND type != 'QueryStart'"
        " AND startsWith(log_comment, {tag:String}) AND query LIKE {lookup:String}"
        " ORDER BY event_time_microseconds",
        parameters={"tag": tag, "lookup": LOOKUP},
    ).result_rows
    return [(bool(listed), int(read), int(code)) for listed, read, code in rows]


def _vectors_read(ch_client: Any, tag: str) -> set[str]:
    """The tables whose vectors the lookup statements sent under `tag` read, as the query
    log names them (`_copy_vectors.logged`)."""
    ch_client.command("SYSTEM FLUSH LOGS query_log")
    rows = ch_client.query(
        "SELECT DISTINCT arrayJoin(arrayFilter(c -> endsWith(c, '.embedding'), columns))"
        " FROM system.query_log WHERE event_date >= yesterday() AND type = 'QueryFinish'"
        " AND startsWith(log_comment, {tag:String}) AND query LIKE {lookup:String}",
        parameters={"tag": tag, "lookup": LOOKUP},
    ).result_rows
    return {column.removesuffix(".embedding") for (column,) in rows}


async def _namespace_rows(ch: Any, org: str, table: str) -> int:
    """The rows of `table` in `NS` of `org`."""
    row = await ch.query_one(
        f"SELECT count() AS n FROM {table} WHERE org = {{org:String}} AND namespace = {{ns:String}}",
        params={"org": org, "ns": NS},
    )
    return int(row["n"])


@pytest.fixture
async def seeded_org(ch: Any) -> AsyncIterator[str]:
    """The org a rows-read case seeds other addresses' rows into (`_seed`; theirs end in
    `/a`). They leave both tables when the case ends: about 600 MB of vectors that every
    later merge of their parts would otherwise read on this server."""
    org = unique_org("vector-reuse-rows")
    yield org
    seeded, params = "org = {org:String} AND endsWith(source_uri, '/a')", {"org": org}
    for table in ("loom.chunks", "loom.chunk_supersessions", "loom.chunk_ivf"):
        await ch.execute(
            f"ALTER TABLE {table} DELETE WHERE {seeded}",
            params=params,
            settings={"mutations_sync": 2},
        )
        [left] = await ch.query_all(
            f"SELECT count() AS n FROM {table} WHERE {seeded}", params=params
        )
        assert left["n"] == 0, table


async def _seed(ch: Any, org: str, ns: str, embedder: TokenEmbedder, *, clusters: int = 1) -> None:
    """100,000 chunk rows of other addresses under the embedder's model, one an address
    (`doc/<n>/a`, so `_uri(i)` sorts between two of them), over three months of parts,
    their copy rows, spread over `clusters` clusters of the copy's sort key, and 1,000,000
    retired ingestions of those addresses."""
    params = {"org": org, "ns": ns, "em": embedder.model_name, "dim": embedder.dim}
    await ch.execute(
        "INSERT INTO loom.chunks (org, namespace, embedding_model, embedding_dim, source_uri,"
        " chunk_idx, doc_version, content, embed_input_sha256, embedding, created_at)"
        " SELECT {org:String}, {ns:String}, {em:String}, {dim:UInt16},"
        " concat('doc/', leftPad(toString(number), 6, '0'), '/a'), 0, 1, 'Seeded text.',"
        " lower(hex(SHA256(toString(number)))), arrayWithConstant({dim:UInt16}, 0.),"
        " now() - toIntervalDay(30 * intDiv(number, 25000)) FROM numbers(100000)",
        params=params,
        # Blocks of 8,192 rows bound the insert's memory to about 300 MiB, half what
        # blocks of 16,384 take; each part holds a range of addresses, so an address is in
        # one part.
        settings={
            "max_block_size": 8192,
            "min_insert_block_size_rows": 8192,
            "min_insert_block_size_bytes": 0,
        },
    )
    await ch.execute(
        "INSERT INTO loom.chunk_supersessions (org, namespace, embedding_model, source_uri,"
        " doc_version, superseded_at) SELECT {org:String}, {ns:String}, {em:String},"
        " concat('doc/', leftPad(toString(intDiv(number, 10)), 6, '0'), '/a'),"
        " number % 10 + 2, now() FROM numbers(1000000)",
        params=params,
    )
    await ch.execute(
        "INSERT INTO loom.chunk_ivf (org, namespace, embedding_model, set_id, cid, band,"
        " source_uri, chunk_idx, doc_version, hidden, agent, user_id, session_id,"
        " label_set_id, reach_removed, embed_input_sha256, embedding)"
        " SELECT org, namespace, embedding_model, 0,"
        " toUInt32(cityHash64(source_uri) % {clusters:UInt32}), 0, source_uri, chunk_idx,"
        " doc_version, hidden, agent, user_id, session_id, label_set_id, reach_removed,"
        " embed_input_sha256, embedding FROM loom.chunks"
        " WHERE org = {org:String} AND namespace = {ns:String}",
        params={**params, "clusters": clusters},
        settings={
            "max_block_size": 8192,
            "min_insert_block_size_rows": 8192,
            "min_insert_block_size_bytes": 0,
        },
    )


@pytest.mark.parametrize("clusters", [1, 32], ids=["copy", "clustered-copy"])
async def test_lookup_rows_read(
    ch: Any,
    ch_client: Any,
    embedder: TokenEmbedder,
    reuse: _Outcomes,
    seeded_org: str,
    monkeypatch: pytest.MonkeyPatch,
    clusters: int,
) -> None:
    """Fails when the lookup reads the namespace instead of the write's addresses: a first
    write of new documents that sends a lookup, a re-send whose statement reads more than
    its own addresses' granules or probes the namespace, an edit's probe that reads past
    the granules the bloom filter keeps, a moved text the probe does not find, or a probe
    past its row bound that reads a granule or fails the write.

    The namespace holds 100,000 other chunk rows under the model, one an address, each
    written address sorting between two of them, over three months of parts, and
    1,000,000 retired ingestions of those addresses. The lookups read the coded copy,
    which holds every one of those rows, in one cluster or spread over 32 (`clusters`),
    and every row the writes add."""
    from server.core.ch_errors import TOO_MANY_ROWS_CODE
    from server.knowledge.app.vector_reuse import PROBE_MAX
    from server.knowledge.store import vector_copy as copy_repo

    org = seeded_org
    await _seed(ch, org, NS, embedder, clusters=clusters)
    docs = _docs(DOCS)
    assert 2 * DOCS > PROBE_MAX
    with _tagged(f"reuse-first-{org}") as first:
        await _bulk_add(org, NS, docs)
    assert _lookups(ch_client, first) == []

    with _tagged(f"reuse-ten-{org}") as ten:
        await _bulk_add(org, NS, docs[:10])
    [(listed, read, code)] = _lookups(ch_client, ten)
    # The ten addresses sort together: at most two granules of each table around them,
    # and the 1,000-row part the first call wrote them in. A read that skipped the address
    # term would take the 100,000 seeded chunk rows.
    assert listed and code == 0 and read <= 2 * 2 * 8192 + 1000, read
    assert _vectors_read(ch_client, ten) == {_copy_vectors.logged("loom.chunk_ivf")}

    with _tagged(f"reuse-all-{org}") as every:
        await _bulk_add(org, NS, docs)
    # One statement a call of 500 entries, and no probe. Its 500 addresses lie across the
    # namespace, so each reads the namespace's copy rows under the model and the side
    # table's around its addresses, and no more: the failure-and-recovery page gives what
    # the copy reads over more clusters.
    held = await _namespace_rows(ch, org, "loom.chunk_ivf")
    held += await _namespace_rows(ch, org, "loom.chunk_supersessions")
    lookups = _lookups(ch_client, every)
    assert [(listed, code) for listed, _, code in lookups] == [(True, 0)] * 2
    assert all(read <= held for _, read, _ in lookups), (lookups, held)

    await _another_replica(ch, embedder, reuse)
    with _tagged(f"reuse-edit-{org}") as edit:
        await _bulk_add(org, NS, [(_uri(7), _text(7).replace("leave", "leaves"))])
    assert [len(call) for call in embedder.calls] == [1]
    [(listed, _, _), (probed, read, code)] = _lookups(ch_client, edit)
    # Of the namespace's 1,100,000 rows, the granules the bloom filter keeps.
    assert listed and not probed and code == 0 and read < 100_000, read

    # A document's text written at a new address: the probe finds its windows at the old.
    await _another_replica(ch, embedder, reuse)
    with _tagged(f"reuse-moved-{org}") as moved:
        await _bulk_add(org, NS, [("doc/moved/b", _text(6))])
    assert embedder.calls == [] and reuse.added == {("bulk_add", "hit"): 2}
    [(probed, read, code)] = _lookups(ch_client, moved)
    assert not probed and code == 0 and read <= copy_repo.PROBE_ROWS_READ, read
    assert _vectors_read(ch_client, moved) == {_copy_vectors.logged("loom.chunk_ivf")}

    # Where the probe would read past its bound it stops before reading a granule, finds
    # nothing and fails nothing: the windows are embedded.
    monkeypatch.setattr(copy_repo, "PROBE_ROWS_READ", 100)
    await _another_replica(ch, embedder, reuse)
    with _tagged(f"reuse-bound-{org}") as bound:
        await _bulk_add(org, NS, [("doc/moved/c", _text(6))])
    assert sum(map(len, embedder.calls)) == 2 and reuse.added == {("bulk_add", "miss"): 2}
    assert _lookups(ch_client, bound) == [(False, 0, TOO_MANY_ROWS_CODE)]


# An item of more windows than the namespace-wide probe takes, its address sorting
# between two of `_seed`'s, and the title and description every source gives it.
ITEM_WINDOWS = 40
ADDRESS = _uri(500)
TITLE, DESCRIPTION = "Returns handbook", "How orders are refunded."


def _item(n: int = 0) -> str:
    """Item `n`: `ITEM_WINDOWS` headed sections, each its own window."""
    return "\n\n".join(
        f"# Rule {k} of {n}\n\nOrders of class {k} in group {n} are refunded within {k} days."
        for k in range(ITEM_WINDOWS)
    )


async def _mirror(org: str, ns: str, mirror: str = "") -> str:
    """A mirror of `ns` (`mirror`, else a new name), in the registry where the storage
    authority keeps it."""
    from server.core.naming import new_mirror_name
    from server.knowledge.store import mirrors

    mirror = mirror or new_mirror_name()
    await mirrors.add_mirror(org, ns, mirror)
    return mirror


async def _registered(org: str, ns: str, mirror: str, name: str) -> Any:
    """An active mirrored source `name` of `ns` whose copies live in `mirror`, in the
    registry where the storage authority keeps it."""
    from datetime import UTC, datetime

    from server.knowledge.domain.sources import KnowledgeSource
    from server.knowledge.store import sources

    src = KnowledgeSource(
        org=org,
        namespace=ns,
        name=name,
        kind="gdrive",
        kind_options=dict(ATTESTED),
        source_id=str(uuid.uuid4()),
        created_at=datetime.now(UTC).replace(microsecond=0),
        items=[{"type": "file", "id": "synthetic-file"}],
        access="mirrored",
        active=True,
        mirror=mirror,
    )
    await sources.insert_source(src)
    return src


async def _write_copy(src: Any, address: str, text: str) -> None:
    """The item at `address` as `src`'s sync writes its copy into the mirror, titled and
    described as every source gives it."""
    from server.knowledge.app import source_sync
    from server.knowledge.domain.access_list import AccessList
    from server.knowledge.domain.sources import SYNC_WORKER_ACTOR, mirror_uri
    from server.memory.domain.provenance import pipeline_actor

    f = {"id": address, "name": TITLE, "modifiedTime": "2026-01-01T00:00:00Z"}
    with pipeline_actor(SYNC_WORKER_ACTOR):
        assert await source_sync.write_document(
            src,
            f,
            mirror_uri(address, src.source_id),
            text,
            ingested_format="markdown",
            permissions=AccessList(emails=(PERSON,)),
            description=DESCRIPTION,
        )


async def _copy_chunks(ch: Any, org: str, mirror: str, uri: str) -> list[tuple[str, Any]]:
    """The copy's live chunks at `uri`, in order: each embedding input's digest and its
    vector."""
    from server.core.ch import own_write_reads
    from server.knowledge.domain.live_chunks import live_chunk_sql

    with own_write_reads():
        rows = await ch.query_all(
            "SELECT embed_input_sha256 AS sha, embedding FROM loom.chunks"
            " WHERE org = {org:String} AND namespace = {ns:String} AND source_uri = {uri:String}"
            f" AND {live_chunk_sql(namespace='ns')} ORDER BY chunk_idx",
            params={"org": org, "ns": mirror, "uri": uri},
        )
    return [(r["sha"], list(r["embedding"])) for r in rows]


async def test_mirror_copies_share_vectors(
    ch: Any, ch_client: Any, embedder: TokenEmbedder, reuse: _Outcomes
) -> None:
    """Fails when a source's first copy of an item another source of the mirror already
    stored embeds a window, however many it misses, stores another vector than the other
    copy's, or is read in more than one by-address statement or by a namespace-wide probe;
    or when a bulk write's new entries miss the copies the other source keeps. Named in the
    Postgres job too: the registry is read where the storage authority keeps it."""
    from server.knowledge.api.models_knowledge import KnowledgeBulkAddInput
    from server.knowledge.app import writes
    from server.knowledge.app.vector_reuse import PROBE_MAX
    from server.knowledge.domain.sources import mirror_uri

    org = unique_org("vector-reuse-mirror")
    mirror = await _mirror(org, NS)
    first = await _registered(org, NS, mirror, "drive-a")
    await _write_copy(first, ADDRESS, _item())
    assert sum(map(len, embedder.calls)) == ITEM_WINDOWS > PROBE_MAX
    # Added after the first source's write, as a second source that reaches the item is.
    second = await _registered(org, NS, mirror, "drive-b")
    await _another_replica(ch, embedder, reuse)
    with _tagged(f"reuse-copy-{org}") as tag:
        await _write_copy(second, ADDRESS, _item())
    assert embedder.calls == [] and reuse.added == {("sync", "hit"): ITEM_WINDOWS}
    copied = await _copy_chunks(ch, org, mirror, mirror_uri(ADDRESS, second.source_id))
    assert len(copied) == ITEM_WINDOWS
    assert copied == await _copy_chunks(ch, org, mirror, mirror_uri(ADDRESS, first.source_id))
    assert [(listed, code) for listed, _, code in _lookups(ch_client, tag)] == [(True, 0)]

    # The bulk path: three items the first source holds, none of them the second's yet.
    items = [(_uri(600 + n), _item(n)) for n in range(1, 4)]
    for address, text in items:
        await _write_copy(first, address, text)
    await _another_replica(ch, embedder, reuse)
    entries = [
        {
            "source_uri": mirror_uri(address, second.source_id),
            "content": text,
            "title": TITLE,
            "description": DESCRIPTION,
        }
        for address, text in items
    ]
    with as_person(PERSON, org, mirror), _tagged(f"reuse-copy-bulk-{org}") as bulk:
        out = await writes.handle_knowledge_bulk_add(
            KnowledgeBulkAddInput(org=org, namespace=mirror, entries=entries)
        )
    assert len(out.written) == len(items), out
    assert embedder.calls == [] and reuse.added == {("bulk_add", "hit"): 3 * ITEM_WINDOWS}
    assert [(listed, code) for listed, _, code in _lookups(ch_client, bulk)] == [(True, 0)]


async def test_mirror_copy_rows_read(
    ch: Any, ch_client: Any, embedder: TokenEmbedder, reuse: _Outcomes, seeded_org: str
) -> None:
    """Fails when the read of a mirror's copies reads past their own range: in a mirror
    whose other addresses hold `_seed`'s rows, sorted around the item's copies, a second
    source's first copy reads more than the first copy's rows and two granules of each
    table."""
    org = seeded_org
    mirror = await _mirror(org, NS)
    await _seed(ch, org, mirror, embedder)
    first = await _registered(org, NS, mirror, "drive-a")
    await _write_copy(first, ADDRESS, _item())
    second = await _registered(org, NS, mirror, "drive-b")
    await _another_replica(ch, embedder, reuse)
    with _tagged(f"reuse-copy-rows-{org}") as tag:
        await _write_copy(second, ADDRESS, _item())
    assert embedder.calls == []
    [(listed, read, code)] = _lookups(ch_client, tag)
    # A read that skipped the address term would take the 100,000 seeded chunk rows.
    assert listed and code == 0 and read <= ITEM_WINDOWS + 2 * 2 * 8192, read


async def test_vectors_stay_in_their_namespace(
    ch: Any,
    ch_client: Any,
    embedder: TokenEmbedder,
    reuse: _Outcomes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when a by-address read takes a vector from another namespace, mirror or org.
    The same item, titled and described alike, is written where the read lists the first
    source's copy URI, whose vectors only the first mirror holds: in a namespace that is
    no mirror, over its own document at that URI, and in another namespace's mirror and
    another org of the same names, whose registry is made to name the first source too.
    Each embeds every window after one by-address statement. Fails as well when a
    mirror's registry read names another namespace's or org's sources."""
    from server.knowledge.app import vector_reuse
    from server.knowledge.domain.sources import mirror_uri

    org = unique_org("vector-reuse-apart")
    mirror = await _mirror(org, NS)
    first = await _registered(org, NS, mirror, "drive-a")
    await _write_copy(first, ADDRESS, _item())
    held = mirror_uri(ADDRESS, first.source_id)

    def listed_and_missed(tag: str, path: str) -> None:
        assert reuse.added == {(path, "miss"): ITEM_WINDOWS}, tag
        assert [(listed, code) for listed, _, code in _lookups(ch_client, tag)] == [(True, 0)]

    # A namespace that is no mirror: its live document at `held` is another item.
    plain = "handbook-b"
    await _upsert(org, plain, [(held, _item(9))], title=TITLE, description=DESCRIPTION)
    await _another_replica(ch, embedder, reuse)
    with _tagged(f"reuse-apart-plain-{org}") as tag:
        await _upsert(org, plain, [(held, _item())], title=TITLE, description=DESCRIPTION)
    listed_and_missed(tag, "upsert")

    # Another namespace's mirror, and another org with the same namespace and mirror names.
    other = await _mirror(org, "handbook-c")
    apart = await _registered(org, "handbook-c", other, "drive-c")
    elsewhere = unique_org("vector-reuse-apart")
    await _mirror(elsewhere, NS, mirror)
    stranger = await _registered(elsewhere, NS, mirror, "drive-a")
    registrations = vector_reuse._registrations

    async def and_first(*scope: str) -> list[str]:
        return [first.source_id, *await registrations(*scope)]

    monkeypatch.setattr(vector_reuse, "_registrations", and_first)
    for src, where in ((apart, "mirror"), (stranger, "org")):
        await _another_replica(ch, embedder, reuse)
        with _tagged(f"reuse-apart-{where}-{org}") as tag:
            await _write_copy(src, ADDRESS, _item())
        listed_and_missed(tag, "sync")
    assert await registrations(org, other) == [apart.source_id]
    assert await registrations(elsewhere, mirror) == [stranger.source_id]
    assert await registrations(org, mirror) == [first.source_id]
