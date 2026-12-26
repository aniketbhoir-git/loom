"""The exact-identifier reads.

A cosine-ordered `find_by_identifier` is one keyed FINAL re-read whose
identity pass (no FINAL, no vector) is its subquery; the length and recency
orders are one plain statement, and `find_chunks_by_identifier` reads its
matches under FINAL keyed to a subquery's identities. The fake
below holds a small versioned table and answers each statement shape from
it, so the state filters and the FINAL semantics (a superseded or
tombstoned version never resurrects) are checked against the rows a plain
FINAL read of the table would serve."""

from __future__ import annotations

import asyncio
import math
from typing import Any

import pytest

from server.memory import store as memory_repo
from tests.unit.clickhouse_local import CLICKHOUSE, LocalCH, ddl_less_vector_codec

QV = [1.0, 0.0, 0.0]


def _row(key: str, sess: str, text: str, vec: list[float], **over: Any) -> dict[str, Any]:
    r = {
        "org": "o",
        "namespace": "n",
        "agent": "bot",
        "user_id": "-",
        "session_id": sess,
        "scope": "private",
        "embedding_model": "m",
        "memory_key": key,
        "memory_type": "semantic",
        "content_excerpt": text,
        "embedding": vec,
        "status": "active",
        "tombstoned_at": None,
        "expires_at": None,
        "version": 1,
        "created_at": "2026-09-01 00:00:00",
        "valid_at": "2026-09-01 00:00:00",
    }
    r.update(over)
    return r


def _dist(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return 1.0 - dot / (na * nb)


_IDENTITY = (
    "org",
    "namespace",
    "agent",
    "user_id",
    "session_id",
    "scope",
    "embedding_model",
    "memory_key",
)


class _TableCH:
    """Answers the fact statement shapes from an in-memory versioned table."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def _matches(self, r: dict[str, Any], params: dict[str, Any]) -> bool:
        # The namespace condition comes from `label_scope.where`, which binds a single
        # target as `ls_t0`.
        if (
            r["org"] != params["org"]
            or r["namespace"] != params["ls_t0"]
            or r["scope"] != params["scope"]
        ):
            return False
        if "agent" in params and r["agent"] != params["agent"]:
            return False
        if r["tombstoned_at"] is not None or r["status"] not in (
            "active",
            "duplicate",
            "conflicted",
        ):
            return False
        ids = [v for k, v in params.items() if k.startswith("id")]
        return any(i in r["content_excerpt"] for i in ids)

    def _final(self) -> list[dict[str, Any]]:
        latest: dict[tuple[Any, ...], dict[str, Any]] = {}
        for r in self.rows:
            k = tuple(r[c] for c in _IDENTITY)
            if k not in latest or r["version"] > latest[k]["version"]:
                latest[k] = r
        return list(latest.values())

    @staticmethod
    def _project(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "memory_key": r["memory_key"],
            "memory_type": r["memory_type"],
            "content_excerpt": r["content_excerpt"],
            "created_at": r["created_at"],
            "valid_at": r["valid_at"],
        }

    async def query_all(
        self, sql: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        params = params or {}
        self.calls.append((sql, params))
        # the identity subquery is a superset of the FINAL matches, so the keyed
        # read serves exactly the FINAL rows that match the predicate
        rows = [r for r in self._final() if self._matches(r, params)]
        if "qv" in params:
            rows.sort(key=lambda r: _dist(r["embedding"], params["qv"]))
        else:
            rows.sort(key=lambda r: -len(r["content_excerpt"]))
        return [self._project(r) for r in rows[: int(params["lim"])]]


def _table() -> list[dict[str, Any]]:
    return [
        _row("k1", "s1", "PR 117947 merged", [1.0, 0.1, 0.0]),
        _row("k2", "s1", "issue 117947 triage", [0.0, 1.0, 0.0]),
        _row("k3", "s2", "117947 CI failure", [0.9, 0.0, 0.4]),
        _row("k4", "s2", "unrelated", [1.0, 0.0, 0.0]),
        # k5: an old version cites the number, the current one does not — must not resurrect
        _row("k5", "s3", "117947 old text", [1.0, 0.0, 0.0], version=1),
        _row("k5", "s3", "rewritten", [1.0, 0.0, 0.0], version=2),
        # k6: current version tombstoned
        _row(
            "k6",
            "s3",
            "117947 gone",
            [1.0, 0.0, 0.0],
            version=2,
            tombstoned_at="2026-09-02 00:00:00",
        ),
        _row("k6", "s3", "117947 gone", [1.0, 0.0, 0.0], version=1),
        # k7: two versions, both cite it; the newest is what FINAL serves
        _row("k7", "s4", "117947 v1", [0.99, 0.0, 0.1], version=1),
        _row("k7", "s4", "117947 v2", [0.99, 0.0, 0.1], version=2),
    ]


def _run(ch: Any, **kw: Any) -> list[dict[str, Any]]:
    async def go() -> list[dict[str, Any]]:
        return await memory_repo.find_by_identifier(
            org="o",
            namespace="n",
            identifiers=["117947"],
            limit=3,
            query_embedding=QV,
            scope="private",
            agent="bot",
            ch=ch,
            **kw,
        )

    return asyncio.run(go())


def test_the_cosine_read_is_one_keyed_final_statement() -> None:
    ch = _TableCH(_table())
    got = _run(ch)
    assert [r["memory_key"] for r in got] == ["k1", "k7", "k3"]
    assert "117947 v2" in got[1]["content_excerpt"], "the current version, not the superseded one"
    assert len(ch.calls) == 1
    sql, params = ch.calls[0]
    assert "FROM loom.memory_embeddings FINAL" in sql and "arrayZip" not in sql
    assert sql.count("position(content_excerpt, {id0:String}) > 0") == 2, (
        "predicate inside and outside"
    )
    assert "SELECT DISTINCT org, namespace, agent, user_id, session_id" in sql
    assert "optimize_move_to_prewhere_if_final = 1" in sql and "use_skip_indexes = 0" in sql
    assert "ORDER BY cosineDistance(embedding, {qv:Array(Float32)}) ASC" in sql


def test_the_keyed_read_keeps_every_state_and_identity_filter_on_both_sides() -> None:
    ch = _TableCH(_table())
    _run(ch, user_id="u1")
    sql, params = ch.calls[0]
    for clause in (
        "(namespace = {ls_t0:String})",
        "scope = {scope:String}",
        "agent = {agent:String}",
        "user_id = {user_id:String}",
        "tombstoned_at IS NULL",
        "status IN ('active', 'duplicate', 'conflicted')",
        "(expires_at IS NULL OR expires_at > now())",
        "position(content_excerpt, {id0:String}) > 0",
    ):
        assert sql.count(clause) == 2, clause
    assert params["user_id"] == "u1" and params["agent"] == "bot"


def test_reads_without_a_vector_keep_one_plain_statement() -> None:
    """The length and recency orders never touch `embedding`; nothing to key."""

    class _CH:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def query_all(
            self, sql: str, params: dict[str, Any] | None = None
        ) -> list[dict[str, Any]]:
            self.calls.append(sql)
            return []

    ch = _CH()
    asyncio.run(
        memory_repo.find_by_identifier(org="o", namespace="n", identifiers=["117947"], ch=ch)
    )
    asyncio.run(
        memory_repo.find_by_identifier(
            org="o",
            namespace="n",
            identifiers=["117947"],
            ch=ch,
            query_embedding=QV,
            order="recency",
        )
    )
    assert len(ch.calls) == 2
    for sql in ch.calls:
        assert "FROM loom.memory_embeddings FINAL" in sql
        assert "SELECT DISTINCT" not in sql and "SETTINGS" not in sql and "PREWHERE" not in sql
    assert "length(content_excerpt) DESC" in ch.calls[0] and "valid_at DESC" in ch.calls[1]


class _SQLCH:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def query_all(
        self, sql: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        self.calls.append((sql, params or {}))
        return []


def _chunks(**kw: Any) -> str:
    ch = _SQLCH()
    asyncio.run(
        memory_repo.find_chunks_by_identifier(
            org="o",
            namespace="n",
            identifiers=["117947"],
            limit=4,
            scope="private",
            agent="bot",
            ch=ch,
            **kw,
        )
    )
    return ch.calls[0][0]


def test_chunk_read_collapses_versions_across_partitions() -> None:
    """A chunk's versions can sit in two monthly partitions (retired in a
    later month than it was written), which merges never collapse, so the
    read is one statement under FINAL keyed to the identities a subquery
    without FINAL finds (the planner moves the predicate ahead of the vector
    there): a retired chunk's tombstone wins and its text is never served."""
    sql = _chunks(query_embedding=QV, markers=["root cause"])
    assert "PREWHERE" not in sql and "arrayZip" not in sql
    assert "FROM loom.memory_chunks FINAL" in sql
    assert (
        "(org, namespace, session_id, chunk_index, content_sha256) IN (\n"
        "              SELECT DISTINCT org, namespace, session_id, chunk_index, content_sha256 "
        "FROM loom.memory_chunks WHERE org = {org:String}"
    ) in sql
    assert "position(content, {id0:String}) > 0" in sql
    assert "multiSearchAnyCaseInsensitive(content, {marks:Array(String)}) > 0" in sql
    assert "ORDER BY cosineDistance(embedding, {qv:Array(Float32)}) ASC" in sql


class _ChunksThenParents:
    """Answers a chunk read with `chunks` and a parent read with the classes `classes`
    names per parent key, and whether one of its rows is an `external` row nobody attested
    (a key of `unattested`), recording every statement."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        classes: dict[str, list[str]],
        unattested: frozenset[str] = frozenset(),
    ) -> None:
        self.chunks, self.classes, self.unattested = chunks, classes, unattested
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def query_all(
        self, sql: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        self.calls.append((sql, params or {}))
        if "FROM loom.memory_embeddings FINAL" not in sql:
            return self.chunks
        keys = (params or {})["keys"]
        return [
            {
                "memory_key": k,
                "parent_classes": c,
                "parent_unattested_external": int(k in self.unattested),
            }
            for k, c in self.classes.items()
            if k in keys
        ]


_CHUNK_ROWS = [
    {"memory_key": "chunk:s:0", "parent_memory_key": "refunds", "source_url": ""},
    {"memory_key": "chunk:s:1", "parent_memory_key": "refunds", "source_url": "okf-import"},
    {"memory_key": "chunk:s:2", "parent_memory_key": "gone", "source_url": ""},
    {"memory_key": "chunk:s:3", "parent_memory_key": "", "source_url": ""},
]


def _one_chunk_read(ch: _ChunksThenParents) -> str:
    """The chunk read selects each chunk's trace and parent key in its one statement and
    reads no parent: the injection reads the parents once over every chunk it took."""
    ((chunk_sql, _),) = ch.calls
    assert "source_url" in chunk_sql and "parent_memory_key" in chunk_sql
    assert "memory_embeddings" not in chunk_sql
    return chunk_sql


def test_a_chunk_read_selects_each_chunk_s_trace_and_parent_key_alone() -> None:
    ch = _ChunksThenParents(_CHUNK_ROWS, {"refunds": ["asserted"]})
    rows = asyncio.run(
        memory_repo.find_chunks_by_identifier(
            org="o", namespace="n", identifiers=["117947"], query_embedding=QV, ch=ch
        )
    )
    _one_chunk_read(ch)
    assert rows == _CHUNK_ROWS


def test_a_session_date_read_selects_each_chunk_s_trace_and_parent_key_alone() -> None:
    ch = _ChunksThenParents(_CHUNK_ROWS, {"refunds": ["asserted"]})
    rows = asyncio.run(
        memory_repo.find_chunks_by_session_date(
            org="o", namespace="n", start_date="2024-05-01", end_date="2024-05-03", ch=ch
        )
    )
    chunk_sql = _one_chunk_read(ch)
    assert "c.source_url AS source_url" in chunk_sql
    assert "c.parent_memory_key AS parent_memory_key" in chunk_sql
    assert rows == _CHUNK_ROWS


def test_the_parent_read_names_each_chunk_s_parent_classes() -> None:
    """One keyed read names, per parent key, the classes of its live rows and whether one
    of them is an `external` row nobody attested, which memory.ask's probation reads for
    the chunk, under the read's namespace condition; a chunk whose parent it does not
    find, or that names none, gets no class and repeats no such row."""
    ch = _ChunksThenParents(
        _CHUNK_ROWS, {"refunds": ["external", "imported"]}, unattested=frozenset({"refunds"})
    )
    rows = asyncio.run(memory_repo.with_parent_classes(_CHUNK_ROWS, org="o", namespace="n", ch=ch))
    ((sql, params),) = ch.calls
    assert "groupUniqArray(source_class) AS parent_classes" in sql
    assert (
        "countIf(source_class = 'external' AND verified = 0) > 0\n"
        "                       AS parent_unattested_external"
    ) in sql
    assert "FROM loom.memory_embeddings FINAL" in sql
    assert "tombstoned_at IS NULL" in sql and "{ls_t0:String}" in sql
    assert "memory_key IN {keys:Array(String)}" in sql
    assert (params["org"], params["ls_t0"], params["keys"]) == ("o", "n", ["gone", "refunds"])
    assert [
        (r["memory_key"], r["parent_classes"], r["parent_unattested_external"]) for r in rows
    ] == [
        ("chunk:s:0", ["external", "imported"], True),
        ("chunk:s:1", ["external", "imported"], True),
        ("chunk:s:2", [], False),
        ("chunk:s:3", [], False),
    ]
    assert [r["source_url"] for r in rows] == ["", "okf-import", "", ""]


@pytest.mark.skipif(CLICKHOUSE is None, reason="clickhouse binary not installed")
def test_the_parent_read_names_the_classes_of_the_key_s_live_rows_on_clickhouse() -> None:
    """On the real table a chunk's parent names the classes of every live row at its key
    in the namespace, under any identity, and whether one of them is an `external` row
    nobody attested: a deleted row counts for none, an attested `external` row for no
    such row, and a row of another namespace is not read."""

    def row(key: str, session: str, cls: str, **over: str) -> str:
        ns, tomb = over.get("ns", "n"), over.get("tomb", "NULL")
        verified = over.get("verified", "0")
        return (
            "INSERT INTO loom.memory_embeddings (org, namespace, agent, user_id, session_id, "
            "memory_key, memory_type, scope, content_excerpt, embedding, embedding_model, "
            "embedding_dim, source_class, verified, tombstoned_at) VALUES "
            f"('o', '{ns}', 'a', 'u', '{session}', '{key}', 'semantic', 'private', 'v', "
            f"[0.1, 0.2], 'm', 2, '{cls}', {verified}, {tomb})"
        )

    ch = LocalCH(
        ddl_less_vector_codec("memory_embeddings"),
        row("mixed", "s1", "external"),
        row("mixed", "s2", "asserted"),
        row("copied", "s1", "external"),
        row("copied", "s2", "imported"),
        row("own", "s1", "extracted"),
        row("own", "s2", "external", tomb="'2026-01-01 00:00:00'"),
        row("elsewhere", "s1", "external", ns="other"),
        row("elsewhere", "s2", "asserted"),
        row("attested", "s1", "external", verified="1"),
    )
    chunks = [
        {"memory_key": f"chunk:s:{i}", "parent_memory_key": key}
        for i, key in enumerate(["mixed", "copied", "own", "elsewhere", "attested", "missing"])
    ]
    rows = asyncio.run(memory_repo.with_parent_classes(chunks, org="o", namespace="n", ch=ch))
    assert {
        r["parent_memory_key"]: (sorted(r["parent_classes"]), r["parent_unattested_external"])
        for r in rows
    } == {
        "mixed": (["asserted", "external"], True),
        "copied": (["external", "imported"], True),
        "own": (["extracted"], False),
        "elsewhere": (["asserted"], False),
        "attested": (["external"], False),
        "missing": ([], False),
    }


def test_a_parent_read_of_chunks_with_no_parent_key_reads_nothing() -> None:
    ch = _ChunksThenParents([], {})
    rows = asyncio.run(
        memory_repo.with_parent_classes([_CHUNK_ROWS[3]], org="o", namespace="n", ch=ch)
    )
    assert ch.calls == [] and rows == [
        {**_CHUNK_ROWS[3], "parent_classes": [], "parent_unattested_external": False}
    ]


def test_under_the_postgres_authority_the_parent_read_is_of_the_heads(monkeypatch: Any) -> None:
    """Under the Postgres authority a long `memory.set` value's chunks reach ClickHouse at
    its commit, before its row is published to `loom.memory_embeddings`. The parent read
    names the classes of a parent key's live heads, and whether one is an `external` head
    no attestation covers, from the heads in one statement (`pg_memory.parent_heads`), as
    the chunk leg does, and reads no ClickHouse. Fails when it reads the published rows."""
    from server.core import pg
    from server.memory.store import pg_memory

    reads: list[tuple[str, str, list[Any], list[str]]] = []

    async def parent_heads(
        org: str, namespace: str, keys: list[Any], memory_keys: list[str]
    ) -> pg_memory.ParentRead:
        reads.append((org, namespace, list(keys), list(memory_keys)))
        heads = pg_memory.KeyHeads(None, None, ("external", "imported"), True)
        return pg_memory.ParentRead({}, {"refunds": heads})

    monkeypatch.setattr(pg, "enabled", lambda: True)
    monkeypatch.setattr(pg_memory, "parent_heads", parent_heads)
    ch = _ChunksThenParents([], {"refunds": ["asserted"], "gone": ["asserted"]})
    rows = asyncio.run(memory_repo.with_parent_classes(_CHUNK_ROWS, org="o", namespace="n", ch=ch))
    assert ch.calls == [] and reads == [("o", "n", [], ["gone", "refunds"])]
    assert [
        (r["memory_key"], r["parent_classes"], r["parent_unattested_external"]) for r in rows
    ] == [
        ("chunk:s:0", ["external", "imported"], True),
        ("chunk:s:1", ["external", "imported"], True),
        ("chunk:s:2", [], False),
        ("chunk:s:3", [], False),
    ]


def test_memory_ask_reads_the_parents_of_every_injected_chunk_once(monkeypatch: Any) -> None:
    """The identifier injection reads the parents of the chunks every lookup took in one
    statement after them, and leaves its facts as the reads returned them; a failed
    parent read serves each chunk as copied text and holds it out of synthesis, since
    whether it repeats an `external` row nobody attested was not read."""
    from types import SimpleNamespace

    from server.memory.app.ask import identifiers
    from server.settings import settings

    reads: list[list[str]] = []

    async def facts(**_: Any) -> list[dict[str, Any]]:
        return [{"memory_key": "fact", "content_excerpt": "f", "memory_type": "semantic"}]

    async def chunks(**kw: Any) -> list[dict[str, Any]]:
        tag = kw.get("order") or ("m" if kw.get("markers") else "c")
        return [{"memory_key": f"chunk:s:{tag}", "content_excerpt": "c", "parent_memory_key": tag}]

    async def parents(rows: list[dict[str, Any]], **_: Any) -> list[dict[str, Any]]:
        reads.append([r["memory_key"] for r in rows])
        if fail:
            raise RuntimeError("down")
        return [
            {**r, "parent_classes": ["external"], "parent_unattested_external": False} for r in rows
        ]

    monkeypatch.setattr(memory_repo, "find_by_identifier", facts)
    monkeypatch.setattr(memory_repo, "find_chunks_by_identifier", chunks)
    monkeypatch.setattr(memory_repo, "with_parent_classes", parents)
    monkeypatch.setattr(memory_repo, "read_your_writes_enabled", lambda: False)
    monkeypatch.setattr(settings, "memory_ask_identifier_inject_chunks", 2)
    monkeypatch.setattr(settings, "memory_ask_decisive_chunks", 2)
    monkeypatch.setattr(settings, "memory_ask_identifier_inject_recent", 2)

    def no_embedder() -> Any:
        raise RuntimeError("no embedder")

    monkeypatch.setattr("server.embedding.get_embedder", no_embedder)
    si = SimpleNamespace(
        query="Is the amd_tsan flaky timeout on PR 117831 a known gap?",
        org="o",
        namespace="n",
        scope="private",
        agent="a",
        user_id=None,
    )
    for fail in (False, True):
        reads.clear()
        out = asyncio.run(identifiers._inject_identifier_memories(si, ["117831"], []))
        assert len(reads) == 1 and len(reads[0]) >= 2
        assert all(k.startswith("chunk:") for k in reads[0])
        served = {h.memory_key: h for h in out}
        assert set(reads[0]) <= set(served) and "fact" in served
        for key in reads[0]:
            assert served[key].source_class == ("imported" if fail else "external")
            assert served[key]._repeats_unattested_external is fail


def test_memory_ask_names_the_class_of_each_injected_chunk() -> None:
    """An injected chunk names the copied class of its parent key's rows and its trace,
    `imported` when its parent has no row the read found, and carries whether it repeats
    an `external` row nobody attested; an injected fact names the class its row stores,
    `imported` for none (`provenance.fenced_class`), and whether an attestation binds its
    text. memory.ask's probation holds out the chunk that repeats such a row and the
    unattested `external` fact, whatever class the chunk names."""
    from server.memory.app.ask.identifiers import _injected_hits
    from server.memory.domain.probation import exclude_unverified_external

    def chunk(
        key: str, classes: list[str], trace: str = "", unattested: bool = False
    ) -> dict[str, Any]:
        return {
            "memory_key": key,
            "content_excerpt": "t",
            "parent_classes": classes,
            "parent_unattested_external": unattested,
            "source_url": trace,
        }

    def fact(key: str, cls: str, verified: int = 0) -> dict[str, Any]:
        return {
            "memory_key": key,
            "content_excerpt": "t",
            "memory_type": "semantic",
            "source_class": cls,
            "verified": verified,
        }

    rows = [
        fact("own", "asserted"),
        fact("unclassed", ""),
        fact("web", "external"),
        fact("web_attested", "external", verified=1),
        chunk("chunk:s:0", ["asserted"]),
        chunk("chunk:s:1", ["asserted"], "okf:sessions/s.md"),
        chunk("chunk:s:2", ["extracted", "external"], unattested=True),
        chunk("chunk:s:3", []),
        chunk("chunk:s:4", ["external", "imported"], unattested=True),
    ]
    hits = _injected_hits(rows, [])
    assert {h.memory_key: (h.source_class, h.verified) for h in hits} == {
        "own": ("asserted", False),
        "unclassed": ("imported", False),
        "web": ("external", False),
        "web_attested": ("external", True),
        "chunk:s:0": ("", False),
        "chunk:s:1": ("imported", False),
        "chunk:s:2": ("external", False),
        "chunk:s:3": ("imported", False),
        "chunk:s:4": ("imported", False),
    }
    kept, held = exclude_unverified_external(hits)
    assert [h.memory_key for h in kept] == [
        "own",
        "unclassed",
        "web_attested",
        "chunk:s:0",
        "chunk:s:1",
        "chunk:s:3",
    ]
    assert held == 3


def test_memory_ask_names_the_class_of_each_mention_window_chunk(monkeypatch: Any) -> None:
    """A mention-window chunk names the copied class of its parent's rows and its trace,
    and carries whether it repeats an `external` row nobody attested, which memory.ask's
    probation reads, from one parent read after the window read."""
    from server.memory.api.models_search import MemorySearchInput
    from server.memory.app.ask import identifiers

    parents = {"own": ["asserted"], "doc": ["imported"], "web": ["external"]}
    reads: list[list[str]] = []

    def chunk(index: int, parent: str, trace: str = "") -> dict[str, Any]:
        return {
            "memory_key": f"chunk:s:{index}",
            "content_excerpt": "t",
            "parent_memory_key": parent,
            "source_url": trace,
        }

    async def find(**_: Any) -> list[dict[str, Any]]:
        return [
            chunk(0, "own"),
            chunk(1, "doc"),
            chunk(2, "own", "okf:sessions/s.md"),
            chunk(3, "web"),
        ]

    async def with_parents(rows: list[dict[str, Any]], **_: Any) -> list[dict[str, Any]]:
        reads.append([r["memory_key"] for r in rows])
        return [
            {
                **r,
                "parent_classes": parents.get(r["parent_memory_key"], []),
                "parent_unattested_external": r["parent_memory_key"] == "web",
            }
            for r in rows
        ]

    def no_embedder() -> Any:
        raise RuntimeError("no embedder")

    monkeypatch.setattr(memory_repo, "find_chunks_by_session_date", find)
    monkeypatch.setattr(memory_repo, "with_parent_classes", with_parents)
    monkeypatch.setattr(identifiers, "is_mention_time_question", lambda q: True)
    monkeypatch.setattr("server.embedding.get_embedder", no_embedder)
    question = "what did I say on 2024-05-02?"
    inp = MemorySearchInput(
        org="o", namespace="n", agent="a", query=question, observation_date="2024-05-10"
    )
    hits = asyncio.run(identifiers._mention_window_chunks(inp, question, []))
    assert len(reads) == 1
    assert {h.memory_key: h.source_class for h in hits} == {
        "chunk:s:0": "",
        "chunk:s:1": "imported",
        "chunk:s:2": "imported",
        "chunk:s:3": "external",
    }
    assert [h.memory_key for h in hits if h._repeats_unattested_external] == ["chunk:s:3"]


def test_the_chunk_identities_are_found_by_the_names_alone_before_the_merge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when the subquery that finds chunk identities without FINAL tests a removal:
    a version it reads may not be the one the merge keeps, so it takes the namespace's
    names alone, and the read under FINAL tests the whole condition."""
    from server.core import label_scope
    from server.core.label_scope import LabelScope

    async def hiding(org: str, targets: tuple[str, ...] | None) -> LabelScope:
        return LabelScope(targets=targets, unheld={t: ("r#1:public",) for t in targets or ()})

    monkeypatch.setattr(label_scope, "_loader", hiding)
    ch = _SQLCH()
    asyncio.run(
        memory_repo.find_chunks_by_identifier(org="o", namespace="n", identifiers=["k1"], ch=ch)
    )
    asyncio.run(
        memory_repo.find_chunks_by_session_date(
            org="o", namespace="n", start_date="2024-05-01", end_date="2024-05-03", ch=ch
        )
    )
    for sql, _ in ch.calls:
        merged, before = sql.split("SELECT DISTINCT", 1)
        assert "hasAny(" in merged and "hasAny(" not in before, sql
