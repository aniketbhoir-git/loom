"""The fill of the migration from which a document chunk's vector is stored once, in its
copy (`prechecks.copy_backfill_complete`). A namespace that holds chunk vectors of a model
the copies are for, and has no `ready` copy of that model, has the copy rows its chunks
lack copied inside ClickHouse, an access mirror's too and no derived shadow's, of the
coded copy's width alone, under the decision settings and with lines of progress; a dry
run copies nothing and reports, against a store from before the copy too. The runner
calls it before the file, in a dry run too. On clickhouse-local against the real tables,
the copy holds one row per chunk row no erasure stamped that carries a vector, a retired
version's too, in the fresh tier, with the chunk's columns and vector, and a second run
copies nothing more. Under the Postgres authority it reads the `ready` rows there, on a
connection and a loop of its own, since boot runs it on its event loop's thread."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import AsyncIterator
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from server.core import pg
from server.core.ch import decision_settings
from server.core.paths import MIGRATIONS_DIR
from server.core.retention_stamps import STAMP_COLUMNS
from server.core.schema import migrate, prechecks, vector_codec_ddl
from server.core.vectors.index import pg_state
from server.core.vectors.index.domain import COPY_NAMESPACES
from server.knowledge.domain.vector_copy import COPY_COLUMNS, VECTORS_IN_COPY_MIGRATION
from tests.unit.clickhouse_local import CLICKHOUSE, EMBEDDINGS, KeptCH, KeptClient, ddl

MIRROR = "acl-0123456789abcdef01234567"
WIDTH = 3072  # the width the copy's codec declares
CODED = f"CODEC(Quantized('rabitq', {WIDTH}, 0))"
# The settings every statement of the fill sends: the condition cache off, as for a
# decision, and the runner's sequential consistency for a data migration's reads.
READS = {"use_query_condition_cache": 0, "select_sequential_consistency": 1}

local = pytest.mark.skipif(CLICKHOUSE is None, reason="clickhouse binary not installed")


class _CH:
    """The statements the fill sends: the tables present, the `ready` copy rows, the
    models of the chunk vectors, for each model the namespaces whose live chunks hold one
    (`COPY_NAMESPACES`, which leaves out a derived shadow), the copy's codec, the chunk
    vectors of another width than the codec's, by namespace (`other`), and the fill's
    walk, whose namespaces hold one chunk each, whose statement copies `written` rows.
    Every read of the chunks and every statement of the walk sends `READS`."""

    def __init__(
        self,
        held: dict[str, list[tuple[str, str]]],
        ready: list[tuple[str, str, str]],
        *,
        tables: tuple[str, ...] = ("chunks", "chunk_ivf"),
        written: int = 2,
        codec: str = CODED,
        other: tuple[tuple[str, str, str, int, int], ...] = (),
    ) -> None:
        self.held = held
        self.ready = ready
        self.tables = tables
        self.written = written
        self.codec = codec
        self.other = other
        self.models_asked: list[str] = []
        self.sent: list[str] = []
        self.filled: list[tuple[str, str, str]] = []
        self.widths: set[int] = set()
        self.other_asked: list[dict[str, Any]] = []

    def query(
        self, sql: str, parameters: dict[str, Any] | None = None, settings: Any = None
    ) -> Any:
        params = parameters or {}
        self.sent.append(sql)
        if "FROM system.tables" in sql:
            rows: list[tuple[Any, ...]] = [(t,) for t in self.tables if t in params["names"]]
        elif "JSONExtractString(detail, 'model')" in sql:
            assert settings == READS
            rows = list(self.ready)
        elif sql == prechecks._COPY_CODEC:
            rows = [(self.codec,)]
        elif sql == prechecks._CHUNK_MODELS:
            assert settings == READS
            rows = [(model,) for model in sorted(self.held)]
        elif sql == prechecks._OTHER_WIDTHS:
            assert settings == READS
            self.other_asked.append(params)
            rows = list(self.other)
        elif sql == prechecks.FILL_UPTO:
            assert settings == READS
            self.widths.add(params["width"])
            assert (params["after"], params["after_idx"]) == ("", -1)  # one statement a scope
            rows = [(f"{params['ns']}/doc", 0, 1)]
        else:
            assert sql == COPY_NAMESPACES, sql
            assert settings == READS
            self.models_asked.append(params["model"])
            rows = [(o, ns, 2) for o, ns in self.held.get(params["model"], [])]
        return SimpleNamespace(result_rows=rows)

    def command(self, sql: str, parameters: dict[str, Any], settings: Any = None) -> Any:
        assert sql == prechecks.FILL_COPY, sql
        assert settings == READS
        assert (parameters["upto"], parameters["upto_idx"]) == (f"{parameters['ns']}/doc", 0)
        self.filled.append((parameters["org"], parameters["ns"], parameters["model"]))
        return SimpleNamespace(written_rows=self.written)


def _fill(ch: Any, *, dry: bool = False, new_width: int | None = None) -> None:
    prechecks.copy_backfill_complete(ch, dry, new_width)


def test_the_settings_turn_the_condition_cache_off() -> None:
    """A fill statement is a decision's: a namespace or a row its read missed would lose
    its vectors to the clear pass."""
    assert decision_settings().items() <= READS.items()


def test_the_fill_is_the_migration_that_drops_the_vectors() -> None:
    [path] = MIGRATIONS_DIR.glob(f"{VECTORS_IN_COPY_MIGRATION:03d}_*.sql")
    name = path.name.split("_", 1)[1]
    assert prechecks.FILLS[name] is prechecks.copy_backfill_complete
    assert name not in prechecks.PRECHECKS


# The copy's columns at migration 441 that the fill writes. `part_key` is not one: no
# writer sends it, and its default puts a fill row, of `band` 0, in one of the 64
# partitions that namespaces with no band share. A column a later migration adds is not one
# either: the fill runs before that migration creates it, so the column keeps its default
# here and that migration fills it.
AT_441 = (
    "org",
    "namespace",
    "embedding_model",
    "set_id",
    "cid",
    "band",
    "source_uri",
    "chunk_idx",
    "doc_version",
    "hidden",
    "agent",
    "user_id",
    "session_id",
    "label_set_id",
    "reach_removed",
    "embed_input_sha256",
    "embedding",
    "created_at",
    "retention_days",
    "org_retention_days",
    "warm_days",
)


def test_the_fill_writes_the_columns_a_copy_row_takes_at_its_migration() -> None:
    """A copy row of the fill carries the columns a chunk write sets and the retention
    stamps as they are at migration 441, in the order it selects them, and none a chunk
    write no longer sets (`vector_copy.COPY_COLUMNS`)."""
    target = prechecks.FILL_COPY.split("(", 1)[1].split(")", 1)[0]
    assert tuple(c.strip() for c in target.split(",")) == AT_441
    assert set(AT_441) <= {*COPY_COLUMNS, *STAMP_COLUMNS}


def test_a_namespace_with_no_ready_copy_is_filled_a_mirror_too() -> None:
    """An access mirror keeps its chunks' vectors, and every read of them is its copy's
    from this migration on: one with no `ready` copy is filled, and one with a `ready`
    copy is left as it is."""
    ch = _CH({"m-2": [("acme", "docs"), ("acme", MIRROR)]}, [("acme", "docs", "m-2")])
    _fill(ch)
    assert ch.filled == [("acme", MIRROR, "m-2")]


def test_every_ready_copy_sends_no_fill() -> None:
    held = {"m-2": [("acme", "docs"), ("acme", MIRROR)]}
    ready = [("acme", "docs", "m-2"), ("acme", MIRROR, "m-2")]
    ch = _CH(held, ready)
    _fill(ch)
    assert ch.models_asked == ["m-2"] and ch.filled == []


def test_the_models_are_those_the_ready_rows_name() -> None:
    """A model no `ready` row names is not filled: its chunks are the leftover of an
    earlier model."""
    held = {"m-1": [("acme", "old")], "m-2": [("acme", "docs")], "m-3": [("acme", "new")]}
    ch = _CH(held, [("acme", "docs", "m-2"), ("acme", "gone", "m-3")])
    _fill(ch)
    assert ch.models_asked == ["m-2", "m-3"]
    assert ch.filled == [("acme", "new", "m-3")]


def test_with_no_ready_copy_every_model_of_the_chunks_is_filled() -> None:
    """An upgrade from 1.4, whose builds keep no copy: every namespace of every model."""
    ch = _CH({"m-1": [("acme", "docs")], "m-2": [("beta", "notes")]}, [])
    _fill(ch)
    assert ch.models_asked == ["m-1", "m-2"]
    assert ch.filled == [("acme", "docs", "m-1"), ("beta", "notes", "m-2")]


def test_a_dry_run_copies_nothing_and_says_what_the_run_copies(
    capsys: pytest.CaptureFixture[str],
) -> None:
    ch = _CH({"m-1": [("acme", "docs"), ("acme", "notes")]}, [])
    _fill(ch, dry=True)
    assert ch.filled == []
    assert "copies the copy rows 2 namespaces lack, of their 4 chunk vectors" in (
        capsys.readouterr().out
    )


def test_a_dry_run_before_the_copy_counts_every_model_of_the_chunks(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A dry run against a store from before the copy, as from 1.4, whose copy table the
    run creates: no copy is `ready`, so it counts the namespaces of every model the chunks
    hold, and reads no `ready` row."""
    held = {"m-1": [("acme", "docs")], "m-2": [("beta", "notes")]}
    ch = _CH(held, [], tables=("chunks",), other=(("acme", "docs", "m-1", 1536, 3),))
    _fill(ch, dry=True, new_width=WIDTH)
    assert ch.models_asked == ["m-1", "m-2"] and ch.filled == []
    assert not any("JSONExtractString(detail, 'model')" in s for s in ch.sent)
    assert prechecks._COPY_CODEC not in ch.sent  # the run creates the copy at `new_width`
    out = capsys.readouterr().out
    assert "copies the copy rows 2 namespaces lack, of their 4 chunk vectors" in out
    assert "leaves out 3 chunk vectors of m-1, 1,536 wide: the copy's are 3,072 wide" in out
    ch = _CH(held, [], tables=("chunks",))
    _fill(ch, dry=True, new_width=None)  # a copy the run creates plain takes every width
    assert ch.other_asked == []


def test_a_coded_copy_takes_vectors_of_its_width_and_counts_the_others(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The codec refuses a vector of another width, which would fail the statement and
    the boot: the walk takes the codec's width alone, and the run says how many vectors of
    the namespaces it copies are left out, of each model and width."""
    held = {"m-1": [("acme", "docs"), ("acme", "held")], "m-2": [("acme", "notes")]}
    other = (
        ("acme", "docs", "m-1", 1536, 4),
        ("acme", "notes", "m-1", 1536, 3),  # no chunk of m-1 here is copied: not counted
        ("acme", "held", "m-1", 1536, 5),  # a `ready` copy, which the run leaves as it is
    )
    ch = _CH(held, [("acme", "held", "m-1")], other=other)
    _fill(ch)
    assert ch.widths == {WIDTH} and ch.filled == [("acme", "docs", "m-1")]
    assert ch.other_asked == [{"models": ["m-1"], "width": WIDTH}]
    out = capsys.readouterr().out
    assert "leaves out 4 chunk vectors of m-1, 1,536 wide: the copy's are 3,072 wide" in out
    assert out.count("leaves out") == 1


def test_a_plain_copy_takes_every_width() -> None:
    ch = _CH({"m-1": [("acme", "docs")]}, [], codec="")
    _fill(ch)
    assert ch.widths == {0} and ch.other_asked == [] and len(ch.filled) == 1


def test_a_dry_run_against_a_new_server_says_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    ch = _CH({"m-2": [("acme", "docs")]}, [], tables=())
    _fill(ch, dry=True)
    assert ch.models_asked == [] and ch.filled == [] and capsys.readouterr().out == ""


def test_the_fill_says_how_far_it_is_and_what_it_copied(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A line each time the copied rows pass a `FILL_REPORT_EVERY`, and the total at the
    end, counted from the rows each statement wrote."""
    monkeypatch.setattr(prechecks, "FILL_REPORT_EVERY", 3)
    ch = _CH({"m-1": [("acme", "a"), ("acme", "b"), ("acme", "c")]}, [])
    _fill(ch)
    lines = capsys.readouterr().out.splitlines()
    assert [line.strip() for line in lines[1:]] == [
        "· copied 4 copy rows so far",
        "· copied 6 copy rows so far",
        "· copied 6 copy rows into loom.chunk_ivf",
    ]


class _Runner:
    """The migration client as the runner uses it: no ledger, nothing pending."""

    def __init__(self) -> None:
        self.commands: list[str] = []

    def query(self, sql: str, parameters: Any = None, settings: Any = None) -> Any:
        return SimpleNamespace(result_rows=[])

    def command(self, sql: str, settings: Any = None) -> None:
        self.commands.append(sql)

    def insert(self, *a: Any, **k: Any) -> None:
        pass


@pytest.mark.parametrize("dry", [True, False])
@pytest.mark.parametrize("refuses", [True, False])
@pytest.mark.parametrize("width", [None, 1024])
def test_the_runner_fills_before_it_dry_runs_or_applies_the_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dry: bool, refuses: bool, width: int | None
) -> None:
    """The fill gets the run's dry flag and the width the run creates a vector table at,
    and runs before the file's statements; a fill that raises stops the run with the file
    unapplied."""
    called: list[tuple[bool, int | None, int]] = []
    ch = _Runner()

    def _filled(client: Any, is_dry: bool, new_width: int | None) -> None:
        called.append((is_dry, new_width, len(ch.commands)))
        if refuses:
            raise RuntimeError("the copy could not be completed")

    monkeypatch.setitem(prechecks.FILLS, "filled.sql", _filled)  # the dict the runner reads
    monkeypatch.setattr(migrate, "_nlp_available", lambda ch: True)
    monkeypatch.setattr(migrate, "_codec_settings", lambda ch: vector_codec_ddl.NO_CODEC)
    monkeypatch.setattr(migrate, "_sync_settings_accepted", lambda ch: frozenset())
    monkeypatch.setattr(migrate, "_sync_level", lambda ch: 2)
    monkeypatch.setattr(migrate, "_new_table_layout", lambda ch, codec: (width, "the layout"))
    f = tmp_path / "1999_filled.sql"
    f.write_text("CREATE TABLE IF NOT EXISTS loom.t (x UInt8) ENGINE = Memory;\n")
    rc = migrate._apply_pending(cast(Any, ch), [f], dry=dry, lease=None)
    # The width the run creates a vector table at, None for plain.
    assert called == [(dry, width, 0)] and rc == (1 if refuses else 0)
    assert bool(ch.commands) is (not refuses and not dry)


class _Conn:
    """A dedicated Postgres connection: the rows its read returns, or the error it
    raises, and the thread and loop each read ran on."""

    def __init__(self, rows: list[dict[str, str]], error: Exception | None = None) -> None:
        self.rows = rows
        self.error = error
        self.reads: list[tuple[str, tuple[Any, ...], int, asyncio.AbstractEventLoop]] = []
        self.closed = 0

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, str]]:
        self.reads.append((sql, args, threading.get_ident(), asyncio.get_running_loop()))
        if self.error is not None:
            raise self.error
        return self.rows


@pytest.fixture
def conn(monkeypatch: pytest.MonkeyPatch) -> _Conn:
    held = _Conn([])

    @contextlib.asynccontextmanager
    async def dedicated(**_: Any) -> AsyncIterator[_Conn]:
        try:
            yield held
        finally:
            held.closed += 1

    monkeypatch.setattr(pg, "enabled", lambda: True)
    monkeypatch.setattr(pg, "dedicated", dedicated)
    return held


async def test_under_the_postgres_authority_the_ready_copies_are_postgres_rows(
    conn: _Conn,
) -> None:
    """Called while this thread's event loop runs, as boot calls the runner: the read runs
    on a loop and a thread of its own, on a connection it closes, and ClickHouse's state
    table is not read. A namespace Postgres holds no `ready` copy of is filled."""
    conn.rows = [{"org": "acme", "namespace": "docs", "model": "m-2"}]
    ch = _CH({"m-2": [("acme", "docs"), ("acme", MIRROR)]}, [])
    _fill(ch)
    [(sql, args, thread, loop)] = conn.reads
    assert sql == pg_state.MODELS_HOLDING and args == ("copy/documents", "ready")
    assert thread != threading.get_ident() and loop is not asyncio.get_running_loop()
    assert conn.closed == 1
    assert not any("JSONExtractString(detail, 'model')" in s for s in ch.sent)
    assert ch.models_asked == ["m-2"] and ch.filled == [("acme", MIRROR, "m-2")]


async def test_a_failed_postgres_read_refuses_the_run_and_closes_its_connection(
    conn: _Conn,
) -> None:
    conn.error = OSError("connection refused")
    ch = _CH({"m-2": [("acme", "docs")]}, [])
    with pytest.raises(OSError, match="connection refused"):
        _fill(ch)
    assert conn.closed == 1 and ch.models_asked == [] and ch.filled == []


# ---- on clickhouse-local, against the real tables ------------------------------------------


def _chunk(ns: str, uri: str, idx: int, **over: Any) -> dict[str, Any]:
    # A vector of its own for each address, chunk and version.
    shift = ord(uri[-1] if uri else "-") + 3 * idx + over.get("doc_version", 3)
    vector = [((7 * i + shift) % 13) / 13 for i in range(WIDTH)]
    return {
        "org": "acme",
        "namespace": ns,
        "embedding_model": "m-1",
        "source_uri": uri,
        "chunk_idx": idx,
        "doc_version": 3,
        "embedding_dim": WIDTH,
        "embedding": vector,
        "content": f"{uri} {idx}",
        "hidden": 0,
        "agent": "ingest",
        "user_id": "u-1",
        "session_id": "s-1",
        "label_set_id": 7,
        "reach_removed": ["r"],
        "embed_input_sha256": f"sha-{uri}-{idx}",
        "created_at": datetime(2026, 1, 2, 3, 4, 5),
        "retention_days": 30,
        "org_retention_days": 90,
        "warm_days": 5,
        **over,
    }


_EARLIER = datetime(2025, 12, 1, 3, 4, 5)
_STORED = [
    _chunk("docs", "doc://a", 0),
    _chunk("docs", "doc://a", 1, hidden=1),
    _chunk("docs", "doc://a", 1, hidden=1),  # the same key twice: one copy row
    # A retired version, which a restore serves, in an earlier month: another partition.
    _chunk("docs", "doc://a", 0, doc_version=2, created_at=_EARLIER),
    _chunk("docs", "doc://b", 0),
    _chunk("docs", "doc://c", 0, embedding_dim=0, embedding=[]),  # a stub: no vector
    _chunk("docs", "doc://d", 0, doc_superseded_at=datetime(2026, 1, 3)),  # erased
    _chunk("docs", "doc://e", 0, embedding_model="m-0"),  # another model, no ready copy
    # An earlier model's vector of another width, which the coded copy refuses.
    _chunk("docs", "doc://w", 0, embedding_model="m-0", embedding_dim=8, embedding=[0.5] * 8),
    _chunk(MIRROR, "doc://m", 0),
    _chunk(MIRROR, "", 0),  # no address: the walk starts before the first
    _chunk("docs~derived", "doc://s", 0),  # a derived shadow: the copy holds none
    _chunk("held", "doc://h", 0),  # a namespace whose copy is `ready`
]
_COPIED = (
    "SELECT namespace, embedding_model, source_uri, chunk_idx, doc_version, set_id, cid, "
    "band, hidden, agent, user_id, session_id, label_set_id, reach_removed, "
    "embed_input_sha256, length(embedding) AS width, created_at, retention_days, "
    "org_retention_days, warm_days FROM loom.chunk_ivf "
    "ORDER BY namespace, embedding_model, source_uri, chunk_idx, doc_version"
)
# The copy rows whose vector is not their chunk row's.
_UNEQUAL = (
    "SELECT count() AS n FROM loom.chunk_ivf WHERE (org, namespace, embedding_model, "
    "source_uri, chunk_idx, doc_version, embedding) NOT IN (SELECT org, namespace, "
    "embedding_model, source_uri, chunk_idx, doc_version, embedding FROM loom.chunks)"
)


async def _store(path: Path, *, ready: bool) -> KeptCH:
    ch = KeptCH(
        path,
        EMBEDDINGS[0],
        ddl("chunks"),
        ddl("chunk_ivf"),
        ddl("chunk_vector_state"),
        ddl("chunk_supersessions"),
    )
    await ch.insert("loom.chunks", _STORED)
    await ch.insert(
        "loom.chunk_supersessions",
        [
            {
                "org": "acme",
                "namespace": "docs",
                "embedding_model": "m-1",
                "source_uri": "doc://a",
                "doc_version": 2,
                "superseded_at": datetime(2026, 1, 2, 4),
            }
        ],
    )
    # The copy row a chunk write took already, which the fill does not copy again.
    await ch.insert(
        "loom.chunk_ivf",
        [{k: v for k, v in _STORED[0].items() if k in (*COPY_COLUMNS, *STAMP_COLUMNS)}],
    )
    if ready:
        await ch.insert(
            "loom.chunk_vector_state",
            [
                {
                    "org": "acme",
                    "namespace": "held",
                    "slot": "copy/documents",
                    "value": "ready",
                    "detail": '{"model": "m-1"}',
                }
            ],
        )
    return ch


def _row(
    ns: str,
    uri: str,
    idx: int,
    *,
    model: str = "m-1",
    hidden: int = 0,
    version: int = 3,
    created_at: datetime = datetime(2026, 1, 2, 3, 4, 5),
) -> dict[str, Any]:
    return {
        "namespace": ns,
        "embedding_model": model,
        "source_uri": uri,
        "chunk_idx": idx,
        "doc_version": version,
        "set_id": 0,
        "cid": 0,
        "band": 0,
        "hidden": hidden,
        "agent": "ingest",
        "user_id": "u-1",
        "session_id": "s-1",
        "label_set_id": 7,
        "reach_removed": ["r"],
        "embed_input_sha256": f"sha-{uri}-{idx}",
        "width": WIDTH,
        "created_at": created_at,
        "retention_days": 30,
        "org_retention_days": 90,
        "warm_days": 5,
    }


class _Counted(KeptClient):
    """`KeptClient` whose `command` returns the summary a server's does for an insert into
    the copy: the rows it added to loom.chunk_ivf. It keeps each statement's namespace and
    last chunk, and the namespace of each read of the walk."""

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.bounds: list[tuple[str, str, int]] = []
        self.reads: list[str] = []

    def query(self, sql: str, parameters: Any = None, settings: Any = None) -> SimpleNamespace:
        if sql == prechecks.FILL_UPTO:
            self.reads.append(parameters["ns"])
        return super().query(sql, parameters, settings)

    def command(  # type: ignore[override]  # a server answers an insert with its summary
        self, stmt: str, parameters: Any = None, settings: Any = None
    ) -> SimpleNamespace:
        before = self._copy_rows()
        self.bounds.append((parameters["ns"], parameters["upto"], parameters["upto_idx"]))
        super().command(stmt, parameters, settings)
        return SimpleNamespace(written_rows=self._copy_rows() - before)

    def _copy_rows(self) -> int:
        [(n,)] = self.query("SELECT count() FROM loom.chunk_ivf").result_rows
        return int(n)


@local
@pytest.mark.parametrize("rows", [prechecks.FILL_ROWS, 1, 2])
async def test_the_fill_copies_each_live_chunk_vector_the_copy_lacks_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    rows: int,
) -> None:
    """Every chunk row no erasure stamped that carries a vector and has no copy row gets
    one, in the fresh tier with the chunk's key, identity, labels, hidden flag, stamps and
    vector, a retired version's too: a stub, an erased chunk, a shadow's and a namespace
    whose copy is `ready` get none, and a key held twice gets one. The run says how many
    it copied. A second run copies nothing more, and a walk of one or two chunk rows a
    statement, across the address's partitions, copies the same rows."""
    monkeypatch.setattr(prechecks, "FILL_ROWS", rows)
    ch = await _store(tmp_path, ready=True)
    runner = cast(Any, _Counted(tmp_path))
    _fill(runner)
    expected = [
        _row("docs", "doc://a", 0, version=2, created_at=_EARLIER),
        _row("docs", "doc://a", 0),
        _row("docs", "doc://a", 1, hidden=1),
        _row("docs", "doc://b", 0),
        _row(MIRROR, "doc://m", 0),
        _row(MIRROR, "", 0),
    ]
    order = ("namespace", "embedding_model", "source_uri", "chunk_idx", "doc_version")
    assert await ch.query_all(_COPIED) == sorted(expected, key=lambda r: tuple(r[c] for c in order))
    assert await ch.query_all(_UNEQUAL) == [{"n": 0}]
    # One of the expected rows was there before: a chunk write took it.
    assert f"copied {len(expected) - 1} copy rows into loom.chunk_ivf" in capsys.readouterr().out
    _fill(runner)
    assert len(await ch.query_all(_COPIED)) == len(expected)
    assert "copied 0 copy rows into loom.chunk_ivf" in capsys.readouterr().out


@local
@pytest.mark.parametrize(
    ("rows", "bounds"),
    [
        # The address's first chunk, held in two versions, then its second, held twice.
        (2, [("doc://a", 0), ("doc://a", 1), ("doc://b", 0)]),
        # Three rows reach the second chunk, whose two rows go in the same statement.
        (3, [("doc://a", 1), ("doc://b", 0)]),
    ],
)
async def test_a_statement_ends_at_a_chunk_after_so_many_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    bounds: list[tuple[str, int]],
) -> None:
    """A statement takes the next `FILL_ROWS` chunk rows and every version of its last
    chunk, so a long or often revised document is copied over several statements, and a
    namespace whose last batch is short sends no read after it."""
    monkeypatch.setattr(prechecks, "FILL_ROWS", rows)
    ch = await _store(tmp_path, ready=True)
    runner = _Counted(tmp_path)
    _fill(cast(Any, runner))
    assert [(uri, idx) for ns, uri, idx in runner.bounds if ns == "docs"] == bounds
    assert runner.reads.count("docs") == len(bounds)  # none after the short last batch
    assert len(await ch.query_all(_COPIED)) == 6


@local
async def test_with_no_ready_copy_the_fill_copies_every_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An upgrade from 1.4: no copy is `ready`, so every namespace of every model the
    chunks hold is copied, the one held aside above included, but for the vector of
    another width than the coded copy's, which is counted and left out."""
    ch = await _store(tmp_path, ready=False)
    _fill(cast(Any, _Counted(tmp_path)))
    assert "leaves out 1 chunk vectors of m-0, 8 wide: the copy's are 3,072 wide" in (
        capsys.readouterr().out
    )
    copied = {
        (r["namespace"], r["embedding_model"], r["source_uri"]) for r in await ch.query_all(_COPIED)
    }
    assert copied == {
        ("docs", "m-1", "doc://a"),
        ("docs", "m-1", "doc://b"),
        ("docs", "m-0", "doc://e"),
        (MIRROR, "m-1", "doc://m"),
        (MIRROR, "m-1", ""),
        ("held", "m-1", "doc://h"),
    }


@local
async def test_a_dry_run_on_the_real_tables_copies_nothing(tmp_path: Path) -> None:
    ch = await _store(tmp_path, ready=False)
    _fill(cast(Any, _Counted(tmp_path)), dry=True)
    assert len(await ch.query_all(_COPIED)) == 1
