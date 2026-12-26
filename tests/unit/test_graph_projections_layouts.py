"""The graph marks' layouts, against stub clients: what each statement says and how its
answer is read. The KeeperMap's live behaviour (strict inserts, version-checked raises,
the epoch of an empty maxIf) was checked against ClickHouse 26.5; the Postgres layout's
runs against a live Postgres in tests/integration/test_graph_marks_postgres.py."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from server.core import pg
from server.core.ch import decision_reads_var
from server.core.ch_writes import sequential_quorum_insert_settings
from server.memory.store import graph_projections as gp

NOW = datetime(2026, 10, 14, 12, 0, 0)
# The store's own read, which the unit suite's fixture replaces in a `relink_cursor` test.
_LINK_FORMAT = gp.link_format


class _Keeper:
    """A KeeperMap table: key -> (started_at, finished); strict mode semantics."""

    def __init__(self) -> None:
        self.keys: dict[str, tuple[datetime, int]] = {}
        self.sql: list[str] = []
        self.delay_s = 0.0
        self.reads: list[list[str]] = []
        self.lose_raises = 0
        self.fail_insert: Exception | None = None
        # `loom.graph_link_formats`: (org, namespace) -> the formats kept, and its reads.
        self.kept: dict[tuple[str, str], list[int]] = {}
        self.kept_reads: list[tuple[str, str]] = []
        # What the next inserts into it raise, first one first.
        self.refuse_kept: list[Exception] = []
        # What a read of it raises.
        self.refuse_read: Exception | None = None

    async def insert(self, table: str, rows: list[dict[str, Any]], settings: Any = None) -> None:
        # A majority of the replicas hold it when it returns, one such insert at a time.
        assert table == gp.FORMATS and settings == sequential_quorum_insert_settings()
        assert settings["insert_quorum"] == "auto" and settings["insert_quorum_parallel"] == 0
        if self.refuse_kept:
            raise self.refuse_kept.pop(0)
        for row in rows:
            self.kept.setdefault((row["org"], row["namespace"]), []).append(row["format"])

    async def query_one(
        self, sql: str, params: dict[str, Any] | None = None, settings: Any = None
    ) -> dict[str, Any] | None:
        if "system.tables" in sql:
            return {"engine": "KeeperMap"}
        if gp.FORMATS in sql:  # the format kept beside the links, by its sort key
            assert sql.endswith("SETTINGS select_sequential_consistency = 1")
            assert decision_reads_var.get()  # its answer is claimed for good
            at = ((params or {})["org"], (params or {})["ns"])
            self.kept_reads.append(at)
            if self.refuse_read is not None:
                raise self.refuse_read
            return {"format": min(self.kept[at])} if at in self.kept else None
        if "token = {token:String}" in sql:  # one key, by primary key
            key = (params or {})["token"]
            self.reads.append([key])
            return {"finished": self.keys[key][1]} if key in self.keys else None
        assert "token IN {tokens:Array(String)}" in sql  # by key, never a scan
        tokens = (params or {})["tokens"]
        self.reads.append(tokens)
        rows = [(k, *self.keys[k]) for k in tokens if k in self.keys]
        return {"now": NOW, "keys": rows}

    async def execute(self, sql: str, params: dict[str, Any], **_: Any) -> None:
        self.sql.append(sql.split()[0])
        await asyncio.sleep(self.delay_s)
        key = params["token"]
        if sql.startswith("INSERT"):
            assert "keeper_map_strict_mode = 1" in sql
            if self.fail_insert is not None:
                raise self.fail_insert
            if key in self.keys:
                raise RuntimeError("Code: 999. Transaction failed (Node exists)")
            self.keys[key] = (NOW, params["finished"])
        elif "UPDATE" in sql:
            if self.lose_raises:
                self.lose_raises -= 1
                raise RuntimeError("Code: 999. Bad version (KEEPER_EXCEPTION)")
            self.keys[key] = (NOW + timedelta(seconds=1), 1)
        elif "started_at <" in sql:
            if (NOW - self.keys[key][0]).total_seconds() * 1000 > params["ms"]:
                del self.keys[key]
        else:
            self.keys.pop(key, None)


@pytest.fixture(autouse=True)
def _fresh():
    gp._reset_for_tests()
    yield
    gp._reset_for_tests()


@pytest.mark.asyncio
async def test_a_keeper_begin_claims_one_slot_of_its_namespace() -> None:
    ch = _Keeper()
    token = await gp.begin("o", "n", stale_s=15, ch=ch)
    assert token is not None and token.startswith("o\x1fn\x1f")
    assert ch.reads == []  # one insert, no read


@pytest.mark.asyncio
async def test_a_held_slot_sends_the_begin_to_a_free_one_and_clears_a_dead_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ch = _Keeper()
    monkeypatch.setattr(gp, "SLOTS", 2)
    monkeypatch.setattr(gp.random, "randrange", lambda _n: 0)
    ch.keys["o\x1fn\x1f0"] = (NOW, 0)
    ch.keys["o\x1fn\x1f1"] = (NOW - timedelta(seconds=30), 0)  # its process died
    assert await gp.begin("o", "n", stale_s=15, ch=ch) == "o\x1fn\x1f1"
    assert ch.reads == [["o\x1fn\x1f0", "o\x1fn\x1f1", "o\x1fn\x1fw"]]
    ch.keys["o\x1fn\x1f1"] = (NOW, 0)
    assert await gp.begin("o", "n", stale_s=15, ch=ch) is None  # every slot held


@pytest.mark.asyncio
async def test_a_failed_keeper_insert_is_uncertain_and_names_its_key() -> None:
    ch = _Keeper()
    ch.fail_insert = TimeoutError("timed out")
    with pytest.raises(gp.BeginUncertain) as e:
        await gp.begin("o", "n", stale_s=15, ch=ch)
    assert e.value.token.startswith("o\x1fn\x1f")


@pytest.mark.asyncio
async def test_a_write_is_inserted_once_then_raised_and_a_lost_race_is_retried() -> None:
    ch = _Keeper()
    await gp.note_writes([("o", "n")], ch=ch)
    assert ch.sql == ["INSERT"]
    ch.lose_raises = 2
    await gp.note_writes([("o", "n")], ch=ch)
    assert ch.sql == ["INSERT", "ALTER", "ALTER", "ALTER"]  # the key exists: no INSERT
    assert ch.keys["o\x1fn\x1fw"][1] == 1


@pytest.mark.asyncio
async def test_concurrent_raises_of_a_namespace_share_one_in_flight_and_one_queued() -> None:
    ch = _Keeper()
    await gp.note_writes([("o", "n")], ch=ch)
    ch.delay_s = 0.05
    first = asyncio.ensure_future(gp.note_writes([("o", "n")], ch=ch))
    await asyncio.sleep(0.01)  # in flight: the 48 below come after it began
    await asyncio.gather(first, *(gp.note_writes([("o", "n")], ch=ch) for _ in range(48)))
    assert ch.sql == ["INSERT", "ALTER", "ALTER"]


@pytest.mark.asyncio
async def test_an_end_frees_its_slot_unless_held_past_the_stale_bound() -> None:
    ch = _Keeper()
    token = await gp.begin("o", "n", stale_s=15, ch=ch)
    assert token is not None
    await gp.end("o", "n", token, held_s=14.5, stale_s=15, ch=ch)
    assert token in ch.keys  # another projection may hold it by now
    await gp.end("o", "n", token, held_s=0.2, stale_s=15, ch=ch)
    assert token not in ch.keys


@pytest.mark.asyncio
async def test_an_uncertain_begins_end_leaves_the_slot_to_go_stale() -> None:
    """Its insert may never have landed, and another projection may hold the slot."""
    ch = _Keeper()
    ch.keys["o\x1fn\x1f3"] = (NOW, 0)  # another projection's
    await gp.end("o", "n", "o\x1fn\x1f3", held_s=0.2, stale_s=15, certain=False, ch=ch)
    assert "o\x1fn\x1f3" in ch.keys and ch.sql == []


@pytest.mark.asyncio
async def test_a_keeper_snapshot_reads_the_slots_and_the_write() -> None:
    ch = _Keeper()
    ch.keys["o\x1fn\x1f3"] = (NOW - timedelta(seconds=1), 0)
    ch.keys["o\x1fn\x1f4"] = (NOW - timedelta(seconds=30), 0)  # dead
    ch.keys["o\x1fn\x1fw"] = (NOW - timedelta(seconds=2), 1)
    snap = await gp.snapshot("o", "n", stale_s=15, ch=ch)
    assert snap.now == NOW.replace(tzinfo=UTC)
    assert len(snap.busy) == 1 and next(iter(snap.busy)).startswith("o\x1fn\x1f3@")
    assert snap.written == (NOW - timedelta(seconds=2)).replace(tzinfo=UTC)
    assert len(ch.reads[0]) == gp.SLOTS + 1


@pytest.mark.asyncio
async def test_a_keeper_claim_that_lost_and_reads_no_winner_raises() -> None:
    # Fails when a claim whose insert lost answers a format the store does not show it,
    # which its process would keep for good.
    class _Unreadable(_Keeper):
        async def query_one(
            self, sql: str, params: dict[str, Any] | None = None, settings: Any = None
        ) -> dict[str, Any] | None:
            return None

    ch = _Unreadable()
    ch.keys["o\x1fn\x1ff"] = (NOW, gp.LINK_FORMAT + 1)
    with pytest.raises(LookupError, match="o/n is not readable"):
        await gp.claim_link_format("o", "n", gp.LINK_FORMAT, ch=ch)


@pytest.mark.asyncio
async def test_a_keeper_link_format_is_claimed_once_and_never_stored_as_a_slot_in_flight() -> None:
    # Fails when a second claim overwrites the first, answers its own value, or a format
    # is stored at 0, which the sweep of stale slots deletes.
    ch = _Keeper()
    assert await gp.link_format("o", "n", ch=ch) is None
    assert await gp.claim_link_format("o", "n", gp.LINK_FORMAT, ch=ch) == gp.LINK_FORMAT
    assert await gp.claim_link_format("o", "n", gp.LEGACY, ch=ch) == gp.LINK_FORMAT
    assert await gp.link_format("o", "n", ch=ch) == gp.LINK_FORMAT
    assert ch.keys["o\x1fn\x1ff"][1] == gp.LINK_FORMAT + 1
    assert await gp.claim_link_format("o", "m", gp.LEGACY, ch=ch) == gp.LEGACY
    assert ch.keys["o\x1fm\x1ff"][1] > 0
    assert ch.sql == ["INSERT", "INSERT", "INSERT"]
    # A walk's snapshot reads its slots and its write key, never the format key.
    await gp.snapshot("o", "n", stale_s=15, ch=ch)
    assert "o\x1fn\x1ff" not in ch.reads[-1]


@pytest.mark.asyncio
async def test_a_namespace_with_no_key_is_claimed_again_at_the_format_kept_beside_its_links() -> (
    None
):
    # Fails when a Keeper a restore left empty reads a namespace as having no format,
    # so its reads follow every open fact and its next write records it as legacy; or
    # when a namespace whose key is there reads the kept copy too.
    ch = _Keeper()
    await gp.keep_link_format("o", "n", gp.LINK_FORMAT, ch=ch)
    await gp.keep_link_format("o", "old", gp.LEGACY, ch=ch)
    assert ch.keys == {} and ch.sql == []  # keeping a format claims no key
    # A format already kept is read and not stored again.
    await gp.keep_link_format("o", "n", gp.LINK_FORMAT, ch=ch)
    assert ch.kept == {("o", "n"): [gp.LINK_FORMAT], ("o", "old"): [gp.LEGACY]}
    ch.kept_reads.clear()

    assert await gp.link_format("o", "n", ch=ch) == gp.LINK_FORMAT
    assert await gp.link_format("o", "old", ch=ch) == gp.LEGACY
    assert ch.keys["o\x1fn\x1ff"][1] == gp.LINK_FORMAT + 1
    assert ch.keys["o\x1fold\x1ff"][1] == gp.LEGACY + 1
    assert ch.kept_reads == [("o", "n"), ("o", "old")]

    # With its key back, a namespace is read by the key alone, and one with neither
    # has no format.
    assert await gp.link_format("o", "n", ch=ch) == gp.LINK_FORMAT
    assert await gp.link_format("o", "none", ch=ch) is None
    assert ch.kept_reads == [("o", "n"), ("o", "old"), ("o", "none")]
    assert await gp.claim_link_format("o", "n", gp.LEGACY, ch=ch) == gp.LINK_FORMAT


BUSY = RuntimeError(
    "Code: 286. DB::Exception: Quorum for previous write has not been satisfied yet. "
    "(UNSATISFIED_QUORUM_FOR_PREVIOUS_WRITE) (version 26.5.1.1)"
)


@pytest.mark.asyncio
async def test_a_kept_format_refused_by_a_busy_quorum_is_sent_again_and_any_other_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fails when the first writes of two namespaces at once fail one of them, or when
    # an insert no majority acknowledged answers as stored.
    monkeypatch.setattr(gp, "_BUSY_PAUSE_S", (0.0, 0.0))
    ch = _Keeper()
    ch.refuse_kept = [BUSY, BUSY]
    await gp.keep_link_format("o", "n", gp.LINK_FORMAT, ch=ch)
    assert ch.kept == {("o", "n"): [gp.LINK_FORMAT]} and ch.refuse_kept == []

    ch.refuse_kept = [RuntimeError("Code: 319. DB::Exception: Unknown quorum status")]
    with pytest.raises(RuntimeError, match="319"):
        await gp.keep_link_format("o", "m", gp.LINK_FORMAT, ch=ch)
    monkeypatch.setattr(gp, "_KEEP_WAIT_S", -1.0)  # the wait is over
    ch.refuse_kept = [BUSY]
    with pytest.raises(RuntimeError, match="286"):
        await gp.keep_link_format("o", "m", gp.LINK_FORMAT, ch=ch)
    assert ("o", "m") not in ch.kept


@pytest.mark.asyncio
async def test_a_refused_read_of_the_kept_format_does_not_stop_its_insert_and_never_reads_as_none() -> (
    None
):
    # Fails when a table whose last quorum part is gone stays unreadable for good, since
    # only a quorum insert makes it readable again; or when a refused read answers that
    # a namespace has no format, which its next write would record as legacy.
    ch = _Keeper()
    ch.refuse_read = RuntimeError(
        "Code: 289. DB::Exception: Replica doesn't have part 'all_0_0_1' which was "
        "successfully written to quorum of other replicas. (REPLICA_IS_NOT_IN_QUORUM)"
    )
    await gp.keep_link_format("o", "n", gp.LINK_FORMAT, ch=ch)
    assert ch.kept == {("o", "n"): [gp.LINK_FORMAT]}
    with pytest.raises(RuntimeError, match="REPLICA_IS_NOT_IN_QUORUM"):
        await gp.link_format("o", "none", ch=ch)
    ch.refuse_read = TimeoutError("timed out")
    with pytest.raises(TimeoutError):
        await gp.keep_link_format("o", "m", gp.LINK_FORMAT, ch=ch)
    assert ("o", "m") not in ch.kept


class _Postgres:
    """Records each pooled statement and its arguments."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.row: dict[str, Any] = {}
        self.fail: Exception | None = None

    async def execute(self, sql: str, *args: Any) -> str:
        self.calls.append((" ".join(sql.split()), args))
        if self.fail is not None:
            raise self.fail
        return "INSERT 0 1"

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any]:
        self.calls.append((" ".join(sql.split()), args))
        return self.row


@pytest.fixture
def postgres(monkeypatch: pytest.MonkeyPatch) -> _Postgres:
    from server.settings import settings

    monkeypatch.setattr(settings, "storage_authority", "postgres")
    fake = _Postgres()
    monkeypatch.setattr(pg, "execute", fake.execute)
    monkeypatch.setattr(pg, "fetchrow", fake.fetchrow)
    return fake


@pytest.mark.asyncio
async def test_a_postgres_begin_clears_its_stale_rows_and_inserts_a_token_in_one_statement(
    postgres: _Postgres,
) -> None:
    token = await gp.begin("o", "n", stale_s=15)
    assert token is not None
    [(sql, args)] = postgres.calls
    assert sql.startswith("WITH stale AS ( DELETE FROM loom.graph_inflight")
    assert "started_at < clock_timestamp() - make_interval(secs => $4)" in sql
    assert "INSERT INTO loom.graph_inflight (org, namespace, token)" in sql
    assert args == ("o", "n", uuid.UUID(token), 15.0)


@pytest.mark.asyncio
async def test_a_failed_postgres_begin_is_uncertain_and_names_its_token(
    postgres: _Postgres,
) -> None:
    postgres.fail = ConnectionError("reset")
    with pytest.raises(gp.BeginUncertain) as e:
        await gp.begin("o", "n", stale_s=15)
    assert postgres.calls[0][1][2] == uuid.UUID(e.value.token)


@pytest.mark.asyncio
async def test_a_postgres_end_deletes_its_own_token_even_when_uncertain_or_late(
    postgres: _Postgres,
) -> None:
    # A row's token is fresh, so no other projection can hold it: an uncertain begin
    # (it may have committed) or a long hold still deletes it.
    token = str(uuid.uuid4())
    await gp.end("o", "n", token, held_s=0.2, stale_s=15)
    await gp.end("o", "n", token, held_s=14.5, stale_s=15)
    await gp.end("o", "n", token, held_s=0.2, stale_s=15, certain=False)
    delete = "DELETE FROM loom.graph_inflight WHERE org = $1 AND namespace = $2 AND token = $3"
    assert postgres.calls == [(delete, ("o", "n", uuid.UUID(token)))] * 3


@pytest.mark.asyncio
async def test_postgres_writes_raise_each_namespace_once_per_call_in_byte_order(
    postgres: _Postgres,
) -> None:
    await gp.note_writes([("o", "b"), ("o", "B"), ("o", "b"), ("O", "a"), ("o", "\u00e9")])
    [(sql, args)] = postgres.calls
    assert args == (["O", "o", "o", "o"], ["a", "B", "b", "\u00e9"])
    assert 'ORDER BY k.org COLLATE "C", k.namespace COLLATE "C"' in sql
    assert "ON CONFLICT (org, namespace) DO UPDATE SET generation = w.generation + 1" in sql
    assert "written_at = greatest(w.written_at, clock_timestamp())" in sql
    await gp.note_writes([])
    assert len(postgres.calls) == 1


@pytest.mark.asyncio
async def test_a_postgres_snapshot_reads_the_clock_the_generation_and_the_live_tokens(
    postgres: _Postgres,
) -> None:
    token = uuid.uuid4()
    postgres.row = {"now": NOW, "generation": 7, "written_at": NOW, "busy": [str(token)]}
    snap = await gp.snapshot("o", "n", stale_s=15)
    assert snap == gp.Snapshot(
        now=NOW.replace(tzinfo=UTC),
        busy=frozenset({str(token)}),
        written=NOW.replace(tzinfo=UTC),
        generation=7,
    )
    [(sql, args)] = postgres.calls
    assert "i.started_at > clock_timestamp() - make_interval(secs => $3)" in sql
    # The row a format claim makes stands at generation 0: its time is no write's.
    assert "CASE WHEN w.generation > 0 THEN w.written_at END AS written_at" in sql
    assert args == ("o", "n", 15.0)
    postgres.row = {"now": NOW, "generation": None, "written_at": None, "busy": []}
    snap = await gp.snapshot("o", "n", stale_s=15)
    assert (snap.generation, snap.written, snap.busy) == (0, None, frozenset())


@pytest.mark.asyncio
async def test_a_postgres_link_format_is_set_once_on_the_namespaces_write_row(
    postgres: _Postgres,
) -> None:
    # Fails when a claim overwrites a recorded format, raises the write generation, or a
    # namespace with no format recorded reads as one.
    postgres.row = {"link_format": gp.LINK_FORMAT}
    assert await gp.claim_link_format("o", "n", gp.LEGACY) == gp.LINK_FORMAT
    [(sql, args)] = postgres.calls
    assert args == ("o", "n", gp.LEGACY)
    assert "VALUES ($1, $2, 0, clock_timestamp(), $3)" in sql
    assert "SET link_format = coalesce(w.link_format, EXCLUDED.link_format)" in sql
    assert "generation = " not in sql.split("ON CONFLICT")[1]
    postgres.row = {"link_format": None}
    ch = _Keeper()
    assert await gp.link_format("o", "n", ch=ch) is None
    assert postgres.calls[-1] == (
        "SELECT link_format FROM loom.graph_writes WHERE org = $1 AND namespace = $2",
        ("o", "n"),
    )
    assert ch.kept_reads == [("o", "n")] and ch.keys == {}


@pytest.mark.asyncio
@pytest.mark.relink_cursor  # the gate and the claim run as they are
async def test_a_namespace_with_no_postgres_format_is_claimed_at_the_one_kept_beside_its_links(
    postgres: _Postgres, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fails when a deployment that switched its memory authority reads a namespace whose
    # links are keyed from the first as having no format, so its reads follow every open
    # fact and its next write, which finds the links, records it as legacy; or when a
    # format recorded under the Postgres authority is not kept beside the links.
    class _Switched(_Postgres):
        async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any]:
            self.calls.append((" ".join(sql.split()), args))
            if sql.lstrip().startswith("SELECT link_format"):
                return {"link_format": None}  # the mover copies no `graph_writes` row
            return {"link_format": args[2]}

    switched = _Switched()
    monkeypatch.setattr(pg, "fetchrow", switched.fetchrow)
    monkeypatch.setattr(gp, "link_format", _LINK_FORMAT)
    ch = _Keeper()
    ch.kept[("o", "n")] = [gp.LINK_FORMAT]
    assert await gp.link_format("o", "n", ch=ch) == gp.LINK_FORMAT
    assert await gp.link_format("o", "none", ch=ch) is None
    claims = [args for sql, args in switched.calls if "INTO loom.graph_writes" in sql]
    assert claims == [("o", "n", gp.LINK_FORMAT)]
    assert ch.keys == {} and ch.sql == []  # no KeeperMap statement under this authority

    await gp.keep_link_format("o", "m", gp.LEGACY, ch=ch)
    assert ch.kept[("o", "m")] == [gp.LEGACY]

    # Through the gate, with no sweep: a read of such a namespace is tested against its
    # rows, and a write into one records the kept format without a probe for links,
    # which would find the links ClickHouse still holds.
    from server.memory.app import graph_support
    from server.memory.store import graph_relink as relink_store

    async def probed(*_: Any, **__: Any) -> bool:
        raise AssertionError("a namespace with a kept format is probed for links")

    monkeypatch.setattr(gp, "_default_client", lambda: ch)
    monkeypatch.setattr(relink_store, "holds_links", probed)
    ch.kept[("o", "read")] = [gp.LINK_FORMAT]
    ch.kept[("o", "written")] = [gp.LINK_FORMAT]
    graph_support.forget()
    try:
        assert await graph_support.born_keyed("o", "read")
        await graph_support.claim("o", "written", ch=ch)
        assert await graph_support.born_keyed("o", "written")
    finally:
        graph_support.forget()
    assert ("o", "written", gp.LINK_FORMAT) in [a for sql, a in switched.calls if "INTO" in sql]
    assert ch.kept[("o", "written")] == [gp.LINK_FORMAT]  # kept already: no second row


class _Cluster:
    """`loom.graph_link_formats` on two replicas, and `loom.graph_writes` in Postgres.

    A row is on the replica that took its insert, and on the other once `arrive` runs.
    A sequential read answers only from rows a quorum insert wrote, as it does on a
    self-hosted ReplicatedMergeTree: on a replica that lacks one of them it is refused,
    or, with `waits`, answers once it holds them, as on a shared engine."""

    def __init__(self, *, waits: bool) -> None:
        self.waits = waits
        # (org, namespace, format, by a quorum insert, the replicas that hold it)
        self.rows: list[tuple[str, str, int, bool, set[int]]] = []
        self.writes: dict[tuple[str, str], int] = {}
        self.refuse: list[Exception] = []
        self.replicas = [_Replica(self, 0), _Replica(self, 1)]

    def arrive(self) -> None:
        for *_, held in self.rows:
            held.update({0, 1})

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
        at = (args[0], args[1])
        if sql.lstrip().startswith("SELECT link_format"):
            return {"link_format": self.writes[at]} if at in self.writes else None
        assert "INTO loom.graph_writes" in sql
        return {"link_format": self.writes.setdefault(at, args[2])}


class _Replica:
    def __init__(self, cluster: _Cluster, index: int) -> None:
        self.cluster, self.index = cluster, index

    async def insert(self, table: str, rows: list[dict[str, Any]], settings: Any = None) -> None:
        assert table == gp.FORMATS
        if self.cluster.refuse:
            raise self.cluster.refuse.pop(0)
        quorum = bool(settings.get("insert_quorum")) and settings.get("insert_quorum_parallel") == 0
        for row in rows:
            at = (row["org"], row["namespace"], row["format"], quorum, {self.index})
            self.cluster.rows.append(at)

    async def query_one(
        self, sql: str, params: dict[str, Any] | None = None, settings: Any = None
    ) -> dict[str, Any] | None:
        assert gp.FORMATS in sql
        mine = [r for r in self.cluster.rows if (r[0], r[1]) == (params["org"], params["ns"])]
        if "select_sequential_consistency = 1" in sql:
            missing = [r for r in self.cluster.rows if r[3] and self.index not in r[4]]
            if missing and not self.cluster.waits:
                raise RuntimeError(
                    "Code: 289. DB::Exception: Replica doesn't have part which was "
                    "successfully written to quorum of other replicas. (REPLICA_IS_NOT_IN_QUORUM)"
                )
            seen = [r[2] for r in mine if r[3]]
        else:
            seen = [r[2] for r in mine if self.index in r[4]]
        return {"format": min(seen)} if seen else None


@pytest.fixture
def cluster(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> _Cluster:
    """A deployment that switched to the Postgres authority: `graph_writes` is empty and
    both replicas hold the namespace's links. The gate and the claim run as they are."""
    from server.memory.app import graph_support
    from server.memory.store import graph_relink as relink_store
    from server.settings import settings

    async def held(*_: Any, **__: Any) -> bool:
        return True

    made = _Cluster(waits=getattr(request, "param", False))
    monkeypatch.setattr(settings, "storage_authority", "postgres")
    monkeypatch.setattr(pg, "fetchrow", made.fetchrow)
    monkeypatch.setattr(gp, "link_format", _LINK_FORMAT)
    monkeypatch.setattr(gp, "_default_client", lambda: made.replicas[1])
    monkeypatch.setattr(relink_store, "holds_links", held)
    graph_support.forget()
    return made


@pytest.mark.asyncio
@pytest.mark.relink_cursor
@pytest.mark.parametrize("first", ["read", "claim"])
@pytest.mark.parametrize("cluster", [False, True], indirect=True, ids=["refused", "waits"])
async def test_a_replica_behind_the_kept_format_never_records_the_namespace_as_legacy(
    cluster: _Cluster, first: str
) -> None:
    # Fails when the format is kept by an insert only its own replica waits for, or is
    # read without sequential consistency: the other replica then reads no format, its
    # gate answers False, and its next write finds the links and records `LEGACY` for
    # good, though every link of the namespace carries its row's key.
    from server.memory.app import graph_support

    ahead, behind = cluster.replicas
    await gp.keep_link_format("o", "n", gp.LINK_FORMAT, ch=ahead)

    async def read() -> bool:
        return await graph_support.born_keyed("o", "n")

    async def claim() -> bool:
        await graph_support.claim("o", "n", ch=behind)
        return True

    steps = [read, claim] if first == "read" else [claim, read]
    for step in steps:
        if cluster.waits:
            assert await step()
        else:
            with pytest.raises(RuntimeError, match="REPLICA_IS_NOT_IN_QUORUM"):
                await step()
            assert cluster.writes == {}  # nothing recorded from a read that was refused
    cluster.arrive()
    graph_support.forget()
    for step in steps:
        assert await step()
    assert cluster.writes == {("o", "n"): gp.LINK_FORMAT}
    assert [r[2] for r in cluster.rows] == [gp.LINK_FORMAT]


@pytest.mark.asyncio
@pytest.mark.relink_cursor
async def test_a_kept_format_no_majority_holds_fails_the_claim_and_its_replay_claims_the_same(
    cluster: _Cluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fails when a claim whose quorum insert failed returns, so its caller writes a link
    # whose format no other replica and no backup holds; or when the replay, which finds
    # no link, records another format than the first attempt claimed.
    from server.memory.app import graph_support
    from server.memory.store import graph_relink as relink_store

    async def none_held(*_: Any, **__: Any) -> bool:
        return False

    monkeypatch.setattr(relink_store, "holds_links", none_held)
    writer = cluster.replicas[0]
    cluster.refuse = [TimeoutError("Code: 319. Unknown status, client must retry")]
    with pytest.raises(TimeoutError):
        await graph_support.claim("o", "new", ch=writer)
    assert cluster.rows == []
    await graph_support.claim("o", "new", ch=writer)
    assert cluster.writes == {("o", "new"): gp.LINK_FORMAT}
    assert [r[:4] for r in cluster.rows] == [("o", "new", gp.LINK_FORMAT, True)]


@pytest.mark.asyncio
@pytest.mark.relink_cursor
async def test_a_namespace_that_held_links_before_its_format_stays_legacy_on_both_replicas(
    cluster: _Cluster,
) -> None:
    # Fails when a namespace whose links predate its format reads as keyed from the
    # first, on the replica that claimed it or on the other after a switch.
    from server.memory.app import graph_support

    ahead, behind = cluster.replicas
    await graph_support.claim("o", "old", ch=ahead)
    assert cluster.writes == {("o", "old"): gp.LEGACY}
    assert [r[:4] for r in cluster.rows] == [("o", "old", gp.LEGACY, True)]
    cluster.arrive()
    cluster.writes.clear()  # a second switch of the authority
    graph_support.forget()
    assert not await graph_support.born_keyed("o", "old")
    await graph_support.claim("o", "old", ch=behind)
    assert cluster.writes == {("o", "old"): gp.LEGACY} and len(cluster.rows) == 1


@pytest.mark.asyncio
async def test_under_the_clickhouse_authority_no_postgres_statement_is_sent(
    monkeypatch: pytest.MonkeyPatch, postgres: _Postgres
) -> None:
    from server.memory.app import graph_write_marks as gwm
    from server.settings import settings

    monkeypatch.setattr(settings, "storage_authority", "clickhouse")
    ch = _Keeper()
    monkeypatch.setattr(gp, "_default_client", lambda: ch)
    try:
        await gwm.track("o", "n", None)
        gwm.note_write("o", "m")
        await gwm.drain(timeout_s=2.0)
        marks = await gwm.last_write("o", "n", wait_s=0.0)
    finally:
        gwm._reset_for_tests()
    assert ch.sql and postgres.calls == []
    assert marks.generation is None


@pytest.mark.asyncio
async def test_under_the_postgres_authority_no_mark_reaches_clickhouse(
    monkeypatch: pytest.MonkeyPatch, postgres: _Postgres
) -> None:
    """The KeeperMap is neither written nor read: no ClickHouse client is asked for."""
    from server.memory.app import graph_write_marks as gwm

    def no_clickhouse() -> Any:
        raise AssertionError("a graph mark reached ClickHouse")

    monkeypatch.setattr(gp, "_default_client", no_clickhouse)
    postgres.row = {"now": NOW, "generation": 3, "written_at": None, "busy": []}
    try:
        await gwm.track("o", "n", None)
        gwm.note_write("o", "m")
        await gwm.drain(timeout_s=2.0)
        marks = await gwm.last_write("o", "n", wait_s=0.0)
    finally:
        gwm._reset_for_tests()
    kinds = [sql.split()[0] for sql, _ in postgres.calls]
    assert kinds[0] == "WITH" and "DELETE" in kinds and "INSERT" in kinds
    assert marks.generation == 3 and not marks.write_now
