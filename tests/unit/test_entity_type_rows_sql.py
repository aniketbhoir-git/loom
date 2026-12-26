"""The entity type statements on clickhouse-local, against the tables as schema.sql has
them: the writer's rows read back column by column, the count by entity over the rows
that hold their value (`TYPE_HOLDER_SQL`), at most `VOTE_SAMPLE` of them per entity and
of the accepted types alone, each voting for its latest typing (`typed_at`), one row's
typing of a value (`typing_of`), the names typed in a row's value (`typed_names`), the
entities of a type set, and the entities of each type by their rows' latest typings."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from server.identity.app import namespace_ontology
from server.identity.domain.ontology_offer import OfferedType
from server.identity.domain.type_tree import TypeEntry, build
from server.identity.store import ontology as ontology_store
from server.memory.api.models_bulk import MemoryBulkSetInput, _BulkSetEntry
from server.memory.app.identity import EntityIdentity
from server.memory.app.projections import value_sha256, write_entity_types
from server.memory.store import entity_repair, entity_type_rows
from tests.unit.clickhouse_local import CLICKHOUSE, KeptCH, ddl

pytestmark = pytest.mark.skipif(CLICKHOUSE is None, reason="needs the clickhouse binary")

A, B, C, D, E, F, G, H, J = (f"00000000-0000-0000-0000-00000000000{n:x}" for n in range(1, 10))
SHA = {m: f"{n}" * 64 for n, m in enumerate((A, B, C, D, E, F, G, H, J), start=1)}
COLUMNS = (
    "SELECT org, namespace, entity, entity_type, toString(memory_id) AS memory_id, user_id,"
    " content_sha256, agent, session_id, memory_key, toString(typed_at) AS typed_at"
    " FROM loom.entity_type_rows FINAL ORDER BY org, entity, memory_id"
)
EPOCH = "1970-01-01 00:00:00.000"


def _row(
    entity: str,
    entity_type: str,
    memory_id: str,
    org: str = "o",
    sha: str = "",
    key: str = "",
    at: int = 0,
) -> dict[str, Any]:
    """A type row of the `loom.memory` row `_memory` writes for `memory_id`, typed `at`
    seconds into 2026 (0: by a build before `typed_at`)."""
    return {
        "org": org,
        "namespace": "n",
        "entity": entity,
        "entity_type": entity_type,
        "memory_id": memory_id,
        "user_id": "u",
        "content_sha256": sha or SHA[memory_id],
        "agent": "a",
        "session_id": "-",
        "memory_key": key or f"k/{memory_id}",
        **({"typed_at": datetime(2026, 1, 1, 0, 0, at)} if at else {}),
    }


def _memory(memory_id: str, sha: str, version: int = 1, **state: str) -> str:
    """A `loom.memory` row; `state` sets columns by name to SQL values."""
    cols = {"version": str(version), "memory_id": f"'{memory_id}'", "content_sha256": f"'{sha}'"}
    cols.update(state)
    return (
        "INSERT INTO loom.memory (org, namespace, agent, user_id, session_id, memory_key, "
        f"memory_type, value, {', '.join(cols)}) VALUES ('o', 'n', 'a', 'u', '-', "
        f"'k/{memory_id}', 'semantic', 'v', {', '.join(cols.values())})"
    )


@pytest.mark.asyncio
async def test_the_writer_stores_every_column_of_each_named_entity(tmp_path: Path) -> None:
    ch = KeptCH(tmp_path, ddl("entity_type_rows"))
    bulk = MemoryBulkSetInput(
        org="o",
        namespace="n",
        agent="a",
        user_id="u",
        entries=[_BulkSetEntry(memory_key="k", value="Maria runs billing.", entities=["maria"])],
    )
    entry = bulk.entries[0]
    entry._types = {"maria": "person"}
    sha = value_sha256(entry)
    at = datetime(2026, 1, 2, 3, 4, 5, 678000)
    await write_entity_types(bulk, [(entry, A, sha)], {}, typed_at=at, ch=ch)
    assert len(sha) == 64
    assert await ch.query_all(COLUMNS) == [
        {**_row("maria", "person", A, sha=sha, key="k"), "typed_at": "2026-01-02 03:04:05.678"}
    ]


@pytest.mark.asyncio
async def test_a_type_counts_while_its_row_holds_the_value_its_window_ended_or_not(
    tmp_path: Path,
) -> None:
    ch = KeptCH(
        tmp_path,
        "SET enable_quantized_codec = 1",
        ddl("memory"),
        ddl("entity_type_rows"),
        _memory(A, SHA[A]),
        _memory(B, SHA[B]),
        _memory(C, SHA[C], tombstoned_at="now()"),  # deleted
        _memory(D, "e" * 64),  # revised since it typed its entities
        _memory(E, SHA[E], status="'superseded'"),
        _memory(F, SHA[F], status="'rejected'"),
        _memory(G, SHA[G], sensitivity="'high'"),
        _memory(H, SHA[H], expires_at="now() - INTERVAL 1 DAY"),
        _memory(J, SHA[J], valid_to="now() - INTERVAL 1 DAY"),
    )
    await ch.insert(
        "loom.entity_type_rows",
        [
            _row("maria", "person", A),
            _row("maria", "person", A),  # a replay
            _row("billing api", "service", A),
            _row("maria", "team", B),
            *(_row("maria", "team", m) for m in (C, D, E, F, G, H)),
            _row("atlas", "team", D),
            _row("ledger", "service", J),
            _row("maria", "person", B, org="other"),
            # Read without the org filter, these two would type `ledger` `team` in org `o`.
            _row("ledger", "team", J, org="other"),
            _row("ledger", "team", A, org="other"),
        ],
    )
    entities = ["maria", "billing api", "atlas", "ledger", "nobody"]

    async def types(accepted: tuple[str, ...] = ("person", "team", "service")) -> dict[str, str]:
        return await entity_type_rows.entity_types(
            ch, org="o", namespace="n", entities=entities, accepted=accepted
        )

    # One vote each for `person` and `team`: the deleted, revised, retired, 'high' and
    # expired rows do not count, the replay counts once, and the first by name wins the
    # tie. A row whose validity window has ended still types its entity.
    assert await types() == {
        "maria": "person",
        "billing api": "service",
        "ledger": "service",
    }
    # A type the snapshot does not accept is not served and takes no vote.
    assert await types(("team",)) == {"maria": "team"}
    assert await types(()) == {}
    # Restoring the value that typed `atlas` brings its vote back.
    await ch.execute(_memory(D, SHA[D], version=2))
    assert await types(("team",)) == {"maria": "team", "atlas": "team"}


@pytest.mark.asyncio
async def test_an_entity_typed_in_more_rows_than_the_sample_is_voted_on_the_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = (A, B, C, D, E, F, G, H, J)
    ch = KeptCH(
        tmp_path,
        "SET enable_quantized_codec = 1",
        ddl("memory"),
        ddl("entity_type_rows"),
        *(_memory(m, SHA[m]) for m in ids),
    )
    await ch.insert(
        "loom.entity_type_rows",
        [
            *(_row("maria", "team" if m in (D, B, H) else "person", m) for m in ids),
            _row("atlas", "team", A),
        ],
    )

    async def types() -> dict[str, str]:
        return await entity_type_rows.entity_types(
            ch, org="o", namespace="n", entities=["maria", "atlas"], accepted=("person", "team")
        )

    assert await types() == {"maria": "person", "atlas": "team"}
    # Six rows say `person` and three `team`; by cityHash64 of the id, the first three are
    # D, B and H, which say `team`.
    monkeypatch.setattr(entity_type_rows, "VOTE_SAMPLE", 3)
    assert await types() == {"maria": "team", "atlas": "team"}


@pytest.mark.asyncio
async def test_a_revised_rows_older_types_take_no_place_in_the_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = (A, B, C, D, E, F, G, H, J)
    ch = KeptCH(
        tmp_path,
        "SET enable_quantized_codec = 1",
        ddl("memory"),
        ddl("entity_type_rows"),
        *(_memory(m, SHA[m]) for m in ids),
    )
    await ch.insert(
        "loom.entity_type_rows",
        [
            *(_row("maria", "team" if m in (B, H) else "person", m) for m in ids),
            # Three earlier versions of D, first by the hash: their rows no longer vote.
            *(_row("maria", "person", D, sha=c * 64) for c in "efa"),
            _row("maria", "person", D),  # a replay
        ],
    )

    async def types() -> dict[str, str]:
        return await entity_type_rows.entity_types(
            ch, org="o", namespace="n", entities=["maria"], accepted=("person", "team")
        )

    assert await types() == {"maria": "person"}
    # The three rows are D, B and H, each once: `team` two votes to one. Taking type rows
    # instead, D's five would fill the sample.
    monkeypatch.setattr(entity_type_rows, "VOTE_SAMPLE", 3)
    assert await types() == {"maria": "team"}


@pytest.mark.asyncio
async def test_a_row_whose_value_was_given_two_types_votes_once(tmp_path: Path) -> None:
    """A's value typed `team` by one extraction and `service` by a later one: A votes for
    `service`, the first by name, and ties B's `team`, which the name order breaks."""
    ch = KeptCH(
        tmp_path,
        "SET enable_quantized_codec = 1",
        ddl("memory"),
        ddl("entity_type_rows"),
        _memory(A, SHA[A]),
        _memory(B, SHA[B]),
    )
    await ch.insert(
        "loom.entity_type_rows",
        [_row("ledger", "team", A), _row("ledger", "service", A), _row("ledger", "team", B)],
    )
    got = await entity_type_rows.entity_types(
        ch, org="o", namespace="n", entities=["ledger"], accepted=("service", "team")
    )
    assert got == {"ledger": "service"}  # counting A for both would give `team` two votes


@pytest.mark.asyncio
async def test_each_row_votes_for_the_latest_typing_of_its_value(tmp_path: Path) -> None:
    """A re-type or a clear of an unchanged value takes effect: per row, the typing with the
    latest `typed_at` votes, and a clear (type '') gives no vote. A clear and a type of one
    instant (an older build's copies, all at 0) keep the type. A latest typing to a type no
    longer accepted is left out, and the typing before it votes."""
    ch = KeptCH(
        tmp_path,
        "SET enable_quantized_codec = 1",
        ddl("memory"),
        ddl("entity_type_rows"),
        *(_memory(m, SHA[m]) for m in (A, B, C, D)),
    )
    await ch.insert(
        "loom.entity_type_rows",
        [
            _row("maria", "person", A),
            _row("maria", "team", A, at=2),  # re-typed
            _row("atlas", "team", B, at=1),
            _row("atlas", "", B, at=3),  # cleared
            _row("billing", "service", C),
            _row("billing", "", C),  # a clear of the same instant
            _row("ledger", "team", D, at=1),
            _row("ledger", "place", D, at=2),  # a type since retired
            _row("nobody", "", D, at=1),  # a clear alone: no place in the sample, no vote
        ],
    )
    got = await entity_type_rows.entity_types(
        ch,
        org="o",
        namespace="n",
        entities=["maria", "atlas", "billing", "ledger", "nobody"],
        accepted=("person", "service", "team"),
    )
    assert got == {"maria": "team", "billing": "service", "ledger": "team"}


@pytest.mark.asyncio
async def test_a_rows_typing_of_a_value_is_its_latest_for_each_name_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The typing the vote counts: the latest of each name asked, a typing to a type no
    longer accepted left out, so the one before it is the typing. With it, the latest
    typing of the names asked in any value of the row, which a kept typing is stamped
    past. The read is capped as the vote's is."""
    ch = KeptCH(tmp_path, ddl("entity_type_rows"))
    await ch.insert(
        "loom.entity_type_rows",
        [
            _row("maria", "team", A, at=1),
            _row("maria", "person", A, at=2),
            _row("atlas", "team", A, at=1),
            _row("atlas", "", A, at=2),  # cleared
            _row("billing", "service", A),
            _row("billing", "place", A, at=3),  # a type since retired
            _row("ledger", "service", A),  # not asked
            _row("maria", "team", A, sha="e" * 64, at=3),  # another value
            _row("maria", "team", B, at=3),  # another row
        ],
    )
    accepted = ("person", "service", "team")

    async def typing(
        names: list[str], accepted: tuple[str, ...] = accepted
    ) -> tuple[dict[str, str], Any]:
        return await entity_type_rows.typing_of(
            ch,
            org="o",
            namespace="n",
            memory_id=A,
            content_sha256=SHA[A],
            names=names,
            accepted=accepted,
        )

    assert await typing(["maria", "atlas", "billing", "nobody"]) == (
        {"maria": "person", "billing": "service"},
        datetime(2026, 1, 1, 0, 0, 3),  # maria's typing of another value; place is not accepted
    )
    assert await typing(["atlas"]) == ({}, datetime(2026, 1, 1, 0, 0, 2))
    assert await typing([]) == ({}, None)
    assert await typing(["maria"], accepted=()) == ({}, None)
    monkeypatch.setattr(entity_type_rows, "MAX_ROWS_READ", 1)
    with pytest.raises(Exception, match="Code: 158"):
        await typing(["maria"])


@pytest.mark.asyncio
async def test_the_names_typed_in_a_rows_value_are_read_by_key_range_on_each_name_asked(
    tmp_path: Path,
) -> None:
    """Every name asked that a typing names in each value asked, whatever its latest typing:
    a clear alone names none, and another value of the row, another row or a name not asked
    is left out. With them, each row's latest typing or clear of a name asked, in any of its
    values. The read takes the key range of each name asked: the row also types 2,000
    other names, so its id's bloom filter alone would pass every granule."""
    ch = KeptCH(tmp_path, ddl("entity_type_rows"))
    await ch.insert(
        "loom.entity_type_rows",
        [
            _row("maria", "team", A, at=1),
            _row("atlas", "team", A, at=1),
            _row("atlas", "", A, at=2),  # cleared since: a clear again changes nothing
            _row("nobody", "", A, at=1),  # a clear alone
            _row("ledger", "team", A, sha="e" * 64, at=4),  # another value
            _row("billing", "service", B),  # another row
            _row("ivy", "team", C),
            _row("zed", "team", A, at=9),  # not asked
        ],
    )
    await ch.execute(
        "INSERT INTO loom.entity_type_rows (org, namespace, entity, entity_type, memory_id,"
        " user_id, content_sha256, agent, session_id, memory_key)"
        " SELECT 'o', 'n', concat('other ', leftPad(toString(number), 4, '0')), 'team',"
        f" toUUID('{A}'), 'u', '{'f' * 64}', 'a', '-', 'k/{A}' FROM numbers(2000)"
    )
    sent: list[tuple[str, dict[str, Any]]] = []

    class Spy:
        async def query_all(self, sql: str, params: Any = None, **kw: Any) -> list[Any]:
            sent.append((sql, params))
            return await ch.query_all(sql, params=params, **kw)

    asked = {"maria", "atlas", "nobody", "ledger", "billing", "ivy"}
    got = await entity_type_rows.typed_names(
        Spy(), org="o", namespace="n", values={(A, SHA[A]), (C, SHA[C])}, names=asked
    )
    assert got.named == {(A, SHA[A]): {"maria", "atlas"}, (C, SHA[C]): {"ivy"}}
    assert got.latest == {A: datetime(2026, 1, 1, 0, 0, 4), C: datetime(1970, 1, 1)}
    none = await entity_type_rows.typed_names(ch, org="o", namespace="n", values=set(), names=asked)
    assert none == ({}, {})
    unasked = await entity_type_rows.typed_names(
        ch, org="o", namespace="n", values={(A, SHA[A])}, names=()
    )
    assert unasked == ({}, {})
    ((sql, params),) = sent
    # The names asked share a 128-row granule; the table holds 2,008 rows in 16.
    assert ch.rows_read(sql, params) <= 2 * 128


@pytest.mark.asyncio
async def test_a_copy_of_a_rows_type_votes_keeps_when_each_was_typed(tmp_path: Path) -> None:
    """A rename or a repair copies the votes with their `typed_at`, clears included, so the
    latest typing stays the latest under the new name."""
    ch = KeptCH(tmp_path, ddl("entity_type_rows"))
    await ch.insert(
        "loom.entity_type_rows", [_row("beta", "team", A, at=1), _row("beta", "", A, at=2)]
    )
    rows = await entity_repair.type_rows(ch, org="o", namespace="n", names=["beta"], ids=[A])
    assert sorted((r["entity_type"], str(r["typed_at"])[:19]) for r in rows) == [
        ("", "2026-01-01 00:00:02"),
        ("team", "2026-01-01 00:00:01"),
    ]


@pytest.mark.asyncio
async def test_past_its_row_cap_the_type_read_fails_and_the_page_has_no_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from server.memory.app import facts

    ch = KeptCH(
        tmp_path,
        "SET enable_quantized_codec = 1",
        ddl("memory"),
        ddl("entity_type_rows"),
        *(_memory(m, SHA[m]) for m in (A, B, C)),
    )
    await ch.insert("loom.entity_type_rows", [_row("maria", "person", m) for m in (A, B, C)])

    async def accepts(org: str, namespace: str) -> SimpleNamespace:
        return SimpleNamespace(types=build([TypeEntry("person", "accepted")]))

    monkeypatch.setattr(namespace_ontology, "load_snapshot", accepts)
    noted: list[str] = []
    monkeypatch.setattr(facts.degradations, "partial", lambda op, reason, *_a: noted.append(reason))
    scope = SimpleNamespace(org="o", namespace="n")
    names = EntityIdentity("o", "n")
    assert await facts.cluster_types(ch, scope, ["maria"], names, op="facts.list") == {
        "maria": "person"
    }
    # Three type rows, read three times, and their memory rows: past a cap of 5 rows.
    monkeypatch.setattr(entity_type_rows, "MAX_ROWS_READ", 5)
    assert await facts.cluster_types(ch, scope, ["maria"], names, op="facts.list") == {}
    assert noted == ["entity_types_unread"]


@pytest.mark.asyncio
async def test_a_type_no_longer_accepted_counts_toward_no_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`entity_type` follows `entity` in the sort key, so the test of the accepted types
    skips the granules that hold only another type's rows: they count toward no cap."""
    retired = [f"00000000-0000-0000-0001-{n:012x}" for n in range(1000)]
    ch = KeptCH(
        tmp_path,
        "SET enable_quantized_codec = 1",
        ddl("memory"),
        ddl("entity_type_rows"),
        _memory(A, SHA[A]),
    )
    await ch.insert(
        "loom.entity_type_rows",
        [_row("maria", "person", A), *(_row("maria", "service", m, sha=SHA[A]) for m in retired)],
    )
    # Read three times, the 1,001 type rows alone would pass the cap; the accepted one's
    # 128-row granule does not.
    monkeypatch.setattr(entity_type_rows, "MAX_ROWS_READ", 1000)
    got = await entity_type_rows.entity_types(
        ch, org="o", namespace="n", entities=["maria"], accepted=("person",)
    )
    assert got == {"maria": "person"}


@pytest.mark.asyncio
async def test_the_type_read_finds_each_memory_row_by_its_sort_key(tmp_path: Path) -> None:
    """The check reads `loom.memory` by all six columns of its sort key; a tuple missing
    one would fall back to reading the namespace."""
    ch = KeptCH(
        tmp_path,
        "SET enable_quantized_codec = 1",
        ddl("memory"),
        ddl("entity_type_rows"),
        _memory(A, SHA[A]),
    )
    await ch.insert("loom.entity_type_rows", [_row("maria", "person", A)])
    sent: list[tuple[str, dict[str, Any]]] = []

    class Spy:
        async def query_all(self, sql: str, params: dict[str, Any], **_: Any) -> list[Any]:
            sent.append((sql, params))
            return []

    await entity_type_rows.entity_types(
        Spy(), org="o", namespace="n", entities=["maria"], accepted=("person",)
    )
    ((sql, params),) = sent
    # EXPLAIN does not expand an IN subquery's plan: explain the `loom.memory` one itself,
    # under the statement's `WITH`.
    voting = sql[sql.index("WITH voting") : sql.index("SELECT entity, row_type")]
    start = sql.index("SELECT memory_id, content_sha256 FROM loom.memory")
    check = sql[start : sql.rindex(")", start, sql.index("GROUP BY"))]
    plan = "\n".join(
        r["explain"]
        for r in await ch.query_all(f"EXPLAIN indexes = 1 {voting}{check}", params=params)
    )
    pk = plan[plan.index("PrimaryKey") :]
    keys = pk[pk.index("Keys:") : pk.index("Condition:")].split()[1:]
    assert keys == ["org", "namespace", "agent", "user_id", "session_id", "memory_key"], plan


@pytest.mark.asyncio
async def test_the_ontology_read_cuts_a_types_description_on_a_character(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ch = KeptCH(tmp_path, ddl("namespace_ontology"))
    entry = {"org": "o-cut", "namespace": "n", "status": "accepted"}
    await ch.insert(
        "loom.namespace_ontology",
        [
            {**entry, "kind": "relation_verb", "name": "own_by", "description": "who owns it"},
            {**entry, "kind": "entity_type", "name": "team", "description": "é" * 200},
            {**entry, "kind": "entity_type", "name": "person", "description": "a human"},
            {**entry, "kind": "entity_type", "name": "gone", "status": "tombstoned"},
        ],
    )
    monkeypatch.setattr(ontology_store, "_default_client", lambda: ch)
    namespace_ontology._ontology_cache.clear()
    # 160 characters of two bytes each, none split; a verb is offered by name; each kind
    # by name; a tombstoned entry is not read.
    offerable = (await namespace_ontology.load_snapshot("o-cut", "n")).offerable
    assert offerable.types == (
        OfferedType("person", "a human", (), ""),
        OfferedType("team", "é" * 160, (), ""),
    )
    assert offerable.verbs == ("own_by",)


@pytest.mark.asyncio
async def test_a_type_set_holds_the_entities_its_types_type_at_most_most_a_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every entity a row of the namespace gives one of the set's types, once, in one array
    a namespace; none of another namespace, another org or another type. Past `most` a
    namespace's read stops; past its row cap the read fails (code 158), as
    `type_filter.entity_set` reads it."""
    ch = KeptCH(tmp_path, "SET enable_quantized_codec = 1", ddl("entity_type_rows"))
    await ch.insert(
        "loom.entity_type_rows",
        [
            _row("checkout", "service", A),
            _row("checkout", "service", B),
            _row("ledger", "api", C),
            _row("maria", "person", A),
            _row("billing", "service", A, org="other"),
            {**_row("search", "service", A), "namespace": "elsewhere"},
        ],
    )

    async def entities(most: int, **more: set[str]) -> list[tuple[str, str]]:
        sets = {"n": {"service", "api"}, **more}
        sql, params = entity_type_rows.type_set_sql("o", sets, most=most)
        rows = await ch.query_all(sql, params=params)
        assert len(rows) == len({r["namespace"] for r in rows})
        return sorted((r["namespace"], e) for r in rows for e in r["entities"])

    assert await entities(10) == [("n", "checkout"), ("n", "ledger")]
    assert len(await entities(1)) == 1
    both = await entities(10, elsewhere={"service"})
    assert both == [("elsewhere", "search"), ("n", "checkout"), ("n", "ledger")]
    assert sorted(ns for ns, _ in await entities(1, elsewhere={"service"})) == ["elsewhere", "n"]
    monkeypatch.setattr(entity_type_rows, "TYPE_SET_ROWS_MAX", 2)
    with pytest.raises(Exception, match="Code: 158"):
        await entities(10)


@pytest.mark.asyncio
async def test_each_entity_counts_once_under_the_type_most_of_its_rows_give_it(
    tmp_path: Path,
) -> None:
    """`maria` is a person in two rows and a team in one; `atlas` a team and a service in
    one row each, the first by name winning the tie; `ghost` only a type no longer
    accepted, so it counts nowhere."""
    ch = KeptCH(tmp_path, "SET enable_quantized_codec = 1", ddl("entity_type_rows"))
    await ch.insert(
        "loom.entity_type_rows",
        [
            _row("maria", "person", A),
            _row("maria", "person", B),
            _row("maria", "person", B),  # a replay
            _row("maria", "team", C),
            _row("atlas", "team", A),
            _row("atlas", "service", B),
            _row("ghost", "retired", A),
            _row("maria", "team", D, org="other"),
        ],
    )
    sql, params = entity_type_rows.type_counts_sql("o", "n", {"person", "team", "service"})
    rows = await ch.query_all(sql, params=params)
    assert {r["entity_type"]: int(r["n"]) for r in rows} == {"person": 1, "service": 1}


@pytest.mark.asyncio
async def test_each_entity_counts_under_its_rows_latest_typings(tmp_path: Path) -> None:
    """A row counts its latest typing of an entity, as the vote does: `ivy`, typed a team in
    two rows and a person in both since, counts as a person; `zed`'s only typing was
    cleared, so it counts nowhere; of `bob`'s rows, the one that cleared it gives no vote,
    and one whose clear and type share an instant keeps the type, so it counts as a
    service. `kim`'s one row gave it two types before `typed_at`, at one instant: it
    counts once, under either."""
    ch = KeptCH(tmp_path, "SET enable_quantized_codec = 1", ddl("entity_type_rows"))
    await ch.insert(
        "loom.entity_type_rows",
        [
            _row("ivy", "team", A, at=1),
            _row("ivy", "person", A, at=2),
            _row("ivy", "team", B, at=1),
            _row("ivy", "person", B, at=3),
            _row("zed", "team", A, at=1),
            _row("zed", "", A, at=2),
            _row("bob", "team", A, at=1),
            _row("bob", "", A, at=2),
            _row("bob", "service", B, at=1),
            _row("bob", "service", C, at=2),
            _row("bob", "", C, at=2),
            _row("kim", "team", D),
            _row("kim", "person", D, sha="d" * 64),
        ],
    )
    sql, params = entity_type_rows.type_counts_sql("o", "n", {"person", "team", "service"})
    rows = await ch.query_all(sql, params=params)
    counts = {r["entity_type"]: int(r["n"]) for r in rows}
    assert counts in ({"person": 2, "service": 1}, {"person": 1, "service": 1, "team": 1})


def _search_scope(**identity: Any) -> entity_type_rows.Scope:
    """The type-row clauses of a private search by `identity` (agent, user, session)."""
    fields = {"agent": "*", "user_id": None, "session_id": None, "session_ids": None}
    return entity_type_rows.scope_where(SimpleNamespace(**{**fields, **identity}))


@pytest.mark.asyncio
async def test_a_searchs_type_set_and_vote_read_the_type_rows_of_its_writers_alone(
    tmp_path: Path,
) -> None:
    """Fails when a search counts the type rows of a writer it does not read: another
    agent's, user's or session's typing of a name would admit a row of its own."""
    other_agent = (
        "INSERT INTO loom.memory (org, namespace, agent, user_id, session_id, memory_key, "
        f"memory_type, value, version, memory_id, content_sha256) VALUES ('o', 'n', 'b', 'u', "
        f"'-', 'k/{B}', 'semantic', 'v', 1, '{B}', '{SHA[B]}')"
    )
    ch = KeptCH(
        tmp_path,
        "SET enable_quantized_codec = 1",
        ddl("memory"),
        ddl("entity_type_rows"),
        _memory(A, SHA[A]),
        other_agent,
    )
    await ch.insert(
        "loom.entity_type_rows",
        [_row("acme", "customer", A), {**_row("globex", "customer", B), "agent": "b"}],
    )

    async def typed_set(scope: entity_type_rows.Scope) -> list[str]:
        sql, params = entity_type_rows.type_set_sql("o", {"n": {"customer"}}, most=10, scope=scope)
        return sorted(e for r in await ch.query_all(sql, params=params) for e in r["entities"])

    async def voted(scope: entity_type_rows.Scope) -> dict[str, str]:
        return await entity_type_rows.entity_types(
            ch,
            org="o",
            namespace="n",
            entities=["acme", "globex"],
            accepted=("customer",),
            scope=scope,
        )

    assert await typed_set(_search_scope()) == ["acme", "globex"]
    assert await typed_set(_search_scope(agent="a")) == ["acme"]
    assert await typed_set(_search_scope(agent="a", user_id="someone-else")) == []
    assert await voted(_search_scope()) == {"acme": "customer", "globex": "customer"}
    assert await voted(_search_scope(agent="b")) == {"globex": "customer"}
    assert await voted(_search_scope(session_ids=["s1"])) == {}
