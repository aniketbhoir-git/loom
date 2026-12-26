"""loom.namespace_ontology's statements on clickhouse-local against the production table:
a written entry reads back whole, the newest version answers, and the cache's snapshot
keeps every relation verb, with its derived rule, and the accepted and pending entries of
the other kinds."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from server.identity.store import ontology as store
from tests.unit.clickhouse_local import CLICKHOUSE, KeptCH, ddl

pytestmark = pytest.mark.skipif(CLICKHOUSE is None, reason="clickhouse binary not installed")

T0 = datetime(2026, 5, 1, 12, 0, 0)
# A derived rule as a register stores it.
_RULE = '{"path":[{"direction":"out","optional":false,"relation":"fixes"}],"project":""}'


def _row(kind: str, name: str, status: str = "accepted", **fields: Any) -> dict[str, Any]:
    return {
        "org": "acme",
        "namespace": "eng",
        "kind": kind,
        "name": name,
        "status": status,
        "description": "",
        "cardinality": "",
        "created_by": "admin@example.com",
        "created_at": T0,
        "updated_at": T0,
        "inverse": "",
        "direction": "",
        "authority_class": "",
        "from_types": [],
        "to_types": [],
        "attributes": "[]",
        "aliases": [],
        "usage_notes": "",
        "code_refs": [],
        "transitive": 0,
        "ever_accepted": 1,
        "entity_spec": "",
        "derived_json": "",
        "parent_type": "",
        "source": "",
        **fields,
    }


async def test_an_entry_reads_back_every_column(tmp_path: Path) -> None:
    ch = KeptCH(tmp_path, ddl("namespace_ontology"))
    row = _row(
        "relation_verb",
        "fixes",
        description="A change resolves an issue.",
        cardinality="many",
        inverse="fixed_by",
        direction="item:change->item:issue",
        authority_class="strong",
        from_types=["item:change"],
        to_types=["item:issue", "item:incident"],
        attributes='[{"name":"sev","type":"enum","enum":["low"]}]',
        aliases=["closes", "resolves"],
        usage_notes="Closing keywords in a PR body.",
        code_refs=["0123456789:src/links.py#close_issue", "0123456789:src/links.py"],
        transitive=1,
        ever_accepted=0,
        source="file:vocab@0123456789",
    )
    await store.insert_entry(row, ch=ch)  # type: ignore[arg-type]
    read = await store.read_entry("acme", "eng", "relation_verb", "fixes", ch=ch)  # type: ignore[arg-type]
    assert read == {k: v for k, v in row.items() if k not in ("org", "namespace")}
    assert await store.read_entry("acme", "other", "relation_verb", "fixes", ch=ch) is None  # type: ignore[arg-type]


async def test_the_newest_version_answers(tmp_path: Path) -> None:
    ch = KeptCH(tmp_path, ddl("namespace_ontology"))
    await store.insert_entry(_row("relation_verb", "fixes", inverse="fixed_by"), ch=ch)  # type: ignore[arg-type]
    later = T0.replace(second=1)
    await store.insert_entry(_row("relation_verb", "fixes", inverse="", updated_at=later), ch=ch)  # type: ignore[arg-type]
    read = await store.read_entry("acme", "eng", "relation_verb", "fixes", ch=ch)  # type: ignore[arg-type]
    assert read is not None and (read["inverse"], read["updated_at"]) == ("", later)


async def test_the_snapshot_keeps_every_relation_and_accepted_and_pending_types(
    tmp_path: Path,
) -> None:
    ch = KeptCH(tmp_path, ddl("namespace_ontology"))
    for row in (
        _row("entity_type", "service", description="x" * 20),
        _row("entity_type", "draft", status="pending", parent_type="service"),
        _row("relation_verb", "closes", status="pending", description="long text"),
        _row("relation_verb", "backport_of", status="tombstoned", aliases=["backports"]),
        _row("relation_verb", "works_at", cardinality="one", transitive=1, derived_json="{}"),
        _row("attribute", "pet", status="tombstoned"),
    ):
        await store.insert_entry(row, ch=ch)  # type: ignore[arg-type]
    rows = await store.read_snapshot("acme", "eng", chars=5, ch=ch)  # type: ignore[arg-type]
    assert [(r["kind"], r["name"], r["status"], r["description"]) for r in rows] == [
        ("entity_type", "draft", "pending", ""),
        ("entity_type", "service", "accepted", "xxxxx"),
        ("relation_verb", "backport_of", "tombstoned", ""),
        ("relation_verb", "closes", "pending", ""),
        ("relation_verb", "works_at", "accepted", ""),
    ]
    assert rows[2]["aliases"] == ["backports"] and rows[4]["cardinality"] == "one"
    # The cache reads the transitive flag, and no other vocabulary field.
    assert [r["transitive"] for r in rows] == [0, 0, 0, 0, 1]
    # The type tree reads each type's parent type.
    assert [r["parent_type"] for r in rows] == ["service", "", "", "", ""]
    # A link read needs to know a derived rule, which it never reads links under.
    assert [r["derived_json"] for r in rows] == ["", "", "", "", "{}"]
    assert not {"usage_notes", "code_refs", "ever_accepted"} & set(rows[0])
    # The list filters the merged view itself: unfiltered, it reads every row.
    every = await store.read_entries("acme", "eng", kind=None, status=None, ch=ch)  # type: ignore[arg-type]
    assert [(r["kind"], r["name"], r["status"]) for r in every] == [
        ("attribute", "pet", "tombstoned"),
        ("entity_type", "draft", "pending"),
        ("entity_type", "service", "accepted"),
        ("relation_verb", "backport_of", "tombstoned"),
        ("relation_verb", "closes", "pending"),
        ("relation_verb", "works_at", "accepted"),
    ]


@pytest.mark.parametrize(
    ("kind", "status", "names"),
    [
        # Relation verbs at every status (a seed relation's row serves a status it does
        # not store), and the accepted entity types under any filter.
        (None, "accepted", ["service", "backport_of", "closes", "works_at"]),
        (None, "tombstoned", ["pet", "service", "backport_of", "closes", "works_at"]),
        ("relation_verb", "accepted", ["service", "backport_of", "closes", "works_at"]),
        ("entity_type", "pending", ["draft", "service"]),
        ("attribute", None, ["pet", "service"]),
    ],
)
async def test_a_filtered_list_reads_what_its_answer_needs(
    tmp_path: Path, kind: str | None, status: str | None, names: list[str]
) -> None:
    """Fails when a filtered list reads a row no part of its answer needs (an own retired
    term under `accepted`), or leaves out a relation verb of the kind or an accepted
    entity type."""
    ch = KeptCH(tmp_path, ddl("namespace_ontology"))
    for row in (
        _row("entity_type", "service"),
        _row("entity_type", "draft", status="pending"),
        _row("relation_verb", "closes", status="pending"),
        _row("relation_verb", "backport_of", status="tombstoned"),
        _row("relation_verb", "works_at"),
        _row("attribute", "pet", status="tombstoned"),
    ):
        await store.insert_entry(row, ch=ch)  # type: ignore[arg-type]
    rows = await store.read_entries("acme", "eng", kind=kind, status=status, ch=ch)  # type: ignore[arg-type]
    assert [r["name"] for r in rows] == names


async def test_the_relation_verbs_of_many_namespaces_read_in_one_statement(
    tmp_path: Path,
) -> None:
    """Every status of each named namespace's relation verbs, the newest version, by
    namespace and then name; another kind and an unnamed namespace stay out."""
    ch = KeptCH(tmp_path, ddl("namespace_ontology"))
    for row in (
        _row("relation_verb", "fixes", inverse="fixed_by"),
        _row("relation_verb", "fixes", inverse="", updated_at=T0.replace(second=1)),
        _row("relation_verb", "closes", status="tombstoned", aliases=["shuts"]),
        _row("entity_type", "service"),
        _row("relation_verb", "tracks", namespace="ops", derived_json=_RULE),
        _row("relation_verb", "blocks", namespace="other"),
    ):
        await store.insert_entry(row, ch=ch)  # type: ignore[arg-type]
    rows = await store.read_relation_verbs("acme", ["eng", "ops", "none"], ch=ch)  # type: ignore[arg-type]
    assert [(r["namespace"], r["name"], r["status"]) for r in rows] == [
        ("eng", "closes", "tombstoned"),
        ("eng", "fixes", "accepted"),
        ("ops", "tracks", "accepted"),
    ]
    assert rows[0]["aliases"] == ["shuts"] and rows[1]["inverse"] == ""
    assert [r["derived_json"] for r in rows] == ["", "", _RULE]


async def test_the_layers_read_holds_the_snapshots_rows_and_each_key_whole(
    tmp_path: Path,
) -> None:
    # A register reads its term and every row its checks compare in one statement.
    ch = KeptCH(tmp_path, ddl("namespace_ontology"))
    for row in (
        _row("entity_type", "service", description="x" * 20, usage_notes="notes"),
        _row("entity_type", "draft", status="pending", description="y" * 20),
        _row("entity_type", "other", status="pending", parent_type="service"),
        _row("entity_type", "gone", status="tombstoned", parent_type="service"),
        _row("relation_verb", "closes", status="pending", description="long text"),
        _row("relation_verb", "affects", derived_json=_RULE),
        _row("attribute", "pet", status="tombstoned"),
    ):
        await store.insert_entry(row, ch=ch)  # type: ignore[arg-type]
    keys = [("entity_type", "draft"), ("attribute", "pet")]
    rows = await store.read_layers("acme", "eng", keys=keys, chars=5, ch=ch)  # type: ignore[arg-type]
    # A pending entity type is read too: a write walks its parent type.
    assert [(r["kind"], r["name"], r["status"], r["description"]) for r in rows] == [
        ("attribute", "pet", "tombstoned", ""),
        ("entity_type", "draft", "pending", "y" * 20),
        ("entity_type", "other", "pending", ""),
        ("entity_type", "service", "accepted", "xxxxx"),
        ("relation_verb", "affects", "accepted", ""),
        ("relation_verb", "closes", "pending", ""),
    ]
    assert set(store.ROW_COLUMNS) - {"org", "namespace"} <= set(rows[3])
    assert rows[3]["usage_notes"] == "notes" and rows[2]["parent_type"] == "service"
    # A save of a rule compares, keeps and digests its stored path.
    assert [r["derived_json"] for r in rows] == ["", "", "", "", _RULE, ""]
    unkeyed = await store.read_layers("acme", "eng", keys=[], chars=5, ch=ch)  # type: ignore[arg-type]
    assert [r["name"] for r in unkeyed] == ["draft", "other", "service", "affects", "closes"]


async def test_the_live_code_refs_leave_out_retired_entries(tmp_path: Path) -> None:
    ch = KeptCH(tmp_path, ddl("namespace_ontology"))
    for row in (
        _row("relation_verb", "fixes", code_refs=["bbbbbbbbbb:src/links.py"]),
        _row("entity_type", "invoice", status="pending", code_refs=["aaaaaaaaaa:b.py", "x:a.py"]),
        _row("entity_type", "customer", status="tombstoned", code_refs=["cccccccccc:c.py"]),
        _row("entity_type", "account"),
    ):
        await store.insert_entry(row, ch=ch)  # type: ignore[arg-type]
    # The newest version decides: a retired entry restored counts again.
    restored = _row("entity_type", "customer", code_refs=["cccccccccc:c.py"])
    await store.insert_entry(restored | {"updated_at": T0.replace(second=1)}, ch=ch)  # type: ignore[arg-type]
    refs = await store.read_live_code_refs("acme", "eng", ch=ch)  # type: ignore[arg-type]
    assert refs == ["cccccccccc:c.py", "aaaaaaaaaa:b.py", "x:a.py", "bbbbbbbbbb:src/links.py"]
    retired = _row(
        "relation_verb",
        "fixes",
        status="tombstoned",
        code_refs=["bbbbbbbbbb:src/links.py"],
        updated_at=T0.replace(second=1),
    )
    await store.insert_entry(retired, ch=ch)  # type: ignore[arg-type]
    refs = await store.read_live_code_refs("acme", "eng", ch=ch)  # type: ignore[arg-type]
    assert refs == ["cccccccccc:c.py", "aaaaaaaaaa:b.py", "x:a.py"]
    assert await store.read_live_code_refs("acme", "other", ch=ch) == []  # type: ignore[arg-type]


@pytest.mark.parametrize("column", ["direction", "ever_accepted"])
async def test_a_row_without_every_column_is_refused(column: str) -> None:
    with pytest.raises(ValueError, match=column):
        await store.insert_entry(
            {k: v for k, v in _row("relation_verb", "x").items() if k != column}
        )


async def test_the_type_parents_read_takes_every_accepted_entity_type(tmp_path: Path) -> None:
    ch = KeptCH(tmp_path, ddl("namespace_ontology"))
    for row in (
        _row("entity_type", "service"),
        _row("entity_type", "microservice", parent_type="service", usage_notes="x"),
        _row("entity_type", "draft", status="pending", parent_type="service"),
        _row("entity_type", "gone", status="tombstoned"),
        _row("relation_verb", "depends_on"),
        {**_row("entity_type", "other"), "namespace": "ops"},
    ):
        await store.insert_entry(row, ch=ch)  # type: ignore[arg-type]
    # the newest version decides: lambda was moved under microservice
    await store.insert_entry(_row("entity_type", "lambda"), ch=ch)  # type: ignore[arg-type]
    moved = _row(
        "entity_type", "lambda", parent_type="microservice", updated_at=T0.replace(second=1)
    )
    await store.insert_entry(moved, ch=ch)  # type: ignore[arg-type]
    assert await store.read_type_parents("acme", "eng", ch=ch) == [  # type: ignore[arg-type]
        ("lambda", "microservice"),
        ("microservice", "service"),
        ("service", ""),
    ]


async def test_the_presence_read_answers_for_an_accepted_entry_with_notes_or_refs(
    tmp_path: Path,
) -> None:
    ch = KeptCH(tmp_path, ddl("namespace_ontology"))
    assert await store.any_vocabulary("acme", "eng", ch=ch) is False  # type: ignore[arg-type]
    for row in (
        _row("entity_type", "plain"),
        _row("entity_type", "draft", status="pending", usage_notes="not yet"),
        _row("entity_type", "gone", status="tombstoned", code_refs=["aaaaaaaaaa:a.py"]),
    ):
        await store.insert_entry(row, ch=ch)  # type: ignore[arg-type]
    assert await store.any_vocabulary("acme", "eng", ch=ch) is False  # type: ignore[arg-type]
    await store.insert_entry(_row("entity_type", "customer", code_refs=["aaaaaaaaaa:a.py"]), ch=ch)  # type: ignore[arg-type]
    assert await store.any_vocabulary("acme", "eng", ch=ch) is True  # type: ignore[arg-type]
    assert await store.any_vocabulary("acme", "other", ch=ch) is False  # type: ignore[arg-type]


async def test_the_vocabulary_read_keeps_deliverable_entries_in_order_up_to_its_cap(
    tmp_path: Path,
) -> None:
    ch = KeptCH(tmp_path, ddl("namespace_ontology"))
    for row in (
        _row("relation_verb", "depends_on", usage_notes="one way", transitive=1, inverse="needs"),
        _row("entity_type", "invoice", usage_notes="net", description="d" * 50, parent_type="doc"),
        _row("entity_type", "customer", code_refs=["aaaaaaaaaa:a.py"], aliases=["patron"]),
        _row("entity_type", "account", usage_notes="old notes"),
        _row("entity_type", "plain"),
        _row("entity_type", "draft", status="pending", usage_notes="x"),
    ):
        await store.insert_entry(row, ch=ch)  # type: ignore[arg-type]
    # the newest version decides: notes cleared, the entry is no longer delivered
    await store.insert_entry(  # type: ignore[arg-type]
        _row("entity_type", "account", updated_at=T0.replace(second=1)), ch=ch
    )
    rows = await store.read_vocabulary("acme", "eng", chars=10, cap=10, ch=ch)  # type: ignore[arg-type]
    assert [(r["kind"], r["name"]) for r in rows] == [
        ("entity_type", "customer"),
        ("entity_type", "invoice"),
        ("relation_verb", "depends_on"),
    ]
    assert rows[0]["aliases"] == ["patron"] and rows[0]["code_refs"] == ["aaaaaaaaaa:a.py"]
    assert rows[1]["description"] == "d" * 10 and rows[2]["transitive"] == 1
    # what a line names: a type's parent type, a verb's inverse
    assert (rows[1]["parent_type"], rows[2]["inverse"]) == ("doc", "needs")
    assert {r["total"] for r in rows} == {3}
    capped = await store.read_vocabulary("acme", "eng", chars=10, cap=2, ch=ch)  # type: ignore[arg-type]
    # the cap cuts the page; `total` still counts every deliverable entry
    assert [r["name"] for r in capped] == ["customer", "invoice"]
    assert {r["total"] for r in capped} == {3}
