"""`knowledge.get` with `links`: the item's own readable links, each once, under one
authority rule, with per-node cuts and cursors that serve every link once."""

from __future__ import annotations

import json
from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import pydantic
import pytest

from server.code.domain import units
from server.core import ch_params, cursor_envelope, cursors, request_tail
from server.core.ch import current_query_tag, query_tag
from server.core.errors import CursorFiltersChangedError, CursorInvalidError, ValidationError
from server.core.label_scope import LabelScope
from server.core.read_envelope import ReplyBudget, bind_budget
from server.identity.domain import relations
from server.identity.domain.relations import RelationDef
from server.knowledge.api.models_knowledge import KnowledgeGetInput, KnowledgeGetOutput
from server.knowledge.app import document_reads, item_links_read, source_access
from server.knowledge.app.item_links_read import (
    EVERY_EXTRACTOR,
    EndRef,
    LinkScope,
    Room,
    StrongOnly,
    authority_terms,
    node_links,
)
from server.knowledge.domain.addresses import canonical, decision_address, key
from server.knowledge.domain.item_links import (
    LINEAGE_ASSERTER,
    LinkPosition,
    RowPosition,
    WalkCursor,
    node_name,
    walk_digest,
)
from server.knowledge.domain.sources import SYNC_WORKER_ACTOR
from server.knowledge.store import documents
from server.knowledge.store import item_links as store
from server.observability.budget_shape import current_budget_shape, note_budget_shape
from server.settings import settings
from server.settings.catalog import OP_SHAPE_BUDGETS_P99_MS
from tests.fixtures.links.link_world import AT, ORG, LinkWorld, next_call
from tests.unit.ch_fake import RecordingCH

SEED = "docs/seed.md"


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> LinkWorld:
    w = LinkWorld()
    w.doc(SEED, title="Seed")
    w.install(monkeypatch)
    return w


@pytest.fixture
def fetched(world: LinkWorld, monkeypatch: pytest.MonkeyPatch) -> LinkWorld:
    """The world, with `knowledge.get` reading its documents."""
    from server.knowledge.store import documents

    async def get_one(org: str, namespace: str, uri: str, **_: Any) -> Any:
        return world.seed_row(uri, ns=namespace) if (namespace, uri) in world.heads else None

    monkeypatch.setattr(documents, "get_one", get_one)
    return world


async def handled(budget: int | None = None, **fields: Any) -> KnowledgeGetOutput:
    """`knowledge.get` of the seed with `fields`, under an MCP connection's `budget`."""
    asked = KnowledgeGetInput.model_validate(
        {"org": ORG, "namespace": "pub", "source_uri": SEED, **fields}
    )
    with bind_budget(ReplyBudget(budget, "transport_ceiling" if budget else None)):
        return await document_reads.handle_knowledge_get(asked)


def targets(graph: dict[str, Any]) -> list[str]:
    return [e["to"] if e["direction"] == "out" else e["from"] for e in graph["edges"]]


def served(pages: list[dict[str, Any]]) -> list[str]:
    return [t for page in pages for t in targets(page)]


# --- what one link reads as -----------------------------------------------------------


async def test_strong_both_directions_each_once_with_fields(world: LinkWorld) -> None:
    world.doc("docs/issue.md", title="Issue")
    world.doc("docs/change.md", title="Change")
    world.link(
        SEED, SEED, "docs/issue.md", relation="fixes", asserter="field:fixes", basis="declared"
    )
    world.link(SEED, SEED, "docs/issue.md", relation="fixes")  # a second asserter of one link
    world.link("docs/change.md", "docs/change.md", SEED, relation="fixes")

    graph = await world.get(SEED)

    seed, *others = graph["nodes"]
    assert seed == {
        "address": SEED, "title": "Seed", "kind": "document", "namespace": "pub",
        "source_class": "asserted", "state": "live", "hop": 0, "degree": 2,
    }  # fmt: skip
    assert {n["address"]: (n["title"], n["state"], n["hop"]) for n in others} == {
        "docs/issue.md": ("Issue", "live", 1),
        "docs/change.md": ("Change", "live", 1),
    }
    edges = {(e["from"], e["to"]): e for e in graph["edges"]}
    assert len(graph["edges"]) == 2
    out = edges[(SEED, "docs/issue.md")]
    assert (out["relation"], out["direction"], out["authority"], out["basis"]) == (
        "fixes", "out", "strong", "declared",
    )  # fmt: skip
    assert out["asserters"] == ["field:fixes", "stated:text"]
    assert out["hop"] == 1 and out["validity"] == {}
    inbound = edges[("docs/change.md", SEED)]
    assert (inbound["relation"], inbound["direction"]) == ("fixed_by", "in")
    assert graph["truncated"] is False and "cut" not in graph


async def test_each_node_names_its_kind_read_once_for_the_answer(world: LinkWorld) -> None:
    """Fails when the kinds are read apart: the seed's and each page's own, a read for
    each, the seed's before the read knows its address can be linked at all; or when a
    `source:` tag a caller set on its own document names a source: only the sync worker's
    rows are a source's."""
    world.heads[("pub", SEED)].tags = ("source:notes",)
    world.heads[("pub", SEED)].actor = SYNC_WORKER_ACTOR
    world.doc("docs/call.md", tags=("source:calls",), actor=SYNC_WORKER_ACTOR)
    world.doc("docs/pushed.md", tags=("source:calls", "source:drive"), actor="human:ana")
    world.doc("docs/plain.md")
    world.kinds += [
        ("pub", "notes", "", "web"),
        ("pub", "calls", "", "recording"),
        ("pub", "drive", "", "gdrive"),
    ]
    for target in ("docs/call.md", "docs/pushed.md", "docs/plain.md", "entity:error_code/62"):
        world.link(SEED, SEED, target)

    graph = await world.get(SEED)

    assert {n["address"]: n["kind"] for n in graph["nodes"]} == {
        SEED: "web",
        "docs/call.md": "recording",
        "docs/pushed.md": "document",
        "docs/plain.md": "document",
        "entity:error_code/62": "error_code",
    }
    assert world.kind_reads == [([("pub", "calls"), ("pub", "notes")], [])]


async def test_each_node_names_its_items_source_class(world: LinkWorld) -> None:
    """Fails when the node of an item copied from outside Loom names no class: over MCP
    its title would take a trusted seed's class and reach the model unfenced. An entity
    names none, and takes the answer's."""
    world.heads[("pub", SEED)].source_class = "asserted"
    world.doc("docs/copied.md", source_class="external")
    world.link(SEED, SEED, "docs/copied.md")
    world.link(SEED, SEED, "entity:error_code/62")

    graph = await world.get(SEED)

    assert {n["address"]: n.get("source_class") for n in graph["nodes"]} == {
        SEED: "asserted",
        "docs/copied.md": "external",
        "entity:error_code/62": None,
    }


@pytest.mark.parametrize("stored", ["", "mirrored"])
async def test_a_node_of_an_item_that_names_no_class_is_read_as_copied(
    world: LinkWorld, stored: str
) -> None:
    """Fails when the node of an item that stores no class, or one Loom does not know, names
    the stored class as it is: the seed of one item's read, a linked item's node, and each
    seed of a read of several items. Over MCP its title would then reach the model
    unfenced."""
    world.heads[("pub", SEED)].source_class = stored
    world.doc("docs/old.md", source_class=stored)
    world.link(SEED, SEED, "docs/old.md")
    read_as = {SEED: "imported", "docs/old.md": "imported"}

    graph = await world.get(SEED)
    assert {n["address"]: n.get("source_class") for n in graph["nodes"]} == read_as

    several = await world.get_many([SEED, "docs/old.md"])
    assert {n["address"]: n.get("source_class") for n in several["nodes"]} == read_as


async def test_direction_and_relations_select_the_stored_pairs(world: LinkWorld) -> None:
    for t in ("docs/a.md", "docs/b.md", "docs/c.md"):
        world.doc(t)
    world.link(SEED, SEED, "docs/a.md", relation="fixes")
    world.link(SEED, SEED, "docs/b.md", relation="mentions")
    world.link("docs/c.md", "docs/c.md", SEED, relation="fixes")

    assert targets(await world.get(SEED, direction="out")) == ["docs/a.md", "docs/b.md"]
    assert targets(await world.get(SEED, direction="in")) == ["docs/c.md"]
    assert sorted(targets(await world.get(SEED, relations=["fixes"]))) == ["docs/a.md", "docs/c.md"]
    # An inverse spelling reads its relation the other way.
    assert targets(await world.get(SEED, relations=["fixed_by"], direction="out")) == ["docs/c.md"]


async def test_unknown_relation_is_refused_before_any_read(world: LinkWorld) -> None:
    with pytest.raises(ValidationError) as refused:
        await world.get(SEED, relations=["shuts"])
    assert refused.value.extra == {"reason": "relation_unknown", "field": "links.relations"}
    assert "relation shuts is not registered here. Registered: " in str(refused.value)
    # A read lists the decision relations, which it may name.
    assert "decided_in" in str(refused.value)
    assert world.pages == []


async def test_an_empty_relations_list_is_refused_and_unset_follows_every_relation(
    world: LinkWorld,
) -> None:
    with pytest.raises(pydantic.ValidationError, match="links.relations"):
        KnowledgeGetInput.model_validate(
            {"org": ORG, "namespace": "pub", "source_uri": SEED, "links": {"relations": []}}
        )
    for target, relation in (("docs/a.md", "fixes"), ("docs/b.md", "mentions")):
        world.doc(target)
        world.link(SEED, SEED, target, relation=relation)

    assert sorted(targets(await world.get(SEED))) == ["docs/a.md", "docs/b.md"]


async def test_all_adds_marked_leads_and_strong_lists_strong_asserters(world: LinkWorld) -> None:
    world.doc("docs/a.md")
    world.doc("docs/b.md")
    world.link(SEED, SEED, "docs/a.md", asserter="field:x", basis="declared")
    world.link(SEED, SEED, "docs/a.md", asserter="stated:text", authority="lead")
    world.link(SEED, SEED, "docs/b.md", authority="lead")

    strong = await world.get(SEED)
    assert [(e["to"], e["asserters"], e["authority"]) for e in strong["edges"]] == [
        ("docs/a.md", ["field:x"], "strong"),
    ]
    every = await world.get(SEED, authority="all")
    assert [(e["to"], e["asserters"], e["authority"]) for e in every["edges"]] == [
        ("docs/a.md", ["field:x", "stated:text"], "strong"),
        ("docs/b.md", ["stated:text"], "lead"),
    ]


def test_authority_terms_one_rule() -> None:
    def terms(downgraded: Any, authority: str) -> tuple[str, str, dict[str, Any]]:
        scope = LinkScope(ORG, ("pub",), 0, None, (), None, downgraded)  # type: ignore[arg-type]
        t = authority_terms(scope, authority)  # type: ignore[arg-type]
        return t.where, t.served, dict(t.params)

    # Under both rules a row under a decision relation's name or inverse is kept only as
    # lineage asserted it.
    reserved = (
        "(relation NOT IN {reserved_relations:Array(String)} "
        "OR asserter = {lineage_asserter:String})"
    )
    bound = {
        "reserved_relations": [
            "decided_from",
            "decided_in",
            "restated_by",
            "restates",
            "revised_by",
            "revises",
            "superseded_by",
            "supersedes",
        ],
        "lineage_asserter": "lineage:decision",
    }
    every = terms(EVERY_EXTRACTOR, "strong")
    assert every[0] == (
        f"{reserved} AND authority = 'strong' AND NOT (startsWith(asserter, 'extractor:'))"
    )
    assert terms(EVERY_EXTRACTOR, "all") == (
        reserved,
        "if(startsWith(asserter, 'extractor:'), 'lead', toString(authority))",
        bound,
    )
    only = terms(StrongOnly(frozenset({("pub", "extractor:s/r@2")})), "all")
    assert only[0] == reserved
    assert "{strong:Array(Tuple(String, String))}" in only[1]
    assert only[2] == {**bound, "strong": [("pub", "extractor:s/r@2")]}


async def test_a_link_to_a_relation_listing_a_decision_inverse_reads_under_its_own_name(
    world: LinkWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a namespace relation stored with a decision relation's inverse as its own
    serves a link to the item under that inverse, as if decision lineage had stated it."""

    async def registry(org: str, namespace: str) -> relations.RelationIndex:
        return relations.index([RelationDef("amends", inverse="revised_by")])

    monkeypatch.setattr(item_links_read, "load_relations", registry)
    world.doc("docs/change.md")
    world.link("docs/change.md", "docs/change.md", SEED, relation="amends")

    [edge] = (await world.get(SEED))["edges"]
    assert (edge["from"], edge["relation"], edge["direction"]) == ("docs/change.md", "amends", "in")
    assert targets(await world.get(SEED, relations=["amends"])) == ["docs/change.md"]


# --- what the reader may read -----------------------------------------------------------


async def test_a_decisions_lineage_link_is_not_served_and_counts_nowhere(
    world: LinkWorld,
) -> None:
    world.doc("docs/a.md")
    world.link(SEED, SEED, "docs/a.md", relation="fixes")
    before = await world.get(SEED, authority="all")
    decision = decision_address("pub", "db-choice")
    world.link(decision, SEED, decision, relation="decided_in", asserter=LINEAGE_ASSERTER)
    world.link(decision, decision_address("pub", "db-choice", "v2"), decision_address(
        "pub", "db-choice", "v1"), relation="supersedes", asserter=LINEAGE_ASSERTER)  # fmt: skip

    for authority in ("all", "strong"):
        graph = await world.get(SEED, authority=authority)
        assert targets(graph) == ["docs/a.md"]
        assert graph["nodes"][0]["degree"] == 1
    assert await world.get(SEED, authority="all") == before
    assert targets(await world.get(SEED, relations=["decided_in"])) == []


async def test_a_link_is_served_only_to_a_reader_of_its_owner_and_both_ends(
    world: LinkWorld,
) -> None:
    world.doc("docs/open.md")
    world.doc("docs/secret.md")
    world.withheld.add(("pub", "docs/secret.md"))  # an end the reader may not read
    world.doc("docs/owner.md", ns="restricted")
    world.link(SEED, SEED, "docs/open.md")
    world.link(SEED, SEED, "docs/secret.md")
    world.link("docs/owner.md", SEED, "docs/open.md", ns="restricted", relation="mentions")

    graph = await world.get(SEED, limit=1)
    assert targets(graph) == ["docs/open.md"]
    assert graph["nodes"][0]["degree"] == 1 and "cut" not in graph["nodes"][0]

    world.reach.add("restricted")
    graph = await world.get(SEED)
    assert sorted((e["relation"], e["to"]) for e in graph["edges"]) == [
        ("mentions", "docs/open.md"),
        ("references", "docs/open.md"),
    ]
    assert graph["nodes"][0]["degree"] == 2 and len(graph["nodes"]) == 2


def seed_ref() -> item_links_read.SeedRef:
    """The seed as a links read of it starts: stored in `pub`, linked by its own key."""
    return item_links_read.SeedRef("pub", SEED, SEED, "pub", (key(ORG, SEED),))


async def links_of(
    scope: LinkScope, seed: item_links_read.SeedRef, want: int
) -> item_links_read.NodeLinks:
    """`seed`'s strong links as `node_links` reads them, under the hub degree set now."""
    terms, hub = authority_terms(scope, "strong"), settings.knowledge_links_hub_degree
    return (await node_links(scope, [seed], [], terms, want, hub_degree=hub, skip=()))[seed]


async def test_stored_ends_are_kept_as_stored_and_every_owner_is_checked(
    world: LinkWorld,
) -> None:
    """Fails when a read of stored ends drops a link whose other end no stored item holds,
    or keeps one whose owner the reader cannot read: it checks the owners alone and
    leaves each other end for its caller to check."""
    pr = "https://code.example.com/acme/app/pull/7"  # no stored item holds it
    world.doc("docs/owner.md", ns="restricted")
    world.link(SEED, SEED, pr)
    world.link("docs/owner.md", SEED, "docs/open.md", ns="restricted")
    scope = await item_links_read.scope_for(ORG, "pub")
    terms, hub = authority_terms(scope, "strong"), settings.knowledge_links_hub_degree
    seed = item_links_read.SeedRef("", "", SEED, "pub", (key(ORG, SEED),))

    resolved = (await node_links(scope, [seed], [], terms, 10, hub_degree=hub, skip=()))[seed]
    stored = (
        await node_links(scope, [seed], [], terms, 10, hub_degree=hub, skip=(), ends="stored")
    )[seed]

    assert resolved.links == []
    assert [link.other_address for link in stored.links] == [canonical(pr)]
    assert stored.resolved == {}


@pytest.mark.parametrize("last_first", [False, True])
async def test_invisible_rows_never_fill_a_page(
    world: LinkWorld, monkeypatch: pytest.MonkeyPatch, last_first: bool
) -> None:
    """Fails when a page counts its rows before they are checked: 30 rows toward items
    the reader cannot read, ahead of 3 readable links in key order, would end a read that
    wants 2 links at its first page of 11 rows. Fails too when a key's next page starts
    past the row that arrived last rather than the furthest: a page sent last first
    would be read again from its second row."""
    monkeypatch.setattr(settings, "knowledge_links_hub_degree", 10)
    world.last_first = last_first
    names = sorted((f"t/{i:02d}.md" for i in range(33)), key=lambda t: key(ORG, t))
    for i, t in enumerate(names):
        world.doc(t, ns="restricted" if i < 30 else "pub")
        world.link(SEED, SEED, t)
    scope, seed = await item_links_read.scope_for(ORG, "pub"), seed_ref()

    got = await links_of(scope, seed, 2)

    assert sorted(link.other_address for link in got.links) == sorted(names[30:])
    assert got.degree == 3 and not got.degree_bounded
    assert [p.rows for p in world.pages] == [11, 11, 11, 0]
    # Each page starts past the last row of the page before.
    positions = [p.after[seed.node_key] for p in world.pages[1:]]
    assert all(isinstance(a, RowPosition) for a in positions)
    assert positions == sorted(set(positions))


async def test_an_entity_end_is_unresolved_and_a_deleted_one_gone(world: LinkWorld) -> None:
    world.doc("docs/old.md", deleted=True)
    world.doc("docs/new.md", revision=3)
    world.link(SEED, SEED, "entity:error_code/62")
    world.link(SEED, SEED, "docs/old.md", at=AT - timedelta(minutes=1))
    world.link(
        SEED, SEED, "docs/new.md", attributes={"revision": "2"}, at=AT - timedelta(minutes=2)
    )

    nodes = {n["address"]: n for n in (await world.get(SEED))["nodes"][1:]}

    assert nodes["entity:error_code/62"]["state"] == "unresolved"
    assert nodes["entity:error_code/62"]["kind"] == "error_code"
    assert (
        nodes["entity:error_code/62"]["title"] == ""
        and nodes["entity:error_code/62"]["namespace"] == ""
    )
    assert nodes["docs/old.md"]["state"] == "gone"
    assert nodes["docs/new.md"]["state"] == "revised"


async def test_a_board_end_is_an_unresolved_board_and_another_unstored_end_dropped(
    world: LinkWorld,
) -> None:
    """Fails when a board listing's member link is dropped for want of an item at the
    board's address, or when any other address no item holds is served."""
    board = "github://acme/projects/7"
    world.link(SEED, SEED, board, relation="member_of")
    world.link(SEED, SEED, "github://acme/projects/7/views/1", relation="member_of")
    world.link(SEED, SEED, "docs/never.md")

    nodes = {n["address"]: n for n in (await world.get(SEED))["nodes"][1:]}

    assert list(nodes) == [board]
    assert (nodes[board]["state"], nodes[board]["kind"]) == ("unresolved", "board")
    assert (nodes[board]["title"], nodes[board]["namespace"]) == ("", "")


async def test_a_revision_attribute_that_is_not_ascii_digits_names_no_revision(
    world: LinkWorld,
) -> None:
    """Fails when a link's `revision` attribute is read with `str.isdigit` alone, which
    passes digits `int` refuses: the read would raise, where a link whose attribute is no
    number names no revision and its item reads live."""
    world.doc("docs/new.md", revision=3)
    world.link(SEED, SEED, "docs/new.md", attributes={"revision": "\u00b2"})

    nodes = {n["address"]: n for n in (await world.get(SEED))["nodes"][1:]}

    assert nodes["docs/new.md"]["state"] == "live"


async def test_a_retired_owners_links_vanish_and_a_link_toward_it_reads_gone(
    world: LinkWorld,
) -> None:
    """Fails when an owner is read by its deleted head: the rows of an item retired before
    its links are retracted would still be served and counted."""
    world.doc("docs/o.md", deleted=True)  # retired, its link rows not yet retracted
    world.doc("docs/l.md")
    for t in ("docs/t.md", "docs/u.md"):
        world.doc(t)
    world.link("docs/o.md", SEED, "docs/t.md", relation="mentions")
    world.link("docs/l.md", SEED, "docs/u.md", relation="mentions")
    world.link(SEED, SEED, "docs/o.md", at=AT - timedelta(minutes=1))

    graph = await world.get(SEED)

    assert [(e["relation"], e["to"]) for e in graph["edges"]] == [
        ("mentions", "docs/u.md"),
        ("references", "docs/o.md"),
    ]
    assert graph["nodes"][0]["degree"] == 2
    assert {n["address"]: n["state"] for n in graph["nodes"][1:]}["docs/o.md"] == "gone"


async def test_an_end_is_found_in_the_namespace_of_any_item_asserting_it(
    world: LinkWorld,
) -> None:
    """Fails when an end is looked for in one asserting row's namespace alone: the row of
    `zeta`, last in key order, would decide, and the link toward T, stored in `team`,
    would be dropped for both its asserters."""
    world.reach |= {"team", "zeta"}
    world.doc("docs/t.md", ns="team")
    world.doc("docs/a.md", ns="team")
    world.doc("docs/z.md", ns="zeta")
    world.link("docs/a.md", SEED, "docs/t.md", ns="team", asserter="person:a")
    world.link("docs/z.md", SEED, "docs/t.md", ns="zeta", asserter="person:z")

    graph = await world.get(SEED)

    assert [(e["to"], e["asserters"]) for e in graph["edges"]] == [
        ("docs/t.md", ["person:a", "person:z"]),
    ]
    assert graph["nodes"][1]["namespace"] == "team"


async def test_an_unreadable_asserter_never_decides_where_an_end_is_found(
    world: LinkWorld,
) -> None:
    """Fails when an end is looked for in the namespace of an item the reader cannot
    read: that item's row would find T in `team` for a readable link of `pub`, and the
    answer would tell the reader that the item exists."""
    world.reach.add("team")
    world.doc("docs/t.md", ns="team")
    world.doc("docs/r.md")
    world.doc("docs/hidden.md", ns="team")
    world.withheld.add(("team", "docs/hidden.md"))
    world.link("docs/r.md", SEED, "docs/t.md", asserter="person:r")
    without = await world.get(SEED)

    world.link("docs/hidden.md", SEED, "docs/t.md", ns="team", asserter="person:h")

    assert without["edges"] == [] and await world.get(SEED) == without


async def test_an_end_is_looked_for_by_the_asserters_of_its_own_link(
    world: LinkWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when an end is looked for by every row naming it on the page: T, stored in
    `team` alone, would be found for the link `zeta` asserts when the link `team`
    asserts shares its page and dropped when it does not, so the page size would decide
    which links a read serves."""
    world.reach |= {"team", "zeta"}
    world.doc("docs/t.md", ns="team")
    world.doc("docs/a.md", ns="team")
    world.doc("docs/z.md", ns="zeta")
    world.link("docs/z.md", SEED, "docs/t.md", ns="zeta", relation="mentions")
    world.link("docs/a.md", SEED, "docs/t.md", ns="team")
    for i in range(11):  # between the two in key order, toward items the reader cannot read
        world.doc(f"docs/n{i:02d}.md", ns="restricted")
        world.link(SEED, SEED, f"docs/n{i:02d}.md", relation="notes")
    scope = await item_links_read.scope_for(ORG, "pub")

    async def read() -> list[tuple[str, str]]:
        seed = seed_ref()
        got = await links_of(scope, seed, 5)
        return [(link.relation, link.other_address) for link in got.links]

    wide = await read()
    monkeypatch.setattr(settings, "knowledge_links_hub_degree", 10)
    world.pages.clear()

    assert await read() == wide == [("references", "docs/t.md")]
    assert len(world.pages) == 2  # the narrow read holds the two links on two pages


@pytest.mark.parametrize("last_first", [False, True])
async def test_an_end_is_looked_for_in_its_asserters_namespaces_in_one_order(
    world: LinkWorld, last_first: bool
) -> None:
    """Fails when an end is looked for in its asserters' namespaces in the order their
    rows arrived: X, stored in `alpha` and in `zeta`, would be found in `zeta` when the
    row at the seed's own key comes before the one at its alias's key, and in `alpha`
    when the rows come the other way, so the order of a statement's rows would decide
    which item a link names."""
    world.last_first = last_first
    world.reach |= {"alpha", "zeta"}
    world.alias("kb/seed", SEED, reason="lookup_form")
    for ns in ("alpha", "zeta"):
        world.doc("docs/x.md", ns=ns, title=f"X of {ns}")
        world.doc(f"docs/{ns}.md", ns=ns)
    world.link("docs/zeta.md", SEED, "docs/x.md", ns="zeta", asserter="person:z")
    world.link("docs/alpha.md", "kb/seed", "docs/x.md", ns="alpha", asserter="person:a")

    graph = await world.get(SEED)

    assert [(e["to"], e["asserters"]) for e in graph["edges"]] == [
        ("docs/x.md", ["person:a", "person:z"]),
    ]
    assert (graph["nodes"][1]["namespace"], graph["nodes"][1]["title"]) == ("alpha", "X of alpha")


async def test_a_document_pushed_into_a_third_namespace_resolves_on_the_next_read(
    world: LinkWorld,
) -> None:
    """T is pushed into `team` after the link `pub` asserts toward its address: `team` is
    neither the asserter's namespace nor the seed's, so T is found there only through
    the lookup alias of its own address that it owns. A reader of `pub` alone gets the
    graph of a world without T."""
    world.link(SEED, SEED, "docs/t.md")
    alone = await world.get(SEED)
    world.reach.add("team")
    assert (await world.get(SEED))["edges"] == []

    world.doc("docs/t.md", ns="team", title="T")
    world.alias("docs/t.md", "docs/t.md", ns="team", reason="lookup_form")

    graph = await world.get(SEED)
    assert targets(graph) == ["docs/t.md"]
    node = graph["nodes"][1]
    assert (node["namespace"], node["title"], node["state"]) == ("team", "T", "live")
    world.reach.discard("team")
    assert await world.get(SEED) == alone


async def test_a_link_across_pages_is_checked_with_every_row(
    world: LinkWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a page decides the rows it read alone: the first page holds the link's
    rows of `alpha`, where T is not stored, and would drop them before the page whose row
    of `team` finds T, leaving the link 2 of its 13 asserters."""
    monkeypatch.setattr(settings, "knowledge_links_hub_degree", 10)
    world.reach |= {"alpha", "team"}
    world.doc("docs/t.md", ns="team")
    for i in range(12):
        world.doc(f"o/{i:02d}.md", ns="alpha")
        world.link(f"o/{i:02d}.md", SEED, "docs/t.md", ns="alpha", asserter=f"person:p{i:02d}")
    world.doc("docs/b.md", ns="team")
    world.link("docs/b.md", SEED, "docs/t.md", ns="team", asserter="person:b")
    scope = await item_links_read.scope_for(ORG, "pub")

    seed = seed_ref()
    got = await links_of(scope, seed, 5)

    (link,) = got.links
    assert len(link.asserters) == 13 and len(world.pages) == 2


async def test_a_target_stored_after_its_link_resolves_on_the_next_read(world: LinkWorld) -> None:
    world.link(SEED, SEED, "docs/later.md")
    assert (await world.get(SEED))["edges"] == []

    world.doc("docs/later.md")
    assert targets(await world.get(SEED)) == ["docs/later.md"]


async def test_a_moved_item_resolves_through_its_alias(world: LinkWorld) -> None:
    world.doc("docs/now.md")
    world.alias("docs/then.md", "docs/now.md", reason="moved")
    world.link(SEED, SEED, "docs/then.md")

    node = (await world.get(SEED))["nodes"][1]

    assert (node["address"], node["moved_from"]) == ("docs/now.md", "docs/then.md")


async def test_moved_from_names_only_a_move_whose_item_was_found(world: LinkWorld) -> None:
    """Fails when `moved_from` follows the alias alone: the item a move named is deleted,
    a new one lives at the old address, and its node would name its own address."""
    world.doc("docs/o.md")
    world.doc("docs/y.md", deleted=True)
    world.doc("docs/x.md")
    world.alias("docs/x.md", "docs/y.md", reason="moved", owner="docs/o.md")
    world.link(SEED, SEED, "docs/x.md")

    node = (await world.get(SEED))["nodes"][1]

    assert (node["address"], node["state"]) == ("docs/x.md", "live")
    assert "moved_from" not in node


async def test_an_alias_counts_only_when_its_asserter_is_readable(world: LinkWorld) -> None:
    world.doc("docs/now.md")
    world.doc("docs/secret.md")
    world.withheld.add(("pub", "docs/secret.md"))
    world.alias("docs/then.md", "docs/now.md", reason="moved", owner="docs/secret.md")
    world.link(SEED, SEED, "docs/then.md")

    assert (await world.get(SEED))["edges"] == []
    world.withheld.clear()
    node = (await world.get(SEED))["nodes"][1]
    assert (node["address"], node["moved_from"]) == ("docs/now.md", "docs/then.md")


async def test_a_mirrors_mapping_of_no_item_is_not_followed(world: LinkWorld) -> None:
    """A mirror holds no source mapping whose access list could be checked: an alias
    there counts only as a copy's own."""
    sid = "5f0c1d2e-3a4b-4c5d-8e9f-0a1b2c3d4e5f"
    copy = f"drive/notes#{sid}"
    world.mirror_sources[("acl-1", sid)] = "team"
    world.doc(copy, ns="acl-1", tags=(f"source-id:{sid}",))
    world.admitted.add(("acl-1", copy))
    world.alias("drive/old-notes", copy, ns="acl-1", reason="lookup_form", owner="")
    world.link(SEED, SEED, "drive/old-notes")

    assert (await world.get(SEED))["edges"] == []
    world.alias("drive/old-notes", copy, ns="acl-1", reason="lookup_form")
    assert targets(await world.get(SEED)) == ["drive/notes"]


async def test_two_forms_of_one_item_are_one_node(
    world: LinkWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a node is an address key: an item named by its address under one
    relation and by an alias under another is listed twice and counted twice against the
    node cap, which would cut this graph of 61 items at 99 links."""
    monkeypatch.setattr(settings, "knowledge_links_traverse_max_nodes", 100)
    for i in range(60):
        target = f"docs/d{i:02d}.md"
        world.doc(target)
        world.alias(f"kb/d{i:02d}", target, reason="lookup_form")
        world.link(SEED, SEED, target, relation="fixes")
        world.link(SEED, SEED, f"kb/d{i:02d}")

    graph = await world.get(SEED)

    assert len(graph["edges"]) == 120 and "cut" not in graph
    assert sorted(n["address"] for n in graph["nodes"][1:]) == [
        f"docs/d{i:02d}.md" for i in range(60)
    ]
    assert sorted(e["relation"] for e in graph["edges"] if e["to"] == "docs/d00.md") == [
        "fixes",
        "references",
    ]


async def test_an_address_names_one_item_in_a_read(world: LinkWorld) -> None:
    """Fails when each link names the item its own end found: X, stored in `alpha` and in
    `beta`, is found in `beta` for the link `beta` asserts and in `alpha` for the newer
    one `alpha` asserts, so the one node X would show `alpha`'s item beside an edge that
    found `beta`'s, and each page of a cursor walk a different item."""
    world.reach |= {"alpha", "beta"}
    for ns in ("alpha", "beta"):
        world.doc("docs/x.md", ns=ns, title=f"X of {ns}")
        world.doc(f"docs/{ns}.md", ns=ns)
    world.link("docs/beta.md", SEED, "docs/x.md", ns="beta", relation="fixes")
    # newer, so served first, but after `fixes` in key order
    world.link("docs/alpha.md", SEED, "docs/x.md", ns="alpha", at=AT + timedelta(minutes=1))

    whole = await world.get(SEED)
    pages = await world.follow(SEED, limit=1)

    assert [(e["relation"], e["to"]) for e in whole["edges"]] == [
        ("references", "docs/x.md"),
        ("fixes", "docs/x.md"),
    ]
    assert [len(p["edges"]) for p in pages] == [1, 1]
    shown = [(n["namespace"], n["title"]) for g in (whole, *pages) for n in g["nodes"][1:]]
    assert shown == [("beta", "X of beta")] * 3


async def test_an_address_names_its_live_item_before_a_deleted_one(world: LinkWorld) -> None:
    """Fails when the first link toward an address in key order decides what it names:
    `fixes`, asserted in `alpha`, finds X deleted there, so X would read `gone` beside the
    `references` link `beta` asserts, which finds X live in `beta`. Fails too when the
    revision `fixes` names, that of `alpha`'s X, marks `beta`'s X revised."""
    world.reach |= {"alpha", "beta"}
    world.doc("docs/x.md", ns="alpha", title="X of alpha", deleted=True)
    world.doc("docs/x.md", ns="beta", title="X of beta", revision=3)
    for ns in ("alpha", "beta"):
        world.doc(f"docs/{ns}.md", ns=ns)
    world.link(
        "docs/alpha.md", SEED, "docs/x.md", ns="alpha", relation="fixes",
        attributes={"revision": "2"},
    )  # fmt: skip
    world.link("docs/beta.md", SEED, "docs/x.md", ns="beta", attributes={"revision": "3"})

    whole = await world.get(SEED)
    pages = await world.follow(SEED, limit=1)

    assert [e["relation"] for e in whole["edges"]] == ["fixes", "references"]
    assert [[e["relation"] for e in p["edges"]] for p in pages] == [["fixes"], ["references"]]
    shown = [
        (n["namespace"], n["title"], n["state"]) for g in (whole, *pages) for n in g["nodes"][1:]
    ]
    assert shown == [("beta", "X of beta", "live")] * 3


@pytest.mark.parametrize("first", ["a", "b"])
async def test_tied_aliases_keep_one_asserters_proof_whatever_their_order(
    world: LinkWorld, monkeypatch: pytest.MonkeyPatch, first: str
) -> None:
    """Fails when two items asserting one alias at the same time tie: the answer would
    keep the proof of whichever the alias read sent first."""
    sid = "5f0c1d2e-3a4b-4c5d-8e9f-0a1b2c3d4e5f"
    world.mirror_sources[("acl-1", sid)] = "team"
    node, a, b = (f"drive/{name}#{sid}" for name in ("notes", "a", "b"))
    for uri in (node, a, b):
        world.doc(uri, ns="acl-1", tags=(f"source-id:{sid}",))
        world.admitted.add(("acl-1", uri))
    for owner in (a, b) if first == "a" else (b, a):
        world.alias("drive/old-notes", node, ns="acl-1", reason="lookup_form", owner=owner)
    world.link(SEED, SEED, "drive/old-notes")
    proved: list[tuple[Any, ...]] = []
    monkeypatch.setattr(item_links_read, "Proofs", lambda _plan, items: proved.append(items))

    assert targets(await world.get(SEED)) == ["drive/notes"]
    assert sorted(item.candidate["source_uri"] for item in proved[0]) == [a, node]


async def test_resolve_binds_keys_and_addresses_a_form_field_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when a list is bound whole: ClickHouse refuses a form field past 128 KiB, so
    an item linking a few thousand targets would answer 500."""
    from server.knowledge.store import documents

    ch = RecordingCH(strict=False)
    monkeypatch.setattr(documents, "_default_client", lambda: ch)
    monkeypatch.setattr(store, "_default_client", lambda: ch)
    plan = SimpleNamespace(sources={})
    scope = LinkScope(ORG, ("pub",), 0, plan, (), LabelScope(targets=("pub",)), EVERY_EXTRACTOR)  # type: ignore[arg-type]
    addresses = [f"https://example.com/{'p' * 60}/{i}" for i in range(6_000)]

    owners = (("pub", "docs/o.md"),)
    ends = {key(ORG, a): EndRef(key(ORG, a), a, owners, "pub") for a in addresses}
    await item_links_read.resolve(scope, ends)

    aliases = [c for c in ch.calls if "loom.address_aliases" in c.sql]
    heads = [c for c in ch.calls if "loom.documents" in c.sql]
    assert len(aliases) > 1 and len(heads) > 1
    assert sorted(k for c in aliases for k in c.params["keys"]) == sorted(
        key(ORG, a) for a in addresses
    )
    assert all(ch_params.fits(c.params["keys"]) for c in aliases)
    assert sorted(u for c in heads for u in c.params["uris"]) == sorted(addresses)
    assert all(ch_params.fits(c.params["uris"]) for c in heads)


async def test_an_access_check_keeps_the_callers_query_tag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when the check sets its tag for the rest of the caller's statements, which
    `system.query_log` would then lay at the check's door."""
    plan = source_access.ReadPlan(org=ORG, sources={("acl-1", "s"): "team"})
    seen: list[str] = []

    async def check(candidates: Any, *, chunks: bool) -> list[Any]:
        seen.append(current_query_tag())
        return []

    monkeypatch.setattr(plan, "_check", check)
    with query_tag("knowledge.links.read"):
        await plan.check([{"namespace": "acl-1", "source_uri": "a#s"}])
        assert (seen, current_query_tag()) == (["knowledge.mirror.check"], "knowledge.links.read")


async def test_two_address_forms_of_the_seed_read_as_one_link(world: LinkWorld) -> None:
    world.doc("docs/x.md")
    world.alias("kb/seed", SEED, reason="lookup_form")
    world.link("docs/x.md", "docs/x.md", SEED, asserter="field:refs", basis="declared")
    world.link("docs/x.md", "docs/x.md", "kb/seed")

    graph = await world.get(SEED)

    assert [(e["from"], e["to"], e["asserters"]) for e in graph["edges"]] == [
        ("docs/x.md", SEED, ["field:refs", "stated:text"]),
    ]


async def test_an_alias_the_seed_asserts_for_another_item_adds_no_key(world: LinkWorld) -> None:
    """Fails when the seed is linked by every alias it asserts: a link to the item its
    alias names would be served as a link to the seed."""
    world.doc("docs/other.md")
    world.doc("docs/x.md")
    world.alias("kb/other", "docs/other.md", reason="lookup_form", owner=SEED)
    world.link("docs/x.md", "docs/x.md", "kb/other")

    assert (await world.get(SEED))["edges"] == []
    assert targets(await world.get("docs/x.md")) == ["docs/other.md"]


async def test_a_mirrored_node_shows_its_registration_and_bare_address(world: LinkWorld) -> None:
    sid = "5f0c1d2e-3a4b-4c5d-8e9f-0a1b2c3d4e5f"
    copy = f"drive/notes#{sid}"
    world.mirror_sources[("acl-1", sid)] = "team"
    world.doc(copy, ns="acl-1", tags=(f"source-id:{sid}",), title="Notes")
    world.admitted.add(("acl-1", copy))
    world.link(copy, "drive/notes", SEED, ns="acl-1")

    graph = await world.get(SEED)

    node = graph["nodes"][1]
    assert (node["address"], node["namespace"], node["title"]) == ("drive/notes", "team", "Notes")
    assert graph["edges"][0]["from"] == "drive/notes"
    assert "acl-1" not in str(graph) and sid not in str(graph)
    world.admitted.clear()  # the copy's access list no longer admits the reader
    assert (await world.get(SEED))["edges"] == []


@pytest.mark.parametrize("ended", ["", "node", "asserter"])
async def test_a_served_copy_is_proved_again_before_the_answer_is_sent(
    world: LinkWorld, ended: str
) -> None:
    """Fails when a mirrored copy the graph serves keeps no proof: access to the copy a
    node shows, or to the copy asserting a served link, that ends between the read's
    check and the answer would still send its address and title, or its link."""
    copies: dict[str, str] = {}
    for name, sid in (
        ("node", "5f0c1d2e-3a4b-4c5d-8e9f-0a1b2c3d4e5f"),
        ("asserter", "6a1d2e3f-4b5c-4d6e-9f0a-1b2c3d4e5f60"),
    ):
        copies[name] = f"drive/{name}#{sid}"
        world.mirror_sources[("acl-1", sid)] = "team"
        world.doc(copies[name], ns="acl-1", tags=(f"source-id:{sid}",), title=name)
        world.admitted.add(("acl-1", copies[name]))
    world.alias("drive/node", copies["node"], ns="acl-1", reason="lookup_form")
    world.doc("docs/x.md")
    world.link(SEED, SEED, "drive/node")
    world.link(copies["asserter"], SEED, "docs/x.md", ns="acl-1", relation="mentions")
    sent: list[dict[str, Any]] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        graph = await world.get(SEED)
        assert sorted(targets(graph)) == ["docs/x.md", "drive/node"]
        if ended:  # the copy's access list no longer admits the reader
            world.admitted.discard(("acl-1", copies[ended]))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": json.dumps(graph).encode()})

    async def deliver(message: dict[str, Any]) -> None:
        sent.append(message)

    answer = request_tail.RequestTailMiddleware(app)({"type": "http"}, None, deliver)
    if not ended:
        await answer
        assert b"drive/node" in sent[-1]["body"]
        return
    with pytest.raises(request_tail.RequiredTailError):
        await answer
    assert sent == []


async def test_namespaces_past_the_fan_out_cap_are_counted(world: LinkWorld) -> None:
    world.skipped = ["far-1", "far-2"]
    assert (await world.get(SEED))["_unread"] == 2


# --- cuts, order and cursors ----------------------------------------------------------


async def test_limit_cuts_with_what_remains_and_next_serves_the_rest(world: LinkWorld) -> None:
    hub = world.hub(SEED, 120)

    pages = await world.follow(SEED, limit=50)

    first = pages[0]["nodes"][0]
    assert first["truncated"] is True and first["degree"] == 120
    assert (first["cut"]["reason"], first["cut"]["remaining"]) == ("limit", 70)
    assert first["cut"]["next"]["op"] == "knowledge.get"
    assert first["cut"]["next"]["arguments"]["links"]["limit"] == 50
    assert [len(p["edges"]) for p in pages] == [50, 50, 20]
    assert served(pages) == hub[::-1]  # newest first, each once


async def test_limit_unset_serves_every_link(world: LinkWorld) -> None:
    world.hub(SEED, 120)
    graph = await world.get(SEED)
    assert len(graph["edges"]) == 120 and graph["nodes"][0]["degree"] == 120
    assert "cut" not in graph and "cut" not in graph["nodes"][0]


async def test_limit_unset_past_the_node_cap_cuts_nodes(
    world: LinkWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "knowledge_links_traverse_max_nodes", 100)
    hub = world.hub(SEED, 150)

    pages = await world.follow(SEED)

    assert len(pages[0]["nodes"]) == 100 and pages[0]["cut"]["reason"] == "nodes"
    assert pages[0]["truncated"] is True
    assert [len(p["edges"]) for p in pages] == [99, 51]
    assert served(pages) == hub[::-1]


async def test_a_page_the_node_cap_stops_is_cut_for_nodes_whatever_its_limit(
    world: LinkWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a page the node cap stops under a larger `limit` is cut as past its
    `limit` alone: the graph's cut serves the rest up to the limit, and the node's cut the
    links past it."""
    monkeypatch.setattr(settings, "knowledge_links_traverse_max_nodes", 100)
    hub = world.hub(SEED, 150)

    pages = await world.follow(SEED, limit=120)

    first = pages[0]
    assert first["cut"]["reason"] == "nodes"
    assert first["nodes"][0]["cut"]["reason"] == "limit"
    assert first["nodes"][0]["cut"]["remaining"] == 30
    assert [len(p["edges"]) for p in pages] == [99, 21, 30]
    assert served(pages) == hub[::-1]


async def test_strong_links_come_first_then_the_newest(world: LinkWorld) -> None:
    hub = world.hub(SEED, 300, strong_every=3)

    pages = await world.follow(SEED, authority="all", limit=50)

    order = served(pages)
    strong = [t for i, t in enumerate(hub) if i % 3 == 0][::-1]
    lead = [t for i, t in enumerate(hub) if i % 3][::-1]
    assert order == strong + lead
    assert [e["authority"] for p in pages for e in p["edges"]] == ["strong"] * 100 + ["lead"] * 200


async def test_hub_order_sorts_strong_then_newest_from_visible_rows(world: LinkWorld) -> None:
    """Fails when a link's recency is taken from every row of it: the newest assertion of
    the link to A, made by an item the reader cannot read, would move A ahead of B, and
    the order would tell the reader that the item exists."""
    world.reach.add("team")
    world.doc("docs/a.md")
    world.doc("docs/b.md")
    world.doc("docs/hidden.md", ns="team")
    world.withheld.add(("team", "docs/hidden.md"))
    world.link(SEED, SEED, "docs/a.md", at=AT)
    world.link(SEED, SEED, "docs/b.md", at=AT + timedelta(minutes=1))
    world.link(
        "docs/hidden.md", SEED, "docs/a.md", ns="team", asserter="person:h",
        at=AT + timedelta(minutes=2),
    )  # fmt: skip

    graph = await world.get(SEED)

    assert targets(graph) == ["docs/b.md", "docs/a.md"]
    assert [e["asserters"] for e in graph["edges"]] == [["stated:text"], ["stated:text"]]


async def test_the_order_is_the_same_whatever_the_page_size(
    world: LinkWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.hub(SEED, 300, strong_every=3)
    wide = served(await world.follow(SEED, authority="all", limit=50))
    monkeypatch.setattr(settings, "knowledge_links_hub_degree", 10)
    assert served(await world.follow(SEED, authority="all", limit=50)) == wide


async def test_links_past_the_block_follow_in_key_order(
    world: LinkWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(item_links_read, "SEED_ORDER_MAX", 99)
    hub = world.hub(SEED, 250)

    pages = await world.follow(SEED, limit=40)

    assert [len(p["edges"]) for p in pages] == [40, 40, 20, 40, 40, 40, 30]
    assert sorted(served(pages)) == sorted(hub) and len(served(pages)) == 250
    block = served(pages[:3])
    assert block == sorted(block, reverse=True)  # the block's links, newest first
    third = pages[2]["nodes"][0]
    assert third["degree_bounded"] is True and "remaining" not in third["cut"]
    tail = served(pages[3:])
    by_key = sorted(tail, key=lambda t: key(ORG, t))
    assert tail == by_key  # the tail in key order
    # A tail page counts from its position, so it names no degree, the last one included.
    assert all(not {"degree", "degree_bounded"} & p["nodes"][0].keys() for p in pages[3:]), [
        p["nodes"][0] for p in pages[3:]
    ]
    # Each tail page reads by whole-link position, never a row's.
    tail_reads = [
        p for p in world.pages if any(isinstance(a, LinkPosition) for a in p.after.values())
    ]
    assert tail_reads and all(
        a.rank == 2 for p in tail_reads for a in p.after.values() if isinstance(a, LinkPosition)
    )


async def test_degree_bounded_omits_remaining(
    world: LinkWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(item_links_read, "SEED_ORDER_MAX", 100)
    world.hub(SEED, 500)

    node = (await world.get(SEED, limit=50))["nodes"][0]

    assert node["degree_bounded"] is True and node["degree"] == 101
    assert node["cut"]["reason"] == "limit" and "remaining" not in node["cut"]


async def test_a_link_longer_than_a_page_advances_and_is_served_whole(
    world: LinkWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "knowledge_links_hub_degree", 10)
    world.doc("docs/long.md")
    for i in range(40):
        world.doc(f"o/{i:02d}.md")
        world.link(f"o/{i:02d}.md", SEED, "docs/long.md", relation="mentions")
    for i in range(6):
        world.doc(f"docs/s{i}.md")
        world.link(
            SEED, SEED, f"docs/s{i}.md", relation="mentions", at=AT + timedelta(hours=1, minutes=i)
        )

    pages = await world.follow(SEED, limit=5)

    assert [len(p["edges"]) for p in pages] == [5, 2]
    long = [e for p in pages for e in p["edges"] if e["to"] == "docs/long.md"]
    assert len(long) == 1 and len(long[0]["asserters"]) == 1
    assert sorted(served(pages)) == sorted(["docs/long.md", *(f"docs/s{i}.md" for i in range(6))])


async def test_node_links_carries_a_link_across_pages(
    world: LinkWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "knowledge_links_hub_degree", 10)
    world.doc("docs/long.md")
    for i in range(40):
        world.doc(f"o/{i:02d}.md")
        world.link(
            f"o/{i:02d}.md", SEED, "docs/long.md", relation="mentions", asserter=f"person:p{i}"
        )
    for i in range(6):
        world.doc(f"docs/s{i}.md")
        world.link(SEED, SEED, f"docs/s{i}.md", relation="mentions")
    scope, seed = await item_links_read.scope_for(ORG, "pub"), seed_ref()

    got = await links_of(scope, seed, 5)

    assert len(got.links) == 7 and not got.degree_bounded
    long = next(link for link in got.links if link.other_address == "docs/long.md")
    assert len(long.asserters) == 40
    assert len(world.pages) <= -(-46 // 11) + 1
    # Each later page binds the last row the page before returned, all six columns.
    assert all(isinstance(a, RowPosition) for p in world.pages[1:] for a in p.after.values())
    assert all(p.per_end == 11 for p in world.pages)


async def test_a_cursor_from_another_caller_or_request_is_refused(
    world: LinkWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.hub(SEED, 30)
    nxt = next_call(await world.get(SEED, limit=10))
    assert nxt is not None
    cursor = nxt["arguments"]["links"]["cursor"]

    with pytest.raises(CursorFiltersChangedError):
        await world.get(SEED, limit=20, cursor=cursor)
    world.doc("docs/other.md")
    with pytest.raises(CursorFiltersChangedError):
        await world.get("docs/other.md", limit=10, cursor=cursor)
    world.install(monkeypatch, subject="bob")
    with pytest.raises(ValidationError):
        await world.get(SEED, limit=10, cursor=cursor)


async def test_a_cursor_naming_another_node_is_refused(world: LinkWorld) -> None:
    world.hub(SEED, 3)
    req = {"limit": 1}
    digest = walk_digest(
        ["pub\n" + SEED], relations=None, authority="strong", direction="both", depth=1, limit=1
    )
    forged = WalkCursor("limit", 1, node_name(7), LinkPosition(0, -1, "references", 1, 9), AT)
    packed = cursor_envelope.pack(forged.fields(), digest)
    cursor = cursors.encode_bound_key(("knowledge.get", ORG, "pub", "ana"), packed)

    with pytest.raises(CursorInvalidError):
        await world.get(SEED, cursor=cursor, **req)


async def test_a_reply_cursor_continues_as_nodes(world: LinkWorld) -> None:
    hub = world.hub(SEED, 5)
    first_link = key(ORG, hub[-1])
    after = LinkPosition(
        0, -int((AT + timedelta(minutes=4)).timestamp() * 1000), "references", 1, first_link
    )
    digest = walk_digest(
        ["pub\n" + SEED], relations=None, authority="strong", direction="both", depth=1, limit=None
    )
    # A continuation reads at its first page's time, after every link was asserted.
    reply = WalkCursor("reply", 1, node_name(key(ORG, SEED)), after, AT + timedelta(hours=1))
    cursor = cursors.encode_bound_key(
        ("knowledge.get", ORG, "pub", "ana"), cursor_envelope.pack(reply.fields(), digest)
    )

    graph = await world.get(SEED, cursor=cursor)

    assert targets(graph) == hub[-2::-1]


async def test_depth_past_the_hops_setting_is_named_in_applied(world: LinkWorld) -> None:
    graph = await world.get(SEED, depth=6)
    assert graph["_applied"] == [
        {
            "field": "links.depth",
            "requested": 6,
            "served": 3,
            "setting": "knowledge_links_traverse_max_hops",
        }
    ]
    assert (await world.get(SEED, depth=3))["_applied"] == []


async def test_a_request_is_checked_before_the_gate(
    world: LinkWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when the gate answers first: a replica that sees the fleet behind would
    serve an empty graph where one that sees it ready refuses the same request."""

    async def behind(_migration: int) -> bool:
        return False

    monkeypatch.setattr(item_links_read, "fleet_at_cached", behind)

    with pytest.raises(ValidationError) as refused:
        await world.get(SEED, relations=["shuts"])
    assert refused.value.extra["reason"] == "relation_unknown"
    with pytest.raises(ValidationError, match="cursor is not one this op issued"):
        await world.get(SEED, cursor="not-a-cursor")
    assert world.pages == []


async def test_before_every_replica_reads_the_tables_nothing_is_read(
    world: LinkWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def behind(_migration: int) -> bool:
        return False

    world.hub(SEED, 3)
    monkeypatch.setattr(item_links_read, "fleet_at_cached", behind)

    assert await world.get(SEED) == {
        "nodes": [], "edges": [], "truncated": False, "_applied": [], "_unread": 0
    }  # fmt: skip
    assert world.pages == []


async def test_a_read_of_an_address_no_link_can_name_is_timed(
    world: LinkWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    timed: list[int] = []

    def record(seconds: float, *, depth: int, cuts: Any = ()) -> None:
        timed.append(depth)

    monkeypatch.setattr(item_links_read.metrics, "record_link_read", record)
    long = "docs/" + "a" * 2_100 + ".md"  # past what an address a link names holds
    world.doc(long)

    graph = await world.get(long)

    assert [n["address"] for n in graph["nodes"]] == [long] and graph["edges"] == []
    assert timed == [1]


# --- the knowledge.get answer -----------------------------------------------------------


async def test_a_links_read_is_priced_as_its_own_shape(
    fetched: LinkWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a read with `links` keeps the op's base budget, which every read of a
    document with more than a few links passes, or when a walk over several hops is held
    to the bound of a read at depth 1, which an ordinary walk passes. The shape follows
    the depth served."""
    shapes = OP_SHAPE_BUDGETS_P99_MS["knowledge.get"]
    walk, links = item_links_read.WALK_SHAPE, item_links_read.LINKS_SHAPE
    assert shapes[walk] > shapes[links]

    async def priced(**fields: Any) -> str:
        """The shape a request of `fields` is priced as, from none, as each request
        starts (`begin_request`)."""
        note_budget_shape("")
        await handled(**fields)
        return current_budget_shape()

    assert await priced() == ""
    assert await priced(links={}) == links
    assert await priced(links={"depth": 2}) == walk
    assert await priced(links={"depth": 2}, fields=["source_uri"]) == walk  # the graph alone
    monkeypatch.setattr(settings, "knowledge_links_traverse_max_hops", 1)
    assert await priced(links={"depth": 2}) == links


async def test_get_names_the_link_options_it_does_not_serve(
    world: LinkWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from server.knowledge.api.models_knowledge import KnowledgeGetInput, KnowledgeGetOutput

    world.skipped = ["far"]
    inp = KnowledgeGetInput(
        org=ORG, namespace="pub", items=[{"namespace": "pub", "source_uri": SEED}],
        links={"as_of": "2026-01-01T00:00:00Z", "derived": True, "depth": 6},
    )  # fmt: skip
    out = KnowledgeGetOutput(found=True, source_uri=SEED)

    walk = await item_links_read.read_item_links(inp, [("pub", SEED)], call={}, records={})
    item_links_read.note_walk(out, walk, inp)
    out.graph = item_links_read.answer_graph(walk, None)

    assert out.graph is not None and out.graph.nodes[0].address == SEED
    assert out.ignored_args == ["links.derived"]  # a read of several walks no derived rule
    assert [a.field for a in out.applied] == ["links.depth"]
    assert out.namespaces_unread_count == 1
    assert "derived_warnings" not in out.graph.model_dump(mode="json")


async def test_derived_is_served(world: LinkWorld) -> None:
    """`links.derived` is served, not named in `ignored_args`: the graph always carries
    `derived_warnings`, [] when no rule answered fewer links."""
    from server.knowledge.api.models_knowledge import KnowledgeGetInput, KnowledgeGetOutput

    inp = KnowledgeGetInput(org=ORG, namespace="pub", source_uri=SEED, links={"derived": True})
    out = KnowledgeGetOutput(found=True, source_uri=SEED)

    await document_reads._links(inp, world.seed_row(SEED), out)

    assert out.ignored_args is None
    assert out.graph is not None
    assert out.graph.model_dump(mode="json")["derived_warnings"] == []


def test_a_graph_is_measured_as_the_fence_sends_it() -> None:
    """Fails when a graph is measured unfenced over MCP: a copied item's fenced title and
    the line that says what the markers mean would push the reply past its budget. A
    graph with nothing to fence measures alike."""
    from server.knowledge.api.models_links import Graph, GraphNode
    from server.memory.domain import prompt_fence

    def node(address: str, source_class: str, hop: int) -> GraphNode:
        return GraphNode(
            address=address, title=address.upper(), kind="document",
            source_class=source_class, state="live", hop=hop,
        )  # fmt: skip

    trusted = Graph(nodes=[node("a", "asserted", 0)], edges=[])
    copied = Graph(nodes=[*trusted.nodes, node("b", "external", 1)], edges=[])
    plain = units.reply_chars(copied.model_dump(mode="json"))

    mcp = ReplyBudget(fences_copied_text=True)
    assert item_links_read.graph_chars(copied, "asserted", ReplyBudget()) == plain
    fenced = item_links_read.graph_chars(copied, "asserted", mcp)
    assert fenced > plain + len(prompt_fence.UNTRUSTED_NOTE)
    assert item_links_read.graph_chars(trusted, "asserted", mcp) == units.reply_chars(
        trusted.model_dump(mode="json")
    )


async def test_a_graph_past_its_room_is_cut_at_the_last_link_that_fits(world: LinkWorld) -> None:
    hub = world.hub(SEED, 40)
    room = Room(15, lambda graph: len(graph.edges), "reply_budget")

    pages = await world.follow(SEED, room=room, limit=20)

    # The links up to `limit` in two pages, then the node's own `next` past it in two.
    assert [len(p["edges"]) for p in pages] == [15, 5, 15, 5]
    assert served(pages) == hub[::-1]
    first = pages[0]
    assert first["cut"]["reason"] == "reply_budget" and first["truncated"] is True
    assert first["nodes"][0]["cut"]["reason"] == "limit"
    nxt = first["cut"]["next"]["arguments"]
    assert nxt["links"]["limit"] == 20 and nxt["fields"] == ["source_uri"]


async def test_a_graph_past_the_reply_budget_is_cut_and_continued(fetched: LinkWorld) -> None:
    """Fails when the graph is not fitted: 300 links on an MCP fetch with `links: {}`
    leave the text no room, and the fetch is refused for a budget the caller cannot
    raise."""
    hub = fetched.hub(SEED, 300)
    budget = 48_000

    pages = [await handled(budget, links={})]
    while pages[-1].graph is not None and (cut := pages[-1].graph.cut) is not None:
        assert len(pages) < 20 and cut.reason == "transport_ceiling"
        pages.append(await handled(budget, **cut.next.arguments))

    assert len(pages) > 1
    assert all(units.reply_chars(p.model_dump(mode="json")) <= budget for p in pages)
    assert [e.to for p in pages if p.graph for e in p.graph.edges] == hub[::-1]
    assert pages[0].content == "text" and pages[0].complete  # the text keeps its page
    assert all(p.content is None for p in pages[1:])  # a continuation reads the graph alone


async def test_a_graph_is_fitted_beside_the_fields_the_links_read_adds(world: LinkWorld) -> None:
    """Fails when the room is measured before `applied`, `ignored_args` and the unread
    count are set: an answer with no text, its graph fitted to that room, ends past its
    budget whenever the last link left out was shorter than they are."""
    world.hub(SEED, 80)
    world.skipped = [f"far-{i}" for i in range(12)]
    inp = KnowledgeGetInput(
        org=ORG, namespace="pub", source_uri=SEED,
        links={"depth": 6, "as_of": "2026-12-02T00:00:00Z", "derived": True},
    )  # fmt: skip

    for budget in range(8_000, 8_400, 20):  # across more than one link's share of a reply
        out = KnowledgeGetOutput(found=True, source_uri=SEED)
        with bind_budget(ReplyBudget(budget, "transport_ceiling")):
            await document_reads._links(inp, world.seed_row(SEED), out)
        assert out.graph is not None and out.graph.cut is not None
        assert units.reply_chars(out.model_dump(mode="json")) <= budget, budget
    assert (out.applied, out.namespaces_unread_count) != ([], None)


async def test_a_links_next_repeats_the_calls_text_and_budget_fields(fetched: LinkWorld) -> None:
    """Fails when a links `next` names the item and its links alone: it would read on
    under another budget than the call's `reply_chars` (over HTTP, none, so every link
    left at once) and serve another span of the text."""
    fetched.hub(SEED, 300)
    asked: dict[str, Any] = {
        "reply_chars": 9_000,
        "chars": {"start": 0, "end": 2},
        "include_superseded": True,
    }

    limited = await handled(**asked, links={"limit": 5})
    fitted = await handled(9_000, **asked, links={})

    assert limited.graph is not None and fitted.graph is not None
    node_cut, graph_cut = limited.graph.nodes[0].cut, fitted.graph.cut
    assert node_cut is not None and graph_cut is not None
    for nxt in (node_cut.next, graph_cut.next):
        assert {k: nxt.arguments[k] for k in asked} == asked
        assert {"reply_offset", "reply_set"}.isdisjoint(nxt.arguments)


async def test_a_deleted_document_answers_no_graph(
    fetched: LinkWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from server.knowledge.app import links_read

    async def replacers(org: str, keys: Any) -> dict[Any, Any]:
        return {}

    monkeypatch.setattr(links_read, "replacers", replacers)
    fetched.hub(SEED, 3)
    fetched.heads[("pub", SEED)].deleted = True

    out = await handled(include_superseded=True, links={"depth": 2})

    assert out.graph is None and out.applied == []
    assert not {"graph", "applied", "ignored_args"} & out.model_dump(mode="json").keys()
    assert fetched.pages == []


async def test_a_mirrored_copy_reads_its_links_by_its_bare_address(
    fetched: LinkWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from server.knowledge.app import source_documents, source_publication

    sid = "5f0c1d2e-3a4b-4c5d-8e9f-0a1b2c3d4e5f"
    copy = f"drive/notes#{sid}"
    fetched.marked = True
    fetched.mirror_sources[("acl-1", sid)] = "pub"
    fetched.doc(copy, ns="acl-1", tags=(f"source-id:{sid}",), title="Notes")
    fetched.doc("docs/x.md")
    fetched.link("docs/x.md", "docs/x.md", "drive/notes", relation="mentions")

    async def admitted(plan: Any, namespace: str, uri: str) -> Any:
        assert (namespace, uri) == ("pub", "drive/notes")
        row = fetched.seed_row(copy, ns="acl-1")
        return SimpleNamespace(row=row, admitted=SimpleNamespace(namespace="pub"))

    monkeypatch.setattr(source_documents, "get", admitted)
    monkeypatch.setattr(source_publication, "retain_document", lambda plan, checked: None)

    out = await handled(source_uri="drive/notes", links={})

    assert out.graph is not None
    seed = out.graph.nodes[0]
    assert (seed.address, seed.namespace, seed.degree) == ("drive/notes", "pub", 1)
    assert [(e.from_, e.to, e.relation) for e in out.graph.edges] == [
        ("docs/x.md", "drive/notes", "mentioned_by")
    ]
    assert "acl-1" not in str(out.graph) and sid not in str(out.graph)


async def test_a_read_of_the_past_names_links_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    from server.knowledge.api.models_knowledge import KnowledgeGetInput, KnowledgeGetOutput
    from server.knowledge.app import past_time

    async def get_past(inp: Any) -> KnowledgeGetOutput:
        return KnowledgeGetOutput(found=True, source_uri=inp.source_uri)

    monkeypatch.setattr(past_time, "get_past", get_past)
    inp = KnowledgeGetInput(org=ORG, namespace="pub", source_uri=SEED, revision=1, links={})

    out = await document_reads.handle_knowledge_get(inp)

    assert out.ignored_args == ["links"] and out.graph is None


async def test_fields_keep_the_graph_and_what_says_how_it_was_read(fetched: LinkWorld) -> None:
    """Fails when `fields` drops the graph of a request that sent `links`, or a field that
    says how it was read: an answer that reads links keeps them whatever `fields` names."""
    fetched.doc("docs/issue.md")
    fetched.link(SEED, SEED, "docs/issue.md")

    dumped = (await handled(fields=["title"], links={"depth": 6})).model_dump(mode="json")

    assert targets(dumped["graph"]) == ["docs/issue.md"]
    assert [a["field"] for a in dumped["applied"]] == ["links.depth"]
    assert "content" not in dumped


def test_a_catalogue_card_names_links_ignored() -> None:
    from server.knowledge.api.models_knowledge import KnowledgeGetInput, KnowledgeGetOutput

    address = "catalog://pub/docs"
    card = KnowledgeGetOutput(found=True, source_uri=address)
    inp = KnowledgeGetInput(org=ORG, namespace="pub", source_uri=address, links={})

    out = document_reads._card_answer(card, inp, None)

    assert out.ignored_args == ["links"] and out.graph is None


def test_an_answer_without_links_carries_none_of_their_fields() -> None:
    from server.knowledge.api.models_knowledge import KnowledgeGetOutput

    dumped = KnowledgeGetOutput(found=True, source_uri=SEED).model_dump(mode="json")
    assert not {"graph", "applied", "ignored_args", "namespaces_unread_count"} & dumped.keys()


# --- the statements ---------------------------------------------------------------------


async def test_end_rows_one_arm_per_key() -> None:
    ch = RecordingCH(strict=False)
    terms = authority_terms(
        LinkScope(ORG, ("pub",), 0, None, (), None, EVERY_EXTRACTOR),  # type: ignore[arg-type]
        "strong",
    )
    keys = list(range(1, 301))
    after = {2: RowPosition("mentions", 2, 9, "pub", "docs/o.md", "stated:text"),
             3: LinkPosition(2, 0, "fixes", 1, 7)}  # fmt: skip

    await store.end_rows(
        ORG, keys, ["pub"], pairs=[("fixes", "out")], direction="both", terms=terms,
        after=after, per_end=11, ch=ch,
    )  # fmt: skip

    statements = ch.calls
    assert len(statements) == 3
    first = statements[0]
    assert first.sql.count("UNION ALL") == store.END_ARMS_MAX - 1
    arms = first.sql.split(" UNION ALL ")
    assert "end_key = {k0:UInt64}" in arms[0] and "{p0_" not in arms[0]  # a first page
    assert "LIMIT {per_end:UInt32}" in arms[0] and "FINAL" in arms[0]
    row_arm, link_arm = arms[1], arms[2]
    assert "(relation > {p1_0:String} OR (relation = {p1_0:String} AND" in row_arm
    assert "asserter > {p1_5:String}" in row_arm and ") > (" not in row_arm
    assert "other_key > {p2_2:UInt64}" in link_arm and "{p2_3" not in link_arm
    assert first.params["p1_1"] == "in" and first.params["p2_1"] == "out"
    assert "(relation, toString(direction)) IN {pairs:Array(Tuple(String, String))}" in arms[0]
    assert "authority = 'strong' AND NOT (startsWith(asserter, 'extractor:'))" in arms[0]
    assert first.params["per_end"] == 11 and first.params["pairs"] == [("fixes", "out")]


async def test_alias_reads_bind_a_hop_in_chunks_that_each_fit_a_form_field() -> None:
    """A hop binds every node it reached, past what one form field carries: each alias
    read takes them in chunks, one statement each, every key once and in order."""
    ch = RecordingCH(strict=False)
    keys = list(range(1 << 63, (1 << 63) + 8_000))
    uris = [f"kb://docs/{'notes-' * 10}{i:05d}.md" for i in range(3_000)]
    owners = {("pub", uri): [uri] for uri in uris}

    await store.alias_rows(ORG, keys, ["pub"], ch=ch)
    await store.owned_alias_addresses(ORG, owners, ch=ch)

    for needle, param, sent in (
        ("FROM loom.address_aliases ", "keys", keys),
        ("FROM loom.address_alias_owners ", "owners", [("pub", uri) for uri in uris]),
        ("FROM loom.address_alias_owners ", "names", [("pub", uri, uri) for uri in uris]),
    ):
        parts = [s.params[param] for s in ch.statements(needle)]
        assert len(parts) > 1 and all(ch_params.fits(part) for part in parts), needle
        assert [v for part in parts for v in part] == sent


async def test_head_reads_bind_a_hop_in_chunks_that_each_fit_a_form_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hop's head reads bind its addresses past what one form field carries: one read
    per namespace and chunk, every address once and in order."""
    read: list[tuple[str, list[str]]] = []

    async def head_columns(
        org: str, ns: str, uris: list[str], columns: Any, *, deleted: bool
    ) -> dict[str, dict[str, Any]]:
        assert deleted
        read.append((ns, list(uris)))
        return {u: {"namespace": ns, "source_uri": u} for u in uris}

    monkeypatch.setattr(documents, "head_columns", head_columns)
    uris = [f"kb://docs/{'notes-' * 10}{i:05d}.md" for i in range(3_000)]
    wanted = {(ns, uri) for ns in ("pub", "team") for uri in uris}

    found = await item_links_read.head_rows(ORG, wanted)

    assert set(found) == wanted
    for ns in ("pub", "team"):
        parts = [part for n, part in read if n == ns]
        assert len(parts) > 1 and all(ch_params.fits(part) for part in parts), ns
        assert [u for part in parts for u in part] == uris


async def test_head_columns_reads_the_columns_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[bool, Any, bool]] = []

    async def newest(
        org: str,
        ns: str,
        uris: list[str],
        superseded: bool,
        ch: Any,
        columns: Any,
        own_write: bool = False,
    ) -> Any:
        seen.append((superseded, columns, own_write))
        return {"a": {"superseded_at": None}, "b": {"superseded_at": AT}}

    monkeypatch.setattr(documents, "_newest", newest)

    both = await documents.head_columns(ORG, "pub", ["a", "b"], ("title", "version"), deleted=True)
    assert set(both) == {"a", "b"}
    assert seen[-1] == (True, ("source_uri", "version", "superseded_at", "title"), False)
    assert set(await documents.head_columns(ORG, "pub", ["a", "b"], (), deleted=False)) == {"a"}
    # `own_write` reaches the read as asked.
    own = await documents.head_columns(ORG, "pub", ["a"], (), deleted=False, own_write=True)
    assert set(own) == {"a"}
    assert seen[-1] == (False, ("source_uri", "version", "superseded_at"), True)
    # `head_labels` is the same read over its own columns.
    assert set(await documents.head_labels(ORG, "pub", ["a", "b"])) == {"a"}
    assert seen[-1] == (False, documents._HEAD_LABELS, False)


async def test_the_target_check_finds_who_holds_each_key_with_no_reach_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A target is held where a stored form of its address has a live head in the link's
    namespace, where a live alias of its key names a head or an entity, and as a mirror in
    a reserved namespace; a key nothing holds is absent."""
    from server.knowledge.app import link_targets
    from server.knowledge.app.item_links_read import TargetEnd, resolve_keys
    from server.knowledge.domain.link_checks import Holder
    from server.memory.app import entity_read

    mirror = "acl-" + "0" * 24
    plan, moved, gone = "https://example.com/plan?tab=1", "kb://old.md", "kb://none.md"
    service, project = "entity:service/billing", "entity:project/apollo"
    k = {a: key(ORG, a) for a in (plan, moved, gone, service, project)}
    heads = {("pub", "https://example.com/plan"), (mirror, "https://example.com/plan")}
    heads |= {("team", "kb://new.md")}
    asked: list[Any] = []

    async def alias_targets(org: str, keys: list[int]) -> list[tuple[int, str, str]]:
        asked.append(sorted(keys))
        return [
            (k[plan], mirror, "https://example.com/plan"),
            (k[moved], "team", "kb://new.md"),
            (k[moved], "team", project),
        ]

    async def document_heads(org: str, targets: Any) -> dict[tuple[str, str], object]:
        return {t: object() for t in targets if t in heads}

    async def holders(org: str, addresses: Any) -> dict[str, tuple[str, ...]]:
        asked.append(sorted(addresses))
        return {service: ("ops",), project: ("eng", mirror)}

    monkeypatch.setattr(store, "alias_targets", alias_targets)
    monkeypatch.setattr(link_targets, "document_heads", document_heads)
    monkeypatch.setattr(entity_read, "holders", holders)
    got = await resolve_keys(
        ORG,
        [TargetEnd("pub", a, k[a]) for a in (plan, moved, gone, service)],
    )
    assert got == {
        k[plan]: (Holder(mirror, True), Holder("pub", False)),
        k[moved]: (Holder(mirror, True), Holder("eng", False), Holder("team", False)),
        k[service]: (Holder("ops", False),),
    }
    # the alias read takes only item keys; the entity read the entities and aliased ones
    assert asked == [sorted([k[plan], k[moved], k[gone]]), sorted([service, project])]
