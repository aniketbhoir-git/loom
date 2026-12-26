"""`facts.traverse` with `closure` (`server.memory.app.facts_closure`): the refusals, the
relation an alias or an inverse walks, the hop statement each frontier chunk sends, the
hop default, the walk memo's key, hidden names, a full chunk read again when its names
fold, and the chain behind each node."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import pytest

from server.core.ch import current_query_tag, query_tag
from server.core.errors import ValidationError
from server.identity.app import namespace_ontology
from server.identity.domain import relation_map, relations
from server.identity.domain.relations import RelationDef, RelationIndex
from server.memory.api.models_facts import FactsTraverseInput, FactsTraverseOutput
from server.memory.app import facts as facts_handlers
from server.memory.app import facts_closure
from server.memory.app import identity as identity_app
from server.memory.app.facts_closure import not_transitive_text
from tests.unit.ch_fake import identity_has_time

SCOPE: dict[str, Any] = {"org": "o", "namespace": "n"}
T0 = datetime(2026, 3, 1, tzinfo=UTC)


def _verbs(monkeypatch: pytest.MonkeyPatch, *defs: RelationDef) -> None:
    """The namespace's relation verbs are `defs`."""
    snapshot = namespace_ontology.OntologySnapshot(
        relations=relations.index(defs), relation_map=relation_map.build(defs)
    )

    async def load(org: str, ns: str) -> namespace_ontology.OntologySnapshot:
        return snapshot

    monkeypatch.setattr(namespace_ontology, "load_snapshot", load)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test walks afresh, and `depends_on` is the namespace's one transitive
    relation."""
    from server.memory.app import graph_write_marks

    facts_handlers.reset_traverse_cache()

    async def never_written(org: str, ns: str, *, wait_s: float) -> graph_write_marks.LastWrite:
        return graph_write_marks.LastWrite(written=None, started=datetime.now(UTC))

    monkeypatch.setattr(graph_write_marks, "last_write", never_written)
    _verbs(monkeypatch, RelationDef("depends_on", transitive=True))


class ClosureCH:
    """Answers a closure hop from `edges` (subject -> [(object, weight)], stored under
    `depend_on`) as the statement does: the half its direction reads, the visited names
    left out, each new name once through its strongest edge, at most `cap` rows. With
    `irels` bound, the other half too, over `inverse` (stored under `inverse_form`). Every
    other statement, the identity's reads among them, answers no rows, so every name is
    its own entity."""

    def __init__(
        self,
        edges: dict[str, list[tuple[str, int]]],
        inverse: dict[str, list[tuple[str, int]]] | None = None,
        inverse_form: str = "need_by",
    ) -> None:
        self.edges = edges
        self.inverse = inverse or {}
        self.inverse_form = inverse_form
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.tags: list[str] = []  # the query tag of each of `calls`

    async def query_all(self, sql: str, params: dict[str, Any] | None = None) -> list[Any]:
        p = params or {}
        self.calls.append((sql, p))
        self.tags.append(current_query_tag())
        if "frontier" not in p:
            return []
        out_first = sql.find("subject IN {frontier") != -1 and (
            sql.find("object IN {frontier") == -1
            or sql.find("subject IN {frontier") < sql.find("object IN {frontier")
        )
        out = _half(self.edges, "depend_on", "out" if out_first else "in")
        if "irels" in p:
            out += _half(self.inverse, self.inverse_form, "in" if out_first else "out")
        best: dict[str, dict[str, Any]] = {}
        rows = sorted(
            (r for r in out if r["src"] in p["frontier"] and r["dst"] not in p["visited"]),
            key=lambda r: (-r["pair_co_occur"], r["src"], r["dst"]),
        )
        for row in rows:
            best.setdefault(row["dst"], row)
        return list(best.values())[: p["cap"]]

    def hops(self) -> list[dict[str, Any]]:
        return [p for _, p in self.calls if "frontier" in p]


def _half(
    edges: dict[str, list[tuple[str, int]]], relation: str, direction: str
) -> list[dict[str, Any]]:
    """The rows of one half of a hop over `edges` stored under `relation`."""
    if direction == "out":
        return [_row(s, o, w, "out", relation) for s, objs in edges.items() for o, w in objs]
    return [_row(o, s, w, "in", relation) for s, objs in edges.items() for o, w in objs]


def _row(
    src: str, dst: str, w: int, direction: str = "out", relation: str = "depend_on"
) -> dict[str, Any]:
    return {
        "src": src,
        "dst": dst,
        "relation": relation,
        "direction": direction,
        "pair_co_occur": w,
        "provenance": "extracted",
        "valid_from": T0,
        "valid_to": None,
    }


async def _closure(monkeypatch: pytest.MonkeyPatch, ch: Any, **kw: Any) -> FactsTraverseOutput:
    monkeypatch.setattr(facts_handlers, "get_client", lambda: ch)
    args: dict[str, Any] = {
        **SCOPE,
        "seed_entity": "checkout",
        "relations": ["depends_on"],
        "closure": "out",
        **kw,
    }
    return await facts_handlers.handle_facts_traverse(FactsTraverseInput(**args))


# checkout -> cart -> pricing -> tax -> checkout (a cycle); payment is a sibling that
# only depends on checkout.
GRAPH = {
    "checkout": [("cart", 5), ("ledger", 1)],
    "cart": [("pricing", 3)],
    "pricing": [("tax", 2)],
    "tax": [("checkout", 4)],
    "payment": [("checkout", 7)],
}


@pytest.mark.asyncio
async def test_out_lists_what_the_seed_reaches_with_the_chain_behind_each_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ch = ClosureCH(GRAPH)
    out = await _closure(monkeypatch, ch)
    assert out.seed == "checkout" and not out.truncated
    got = {n.entity: (n.hop, n.path) for n in out.nodes}
    assert got == {
        "cart": (1, ["checkout", "cart"]),
        "ledger": (1, ["checkout", "ledger"]),
        "pricing": (2, ["checkout", "cart", "pricing"]),
        "tax": (3, ["checkout", "cart", "pricing", "tax"]),
    }
    tax = next(n for n in out.nodes if n.entity == "tax")
    assert [(e.entity_a, e.entity_b, e.relation, e.direction, e.co_occur) for e in tax.chain] == [
        ("checkout", "cart", "depends_on", "out", 5),
        ("cart", "pricing", "depends_on", "out", 3),
        ("pricing", "tax", "depends_on", "out", 2),
    ]
    assert all(e.valid_from == T0 and e.valid_to is None for e in tax.chain)
    # The registered name, not the stored form; nothing is stored the other way.
    assert (tax.via_relation, tax.via_direction, tax.via_co_occur) == ("depends_on", "out", 2)
    assert not tax.via_inverse and tax.read_from is None and tax.relation_stored is None
    assert not any(e.via_inverse for e in tax.chain)
    assert tax.via_provenance == "extracted" and tax.cumulative_weight == pytest.approx(1 / 3)
    assert (tax.valid_from, tax.valid_to) == ("2026-03-01T00:00:00.000Z", "")
    # The cycle back to checkout ends the walk: hop 4 reads tax's edges and finds none new.
    hops = ch.hops()
    assert [h["frontier"] for h in hops] == [["checkout"], ["cart", "ledger"], ["pricing"], ["tax"]]
    assert all(h["rels"] == ["depend_on"] for h in hops)


@pytest.mark.asyncio
async def test_in_lists_what_reaches_the_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    ch = ClosureCH(GRAPH)
    out = await _closure(monkeypatch, ch, closure="in")
    got = {n.entity: (n.hop, n.path) for n in out.nodes}
    assert got == {
        "payment": (1, ["checkout", "payment"]),
        "tax": (1, ["checkout", "tax"]),
        "pricing": (2, ["checkout", "tax", "pricing"]),
        "cart": (3, ["checkout", "tax", "pricing", "cart"]),
    }
    cart = next(n for n in out.nodes if n.entity == "cart")
    assert [(e.entity_a, e.entity_b, e.direction) for e in cart.chain] == [
        ("checkout", "tax", "in"),
        ("tax", "pricing", "in"),
        ("pricing", "cart", "in"),
    ]
    assert all("object IN {frontier" in sql for sql, p in ch.calls if "frontier" in p)


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", ["requires", "depends_on"])
async def test_a_verbs_name_and_alias_walk_the_facts_stored_under_either(
    monkeypatch: pytest.MonkeyPatch, asked: str
) -> None:
    # Fails when an alias of a transitive verb is refused, or a walk binds only the form
    # of the spelling it was asked by.
    _verbs(monkeypatch, RelationDef("depends_on", aliases=("requires",), transitive=True))
    ch = ClosureCH(GRAPH)
    out = await _closure(monkeypatch, ch, relations=[asked])
    assert {n.entity for n in out.nodes} == {"cart", "ledger", "pricing", "tax"}
    assert all(h["rels"] == ["depend_on", "requir"] for h in ch.hops())
    assert all("subject IN {frontier" in sql for sql, p in ch.calls if "frontier" in p)


@pytest.mark.asyncio
async def test_an_inverse_walks_its_verbs_facts_the_other_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `needed_by` out from checkout is `depends_on` in: what depends on checkout.
    _verbs(monkeypatch, RelationDef("depends_on", inverse="needed_by", transitive=True))
    ch = ClosureCH(GRAPH)
    out = await _closure(monkeypatch, ch, relations=["needed_by"], closure="out")
    assert {n.entity: n.hop for n in out.nodes} == {"payment": 1, "tax": 1, "pricing": 2, "cart": 3}
    assert all(h["rels"] == ["depend_on"] and h["irels"] == ["need_by"] for h in ch.hops())
    hops = [sql for sql, p in ch.calls if "frontier" in p]
    assert all(sql.index("object IN {frontier") < sql.index("subject IN {frontier") for sql in hops)
    # Served as asked: `payment depends_on checkout` reads `checkout needed_by payment`.
    payment = next(n for n in out.nodes if n.entity == "payment")
    assert (payment.via_relation, payment.via_direction) == ("needed_by", "out")
    assert payment.via_inverse and payment.read_from == "depends_on"
    assert payment.relation_stored == "depend_on"


@pytest.mark.asyncio
async def test_a_closure_walks_the_facts_stored_under_the_inverse_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `cart needed_by checkout` states `checkout depends_on cart`; `pricing` is stated
    # under the name. Both are reached, each chain edge served under the name, out.
    _verbs(monkeypatch, RelationDef("depends_on", inverse="needed_by", transitive=True))
    ch = ClosureCH({"cart": [("pricing", 3)]}, inverse={"cart": [("checkout", 5)]})
    out = await _closure(monkeypatch, ch)
    assert {n.entity: n.hop for n in out.nodes} == {"cart": 1, "pricing": 2}
    pricing = next(n for n in out.nodes if n.entity == "pricing")
    assert [
        (e.entity_a, e.entity_b, e.relation, e.direction, e.via_inverse, e.read_from)
        for e in pricing.chain
    ] == [
        ("checkout", "cart", "depends_on", "out", True, "needed_by"),
        ("cart", "pricing", "depends_on", "out", False, None),
    ]
    assert all(h["rels"] == ["depend_on"] and h["irels"] == ["need_by"] for h in ch.hops())
    # Without an inverse the other half is not read.
    _verbs(monkeypatch, RelationDef("depends_on", transitive=True))
    facts_handlers.reset_traverse_cache()
    plain = ClosureCH(GRAPH)
    await _closure(monkeypatch, plain)
    assert all("irels" not in h for h in plain.hops())
    assert all("object IN {frontier" not in sql for sql, p in plain.calls if "frontier" in p)


@pytest.mark.asyncio
async def test_a_verb_that_is_its_own_inverse_walks_its_facts_from_both_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fails when a symmetric verb's closure reads only its facts' stored direction, or
    # serves a fact read from its far end against the walk's direction: `pricing
    # depends_on cart` states `cart depends_on pricing`, walked out from `cart`.
    _verbs(monkeypatch, RelationDef("depends_on", inverse="depends_on", transitive=True))
    graph = {"checkout": [("cart", 5)], "pricing": [("cart", 3)]}
    ch = ClosureCH(graph, inverse=graph, inverse_form="depend_on")
    out = await _closure(monkeypatch, ch)
    assert {n.entity: n.hop for n in out.nodes} == {"cart": 1, "pricing": 2}
    pricing = next(n for n in out.nodes if n.entity == "pricing")
    assert [
        (e.entity_a, e.entity_b, e.relation, e.direction, e.via_inverse, e.read_from)
        for e in pricing.chain
    ] == [
        ("checkout", "cart", "depends_on", "out", False, None),
        ("cart", "pricing", "depends_on", "out", True, "depends_on"),
    ]
    assert pricing.relation_stored is None
    assert all(h["rels"] == h["irels"] == ["depend_on"] for h in ch.hops())


@pytest.mark.asyncio
async def test_an_alias_of_a_verb_not_marked_transitive_is_refused_in_the_verbs_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _verbs(monkeypatch, RelationDef("calls", aliases=("invokes",)))
    with pytest.raises(ValidationError) as refused:
        await _closure(monkeypatch, ClosureCH(GRAPH), relations=["invokes"])
    assert refused.value.extra["relation"] == "calls"
    assert str(refused.value).startswith("relation calls is not marked transitive")


def _unmarked(name: str) -> str:
    return (
        f"relation {name} is not marked transitive in namespace 'n'; an admin marks it with "
        f"`loom ontology set {name} --kind relation_verb --transitive --namespace n --apply` "
        "(namespace.register_ontology transitive=true)"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("defs", "sent", "relation", "text"),
    [
        # A seed relation with no entry of the namespace, asked by its inverse or an alias.
        ((), "causes", "caused_by", _unmarked("caused_by")),
        ((), "related_to", "references", _unmarked("references")),
        # An entry of a seed name takes the seed's inverse, at any status.
        (
            (RelationDef("caused_by", status="tombstoned"),),
            "causes",
            "caused_by",
            "relation caused_by is retired in namespace 'n'; an admin restores it with "
            "`loom ontology restore caused_by --kind relation_verb --namespace n --apply`, "
            "then marks it with "
            "`loom ontology set caused_by --kind relation_verb --transitive --namespace n --apply`",
        ),
        (
            (RelationDef("depends_on", inverse="needed_by", status="pending"),),
            "needed_by",
            "depends_on",
            "relation depends_on is pending in namespace 'n'; an admin accepts and marks it "
            "with `loom ontology set depends_on --kind relation_verb --status accepted "
            "--transitive --namespace n --apply` "
            "(namespace.register_ontology status=accepted transitive=true)",
        ),
        # A namespace's own verb named as a seed relation's inverse is refused in its own
        # name: the seed's command would register `fixes` and leave `fix_by` unwalked.
        (
            (RelationDef("fixed_by", status="pending"),),
            "fixed_by",
            "fixed_by",
            "relation fixed_by is pending in namespace 'n'; an admin accepts and marks it "
            "with `loom ontology set fixed_by --kind relation_verb --status accepted "
            "--transitive --namespace n --apply` "
            "(namespace.register_ontology status=accepted transitive=true)",
        ),
        (
            (RelationDef("causes", status="tombstoned"),),
            "causes",
            "causes",
            "relation causes is retired in namespace 'n'; an admin restores it with "
            "`loom ontology restore causes --kind relation_verb --namespace n --apply`, "
            "then marks it with "
            "`loom ontology set causes --kind relation_verb --transitive --namespace n --apply`",
        ),
    ],
)
async def test_an_inverse_or_alias_outside_the_map_is_refused_in_its_relations_name(
    monkeypatch: pytest.MonkeyPatch,
    defs: tuple[RelationDef, ...],
    sent: str,
    relation: str,
    text: str,
) -> None:
    # Fails when the refusal finds the relation by its name alone: `causes` is called no
    # relation, though marking `caused_by` transitive makes a closure over it walk.
    _verbs(monkeypatch, *defs)
    ch = ClosureCH(GRAPH)
    with pytest.raises(ValidationError) as refused:
        await _closure(monkeypatch, ch, relations=[sent])
    assert refused.value.extra == {"reason": "relation_not_transitive", "relation": relation}
    assert str(refused.value) == text
    assert not ch.calls


DEPENDS = RelationDef("depends_on", inverse="needed_by", transitive=True)
REQUIRES = replace(DEPENDS, aliases=("requires",))
OWNS = RelationDef("owns", inverse="owned_by", aliases=("own_by",), transitive=True)
IS_A = RelationDef("is_a", inverse="has_instance", transitive=True)
RETIRE = "`loom ontology retire {} --kind relation_verb --namespace n --apply`"
TAKEN_OFF = (
    "namespace 'n', so a closure cannot tell which relation those facts state until all but "
    "one of them are taken off it: "
)
COLLISION = (
    "relation depend_on and relation depends_on are stored as the same verb depend_on in "
    f"{TAKEN_OFF}{RETIRE.format('depend_on')} or {RETIRE.format('depends_on')}"
)
# `owned_by`, the inverse of `owns`, and the alias `own_by` of `belongs_to` store as one.
OWNER = RelationDef("owns", inverse="owned_by", transitive=True)
BELONGS = RelationDef("belongs_to", aliases=("own_by",), transitive=True)
ALIAS_AND_INVERSE = (
    "the alias own_by of belongs_to and the inverse owned_by of owns are stored as the same "
    f"verb own_by in {TAKEN_OFF}`loom ontology set belongs_to --kind relation_verb "
    "--remove-alias own_by --namespace n --apply` or another inverse for owns "
    "(namespace.register_ontology inverse=<name>)"
)
OWN_BY = (
    "relation owns stores own_by and its inverse owned_by as the same verb own_by in "
    "namespace 'n', so a closure cannot tell which way those facts read; an admin "
    "removes own_by from its aliases with `loom ontology set owns --kind "
    "relation_verb --remove-alias own_by --namespace n --apply`"
)
NO_VERB = (
    "relation is_a stores as no verb, so no fact is stored under it for a closure to "
    "follow: the triple writer keeps no verb shorter than two characters"
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("defs", "sent", "relation", "text"),
    [
        # Two verbs stored as one: the map holds neither, and the refusal says why rather
        # than asking to mark a verb already marked. Asked by its inverse, the verb would
        # otherwise walk no form.
        ((DEPENDS, RelationDef("depend_on")), "depends_on", "depends_on", COLLISION),
        ((DEPENDS, RelationDef("depend_on")), "needed_by", "depends_on", COLLISION),
        # A verb whose name collides is refused by an alias or the inverse too, which
        # would otherwise walk the alias's facts alone and look whole.
        ((REQUIRES, RelationDef("depend_on")), "requires", "depends_on", COLLISION),
        ((REQUIRES, RelationDef("depend_on")), "needed_by", "depends_on", COLLISION),
        # An alias of one verb stored as another's inverse: the change is to the alias or
        # the inverse, not a retire.
        ((OWNER, BELONGS), "owned_by", "owned_by", ALIAS_AND_INVERSE),
        ((OWNER, BELONGS), "belongs_to", "belongs_to", ALIAS_AND_INVERSE),
        # One verb reading a form both ways: the fix is on that verb, however it is asked.
        ((OWNS,), "owned_by", "owns", OWN_BY),
        ((OWNS,), "owns", "owns", OWN_BY),
        (
            (RelationDef("precedes", inverse="preceded", transitive=True),),
            "precedes",
            "precedes",
            "relation precedes stores its name and its inverse preceded as the same verb "
            "preced in namespace 'n', so a closure cannot tell which way its facts read; an "
            "admin gives it another inverse (namespace.register_ontology inverse=<name>)",
        ),
        # A name stored as one character: no command makes it walk, by the name or the
        # inverse.
        ((IS_A,), "is_a", "is_a", NO_VERB),
        ((IS_A,), "has_instance", "is_a", NO_VERB),
    ],
)
async def test_a_relation_the_map_leaves_out_is_refused_with_its_cause(
    monkeypatch: pytest.MonkeyPatch,
    defs: tuple[RelationDef, ...],
    sent: str,
    relation: str,
    text: str,
) -> None:
    # Fails when such a relation is refused as not marked transitive, which sends the
    # admin to a command that changes nothing, or is walked over no form.
    _verbs(monkeypatch, *defs)
    ch = ClosureCH(GRAPH)
    with pytest.raises(ValidationError) as refused:
        await _closure(monkeypatch, ch, relations=[sent])
    assert refused.value.extra == {"reason": "relation_not_transitive", "relation": relation}
    assert str(refused.value) == text
    assert not ch.calls


@pytest.mark.asyncio
async def test_a_verb_whose_inverse_alone_collides_walks_by_its_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The facts stored under its name are its own: only its inverse's spelling is refused.
    _verbs(monkeypatch, OWNER, BELONGS)
    ch = ClosureCH(GRAPH)
    await _closure(monkeypatch, ch, relations=["owns"])
    assert ch.hops() and all(h["rels"] == ["own"] for h in ch.hops())


@pytest.mark.asyncio
async def test_a_relation_sent_is_stemmed_outside_the_registrys_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fails when the spelling sent reaches `stored_form`, whose cache keeps each argument:
    # a reader sending long relations would hold a replica's memory.
    _verbs(monkeypatch, replace(DEPENDS, aliases=("requires",)))
    stemmed: list[str] = []
    cached = relation_map.stored_form

    def recorded(spelling: str) -> str:
        stemmed.append(spelling)
        return cached(spelling)

    monkeypatch.setattr(relation_map, "stored_form", recorded)
    monkeypatch.setattr(facts_closure, "stored_form", recorded)
    ch = ClosureCH(GRAPH)
    await _closure(monkeypatch, ch, relations=["Requires"])  # the alias, as a caller spells it
    assert ch.hops() and all(h["rels"] == ["depend_on", "requir"] for h in ch.hops())
    long = "x" * 5000 + "_of"
    with pytest.raises(ValidationError):
        await _closure(monkeypatch, ch, relations=[long])  # no such relation
    assert stemmed and not {"Requires", long} & set(stemmed)


@pytest.mark.asyncio
async def test_a_remembered_closure_is_walked_again_once_an_alias_is_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fails when the memo keys a closure by the spelling sent alone: the second walk would
    # be the one remembered over `depend_on` only.
    ch = ClosureCH(GRAPH)
    await _closure(monkeypatch, ch)
    assert all(h["rels"] == ["depend_on"] for h in ch.hops())
    _verbs(monkeypatch, RelationDef("depends_on", aliases=("requires",), transitive=True))
    ch = ClosureCH(GRAPH)
    await _closure(monkeypatch, ch)
    assert ch.hops() and all(h["rels"] == ["depend_on", "requir"] for h in ch.hops())


@pytest.mark.asyncio
async def test_a_closure_walks_the_forms_its_memo_entry_is_keyed_by(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fails when the walk resolves the relation a second time: a register that lands
    # between the check and the walk would make it read `requir` too, under the key of a
    # walk over `depend_on` alone.
    before = namespace_ontology.OntologySnapshot(
        relations=relations.index(()),
        relation_map=relation_map.build([RelationDef("depends_on", transitive=True)]),
    )
    after = relation_map.build([RelationDef("depends_on", aliases=("requires",), transitive=True)])
    loads: list[int] = []

    async def load(org: str, ns: str) -> namespace_ontology.OntologySnapshot:
        loads.append(1)
        return before if len(loads) == 1 else replace(before, relation_map=after)

    monkeypatch.setattr(namespace_ontology, "load_snapshot", load)
    ch = ClosureCH(GRAPH)
    await _closure(monkeypatch, ch)
    assert len(loads) == 1
    assert ch.hops() and all(h["rels"] == ["depend_on"] for h in ch.hops())


@pytest.mark.asyncio
async def test_a_closure_without_its_resolved_relation_is_not_walked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fails when the walk tests `follow` instead of the input: a closure that reaches it
    # without `require_transitive` would run a typed walk over `relations` and look whole.
    ch = ClosureCH(GRAPH)
    monkeypatch.setattr(facts_handlers, "get_client", lambda: ch)
    walk = FactsTraverseInput(
        **SCOPE, seed_entity="checkout", relations=["depends_on"], closure="out"
    )
    with pytest.raises(AssertionError):
        await facts_handlers._handle_facts_traverse_uncached(
            walk, follow=None, rmap=relation_map.IDENTITY
        )
    assert not ch.calls


@pytest.mark.asyncio
async def test_a_closure_walks_four_hops_unless_max_hops_is_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chain = {f"n{i}": [(f"n{i + 1}", 1)] for i in range(8)}
    out = await _closure(monkeypatch, ClosureCH(chain), seed_entity="n0")
    assert [n.entity for n in out.nodes] == ["n1", "n2", "n3", "n4"]
    facts_handlers.reset_traverse_cache()
    out = await _closure(monkeypatch, ClosureCH(chain), seed_entity="n0", max_hops=2)
    assert [n.entity for n in out.nodes] == ["n1", "n2"]
    plain = FactsTraverseInput(**SCOPE, seed_entity="n0")
    assert facts_handlers.walk_hops(plain) == 2


def _key(**kw: Any) -> tuple[Any, ...]:
    """The memo key of a walk from checkout over depends_on, a closure keyed by what
    `require_transitive` resolves it to."""
    walk = FactsTraverseInput(**SCOPE, seed_entity="checkout", relations=["depends_on"], **kw)
    asked = relation_map.Forms(frozenset({"depend_on"}), frozenset(), "depends_on", "")
    follow = (
        facts_closure.Closure(("depend_on",), walk.closure, (), asked) if walk.closure else None
    )
    return facts_handlers._traverse_key(walk, follow=follow, rmap=relation_map.IDENTITY)


def test_the_memo_keys_a_closure_by_the_hops_it_walks() -> None:
    # Fails when a closure that sent no max_hops shares an entry with a 2-hop one, or
    # misses the entry of one that sent 4, or a plain walk's key changes.
    assert _key(closure="out") == _key(closure="out", max_hops=4)
    assert _key(closure="out") != _key(closure="out", max_hops=2)
    assert _key(closure="out") != _key(closure="in")
    assert _key() == _key(max_hops=2) != _key(closure="out", max_hops=2)


def test_the_memo_keys_a_closure_without_the_fields_it_ignores() -> None:
    # Fails when two closures that differ only in the per-hop top-K, the hub policy or the
    # rank each walk again, or when a plain walk stops keying by them.
    ignored: list[dict[str, Any]] = [
        {"top_k_per_hop": 3},
        {"hub_degree": 5},
        {"hub_share": 0.5},
        {"rank_by": "specificity"},
    ]
    for kw in ignored:
        assert _key(closure="out", **kw) == _key(closure="out")
        assert _key(**kw) != _key()
    assert _key(closure="out", min_co_occur=2) != _key(closure="out")
    assert _key(closure="out", max_nodes=10) != _key(closure="out")


@pytest.mark.asyncio
async def test_max_nodes_bounds_the_closure_and_flags_it(monkeypatch: pytest.MonkeyPatch) -> None:
    ch = ClosureCH({"s": [(f"n{i}", 10 - i) for i in range(6)]})
    out = await _closure(monkeypatch, ch, seed_entity="s", max_nodes=3)
    assert [n.entity for n in out.nodes] == ["n0", "n1", "n2"] and out.truncated
    # One past the room, nothing visited the statement could not bind.
    assert [h["cap"] for h in ch.hops()] == [4]
    facts_handlers.reset_traverse_cache()
    out = await _closure(monkeypatch, ClosureCH(ch.edges), seed_entity="s", max_nodes=6)
    assert len(out.nodes) == 6 and not out.truncated


@pytest.mark.asyncio
async def test_a_hidden_name_is_left_out_and_not_walked_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def hide_cart(identity: Any, names: Any, **_kw: Any) -> frozenset[str]:
        return frozenset({"cart"} & set(names))

    monkeypatch.setattr(identity_app, "hidden_among", hide_cart)
    ch = ClosureCH(GRAPH)
    out = await _closure(monkeypatch, ch)
    assert [n.entity for n in out.nodes] == ["ledger"]
    hops = ch.hops()
    assert [h["frontier"] for h in hops] == [["checkout"], ["ledger"]]
    assert "cart" in hops[1]["visited"]


class TypedClosureCH(ClosureCH):
    """`ClosureCH`, whose votes type `cart`, `pricing` and `tax` services and `ledger` a
    team."""

    labels = {"cart": "service", "pricing": "service", "tax": "service", "ledger": "team"}

    async def query_all(self, sql: str, params: dict[str, Any] | None = None, **_: Any) -> Any:
        if "WITH voting" not in sql:
            return await super().query_all(sql, params)
        p = params or {}
        return [
            {"entity": n, "entity_type": self.labels[n], "rows": 1}
            for n in p["entities"]
            if n in self.labels
        ]


def _typed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The namespace accepts `service` and `team`, and `depends_on` is transitive."""
    from server.identity.domain import type_tree
    from server.identity.domain.type_tree import TypeEntry

    defs = [RelationDef("depends_on", transitive=True)]
    snapshot = namespace_ontology.OntologySnapshot(
        relations=relations.index(defs),
        relation_map=relation_map.build(defs),
        types=type_tree.build([TypeEntry("service", "accepted"), TypeEntry("team", "accepted")]),
    )

    async def load(org: str, ns: str) -> namespace_ontology.OntologySnapshot:
        return snapshot

    monkeypatch.setattr(namespace_ontology, "load_snapshot", load)


@pytest.mark.asyncio
async def test_node_types_leave_a_closures_other_types_out_as_hidden_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fails when a closure lists, or walks through, a node of a type not asked.
    _typed(monkeypatch)
    ch = TypedClosureCH(GRAPH)
    out = await _closure(monkeypatch, ch, node_types=["service"])
    assert [(n.entity, n.entity_type) for n in out.nodes] == [
        ("cart", "service"),
        ("pricing", "service"),
        ("tax", "service"),
    ]
    hops = ch.hops()
    assert hops[1]["frontier"] == ["cart"] and "ledger" in hops[1]["visited"]
    assert not out.truncated


@pytest.mark.asyncio
async def test_a_hop_whose_labels_run_out_is_not_read_again_and_ends_the_walk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A hub whose neighbours are mostly teams: its first read (cap 3) admits one service,
    # and the second (cap 6) finds new names the one vote the budget allows cannot label.
    # Fails when the hop doubles again though no name can be admitted any more, when a
    # name left unlabelled is listed, or when the walk does not say it was cut.
    from server.memory.app import type_filter
    from server.observability import degradations

    _typed(monkeypatch)
    monkeypatch.setattr(type_filter, "LABEL_READS_MAX", 1)
    teams = [(f"t{i}", 19 - i) for i in range(8)]
    ch = TypedClosureCH({"s": [("cart", 20), *teams, ("tax", 1)], "cart": [("pricing", 3)]})
    ch.labels = {**ch.labels, **{t: "team" for t, _ in teams}}
    with degradations.scoped():
        out = await _closure(monkeypatch, ch, seed_entity="s", max_nodes=2, node_types=["service"])
        degraded = degradations.current()
    assert [(n.entity, n.entity_type) for n in out.nodes] == [("cart", "service")]
    assert out.truncated is True
    assert [h["cap"] for h in ch.hops()] == [3, 6]
    assert any(d.startswith("facts.traverse: entity_types_capped") for d in degraded)


@pytest.mark.asyncio
async def test_a_full_hop_whose_names_make_room_nodes_or_fewer_is_read_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fails when the hop's cut counts the names the statement returned: h1 and h2 are
    # hidden, so the first read (cap 3) holds one node, and only a second read with twice
    # the cap says whether a third node exists.
    async def hide_h(identity: Any, names: Any, **_kw: Any) -> frozenset[str]:
        return frozenset(n for n in names if n.startswith("h"))

    monkeypatch.setattr(identity_app, "hidden_among", hide_h)
    edges = [("h1", 9), ("h2", 8), ("a", 7), ("b", 6)]
    for extra, truncated in (([], False), ([("c", 5)], True)):
        facts_handlers.reset_traverse_cache()
        ch = ClosureCH({"s": edges + extra})
        out = await _closure(monkeypatch, ch, seed_entity="s", max_nodes=2)
        assert [n.entity for n in out.nodes] == ["a", "b"] and out.truncated is truncated
        assert [h["cap"] for h in ch.hops()][:2] == [3, 6]


@pytest.mark.asyncio
async def test_only_a_full_chunk_whose_names_make_room_nodes_or_fewer_is_read_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fails when the hop decides on the names of every chunk at once: chunk A's first read
    # holds one node (h1 and h2 are hidden) and cuts a2, chunk B adds b1 and b2, and the
    # three would end the hop with a and b1 kept in place of a and a2.
    async def hide_h(identity: Any, names: Any, **_kw: Any) -> frozenset[str]:
        return frozenset(n for n in names if n.startswith("h"))

    monkeypatch.setattr(identity_app, "hidden_among", hide_h)
    monkeypatch.setattr(facts_closure, "chunks", lambda names: ([n] for n in names))
    ch = ClosureCH(
        {
            "s": [("A", 2), ("B", 1)],
            "A": [("h1", 9), ("h2", 8), ("a", 7), ("a2", 6)],
            "B": [("b1", 5), ("b2", 4)],
        }
    )
    out = await _closure(monkeypatch, ch, seed_entity="s", max_nodes=4)
    assert [n.entity for n in out.nodes] == ["A", "B", "a", "a2"] and out.truncated
    # Hop 2 reads each chunk at cap 3 (room 2), then A alone at cap 6; B is not read again.
    assert [(h["frontier"], h["cap"]) for h in ch.hops()[1:]] == [
        (["A"], 3),
        (["B"], 3),
        (["A"], 6),
    ]


@pytest.mark.asyncio
async def test_under_the_support_test_each_chunk_is_one_statement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fails when a closure goes through the windowed support read, which keeps a
    # per-parent top-K and may read a hop twice.
    from server.memory.app import graph_support

    async def applies(org: str, namespace: str) -> bool:
        return True

    monkeypatch.setattr(graph_support, "applies", applies)
    ch = ClosureCH(GRAPH)
    await _closure(monkeypatch, ch, max_hops=2)
    reads = [sql for sql, p in ch.calls if "frontier" in p]
    assert len(reads) == 2
    assert all("loom.entity_triple_rows" in sql and "LIMIT 1 BY dst" in sql for sql in reads)


@pytest.mark.asyncio
async def test_the_walks_statements_carry_the_requests_tag_and_memory_facts_closure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fails when a statement of the walk goes out under the request's tag alone, which the
    # query log cannot tell from a plain walk's, or under its own tag alone, which no
    # longer names the request; or when a read before or after the walk carries the
    # closure's tag. The identity's reads go through `ch`, so the names each statement
    # binds show which tag each read carries.
    identity_has_time(monkeypatch)
    ch = ClosureCH(GRAPH)
    with query_tag("facts.traverse r1"):
        await _closure(monkeypatch, ch)
        assert current_query_tag() == "facts.traverse r1"
    bound: dict[tuple[str, str], set[str]] = {}
    for (_, p), tag in zip(ch.calls, ch.tags, strict=True):
        if "frontier" in p:
            read, names = "hop", p["frontier"]
        elif "ents" in p:
            read, names = "communities", p["ents"]
        else:
            read, names = "identity", p.get("names", p.get("heads", ()))
        bound.setdefault((read, tag), set()).update(names)
    walk = "facts.traverse r1 memory.facts_closure"
    assert bound == {
        ("hop", walk): {"checkout", "cart", "ledger", "pricing", "tax"},
        # the identity rounds for the names the hops reach
        ("identity", walk): {"cart", "ledger", "pricing", "tax"},
        # the seed's identity rounds, before the walk
        ("identity", "facts.traverse r1"): {"checkout"},
        # the community read for the seed and every node, after the walk
        ("communities", "facts.traverse r1"): {"checkout", "cart", "ledger", "pricing", "tax"},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kw",
    [{"relations": []}, {"relations": ["depends_on", "calls"]}, {"labeled": True}],
)
async def test_a_closure_follows_exactly_one_relation(
    monkeypatch: pytest.MonkeyPatch, kw: dict[str, Any]
) -> None:
    ch = ClosureCH(GRAPH)
    with pytest.raises(ValidationError) as refused:
        await _closure(monkeypatch, ch, **kw)
    assert refused.value.extra["reason"] == "closure_needs_one_relation"
    assert "relations=[<name>]" in str(refused.value) and not ch.calls


def _index(*defs: RelationDef) -> RelationIndex:
    return RelationIndex(relations={d.name: d for d in defs}, spellings={})


@pytest.mark.asyncio
async def test_a_remembered_closure_is_refused_once_its_relation_is_unmarked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fails when the relation check runs after the memo lookup: the second call would
    # serve the closure remembered a moment before.
    ch = ClosureCH(GRAPH)
    assert (await _closure(monkeypatch, ch)).nodes
    _verbs(monkeypatch, RelationDef("depends_on"))
    with pytest.raises(ValidationError) as refused:
        await _closure(monkeypatch, ch)
    assert refused.value.extra["reason"] == "relation_not_transitive"


@pytest.mark.asyncio
async def test_a_relation_not_marked_transitive_is_refused_before_the_seed_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def resolve(*_a: Any, **_kw: Any) -> None:
        raise AssertionError("the seed was read")

    _verbs(monkeypatch, RelationDef("calls"))
    monkeypatch.setattr(identity_app, "resolve", resolve)
    ch = ClosureCH(GRAPH)
    with pytest.raises(ValidationError) as refused:
        await _closure(monkeypatch, ch, relations=["Calls"])
    assert refused.value.extra["reason"] == "relation_not_transitive"
    assert refused.value.extra["relation"] == "calls"
    assert str(refused.value) == (
        "relation calls is not marked transitive in namespace 'n'; an admin marks it with "
        "`loom ontology set calls --kind relation_verb --transitive --namespace n --apply` "
        "(namespace.register_ontology transitive=true)"
    )
    assert not ch.calls


def test_each_cause_of_a_refusal_names_its_command_for_the_namespace() -> None:
    # Fails when a command reads the shell's default namespace, or a name the shell would
    # split is not quoted.
    ns = "team a"
    accepted = _index(RelationDef("calls"))
    text, name = not_transitive_text("call", "calls", accepted, ns)
    assert name == "calls"
    assert "--transitive --namespace 'team a' --apply`" in text

    retired = _index(RelationDef("calls", status="tombstoned"))
    text, name = not_transitive_text("call", "calls", retired, ns)
    assert name == "calls" and text == (
        "relation calls is retired in namespace 'team a'; an admin restores it with "
        "`loom ontology restore calls --kind relation_verb --namespace 'team a' --apply`, "
        "then marks it with "
        "`loom ontology set calls --kind relation_verb --transitive --namespace 'team a' "
        "--apply`"
    )
    retired = _index(RelationDef("calls", status="tombstoned", transitive=True))
    text, _ = not_transitive_text("call", "calls", retired, ns)
    assert text.endswith("--namespace 'team a' --apply`") and "then marks" not in text

    # Fails when a pending relation is called missing: the step is to accept it.
    for transitive in (False, True):
        pending = _index(RelationDef("calls", status="pending", transitive=transitive))
        text, name = not_transitive_text("call", "calls", pending, ns)
        assert name == "calls" and text == (
            "relation calls is pending in namespace 'team a'; an admin accepts and marks it "
            "with `loom ontology set calls --kind relation_verb --status accepted "
            "--transitive --namespace 'team a' --apply` "
            "(namespace.register_ontology status=accepted transitive=true)"
        )
    both = _index(RelationDef("calls", status="pending"), RelationDef("call", status="tombstoned"))
    assert not_transitive_text("call", "calls", both, ns)[0].startswith("relation calls is pending")

    text, name = not_transitive_text("call", "calls", _index(), ns)
    assert name == "calls" and text == (
        "no relation calls in namespace 'team a'; its relations are listed by "
        "`loom ontology list --kind relation_verb --namespace 'team a'`"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("defs", "sent"),
    [
        ((RelationDef("calls"),), "calls"),
        ((RelationDef("calls", status="pending"),), "calls"),
        ((RelationDef("calls", status="tombstoned"),), "calls"),
        ((), "audits"),
        ((DEPENDS, RelationDef("depend_on")), "depends_on"),
        ((RelationDef("precedes", inverse="preceded", transitive=True),), "precedes"),
        ((OWNS,), "owns"),
    ],
)
async def test_each_closure_refusal_quotes_the_namespace_it_names(
    monkeypatch: pytest.MonkeyPatch, defs: tuple[RelationDef, ...], sent: str
) -> None:
    # Fails when a refusal writes the namespace bare: a name the request sent stands
    # whole between quotes with its escapes (`quoted_name`), so a quote mark or a
    # character that renders as nothing reads as the caller sent it.
    _verbs(monkeypatch, *defs)
    ns = "team's\u200bplan"
    with pytest.raises(ValidationError) as refused:
        await _closure(monkeypatch, ClosureCH(GRAPH), namespace=ns, relations=[sent])
    assert refused.value.extra["reason"] == "relation_not_transitive"
    assert "in namespace 'team\\x27s\\u200bplan'" in str(refused.value)
    assert f"namespace {ns}" not in str(refused.value)
