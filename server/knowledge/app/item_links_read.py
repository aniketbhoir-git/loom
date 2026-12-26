"""An item's links as its reader may read them (docs/architecture/links.md#reading-links).

A links read takes the rows of `item_link_ends` at the address keys of each seed, a page
at a time in each key's order, under the one authority rule (`authority_terms`). It
keeps a row only when the reader reads the item that asserts it and the item at its
other end, which is resolved at read through aliases and document heads (`resolve`,
`visible`), and makes one logical link of the rows left (`collapse`, `merge_forms`). An
entity end resolves to its records once an answer's links are served, in one
`entity_read.resolve_links` call per answer, as the item of the node that lists its link
mentions it, and a node one record answers carries that record's live call, which no
read runs (`_with_entities`). Nothing counts a dropped row: no degree, remainder, cut
or cursor tells that an unreadable link exists. `knowledge.get` with `links` walks its
item's links, those of the items it names or those of the entity record it reads, hop
by hop (`read_links`, `read_item_links`), with `links.derived` adds the links its
namespace's derived rules compute from the item read (`links_derived`), fits the graph
to what the reply budget leaves (`answer_graph`, `Room`), and retains the proof of each
mirrored copy its answer serves, so access that ends before it is sent refuses it. A
search with `expand` reads those of every hit it serves at once, at depth 1 (`expand`).
"""

from __future__ import annotations

import dataclasses
import time
from collections import defaultdict
from collections.abc import (
    Callable,
    Collection,
    Container,
    Hashable,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from itertools import batched
from typing import TYPE_CHECKING, Any, Final, Literal

from server.auth.context import current_auth
from server.auth.fanout import namespaces_to_search
from server.auth.gateway import is_end_user
from server.code.domain import units
from server.core import ch_params, cursor_envelope, cursors, label_scope, naming, request_work
from server.core.background import bounded_gather
from server.core.ch import plain_reads, query_step_tag, query_tag
from server.core.datetimes import as_aware_utc, to_whole_ms, utc_now
from server.core.errors import CursorInvalidError, ReplyBudgetTooSmallError, ValidationError
from server.core.instances import fleet_at_cached
from server.core.label_scope import LabelScope
from server.core.read_envelope import (
    Applied,
    BudgetCutReason,
    NextCall,
    ReplyBudget,
    current_budget,
)
from server.identity.app.namespace_ontology import load_relations
from server.identity.domain import relations
from server.identity.domain.relations import RelationIndex
from server.knowledge.api.models_knowledge import KnowledgeGetInput, KnowledgeGetOutput
from server.knowledge.api.models_links import (
    EntityLive,
    EntityResolution,
    ExpandLinks,
    Graph,
    GraphCut,
    GraphEdge,
    GraphNode,
    LinkedItem,
    LinksRequest,
    NodeCut,
    NodeState,
)
from server.knowledge.app import findings, link_targets, source_access, source_publication
from server.knowledge.app.source_access import Admitted, ReadPlan
from server.knowledge.app.source_corpus import Proofs
from server.knowledge.domain.addresses import key, parse_entity, strip_mirror
from server.knowledge.domain.document_access import source_id
from server.knowledge.domain.entity_options import ENTITY_REFUSED
from server.knowledge.domain.item_links import (
    CHECKS,
    CURSOR_CHARS_MAX,
    LINEAGE_ASSERTER,
    LINK_STORE_MIGRATION,
    SEED_ORDER_MAX,
    WALK_START,
    AliasReason,
    AsserterClass,
    Authority,
    AuthorityTerms,
    CursorMode,
    EndRow,
    FrontierNode,
    LinkPosition,
    LogicalLink,
    RowPosition,
    WalkCursor,
    WalkLimits,
    WalkPoint,
    WalkStep,
    collapse,
    hub_order,
    merge_forms,
    node_name,
    plan_hop,
    position_of,
    render,
    take_steps,
    walk_digest,
)
from server.knowledge.domain.kinds import github_boards
from server.knowledge.domain.link_checks import Holder
from server.knowledge.domain.source_links import document_addresses
from server.knowledge.domain.sources import (
    SOURCE_ID_TAG_PREFIX,
    SOURCE_TAG_PREFIX,
    SYNC_WORKER_ACTOR,
    mirror_uri_suffix,
)
from server.knowledge.store import documents
from server.knowledge.store import item_links as store
from server.knowledge.store import sources as sources_store
from server.knowledge.store.documents import DocumentRow
from server.memory.app import entity_read
from server.memory.domain import prompt_fence
from server.memory.domain.entity_kinds import LiveCall
from server.memory.domain.provenance import fenced_class
from server.observability import metrics
from server.operations.reply_shape import REPLY_CHARS_WIRE_MAX
from server.settings import settings

if TYPE_CHECKING:
    from server.knowledge.app.links_derived import DerivedGraph

Address = tuple[str, str]  # (namespace, stored source_uri)
HeadRow = Mapping[str, Any]
LinkKey = tuple[str, int, int]  # a link at its end: (relation, direction code, other_key)
# The budget shapes of a `knowledge.get` of one document that reads links
# (OP_SHAPE_BUDGETS_P99_MS): at depth 1, and walked over more hops (`budget_shape`).
LINKS_SHAPE: Final = "links"
WALK_SHAPE: Final = "links_walk"
# What a head read of a links read selects beside the address, version and deletion: what
# a node shows, its writer, which decides whether its tags name a source (`_source_tags`),
# and the label columns `label_scope.admits` reads.
_HEAD_COLUMNS: Final = (
    "namespace",
    "title",
    "tags",
    "revision",
    "source_class",
    "actor",
    *label_scope.DEPENDENT_COLUMNS,
)
_HEAD_READS_AT_ONCE: Final = 4  # not a setting: the head reads one page runs at once
# not a setting: the copies one access-list check reads, as other callers of
# `ReadPlan.check` batch them
_CHECK_BATCH: Final = 64
# An alias wins over another of its key by its reason first: a move names the item now.
_ALIAS_ORDER: Final[Mapping[str, int]] = {
    AliasReason.MOVED: 0,
    AliasReason.LOOKUP_FORM: 1,
    AliasReason.EXTERNAL_KEY: 2,
}


# --- The reader's scope and the one authority rule -----------------------------------


class _Every(Enum):
    EVERY_EXTRACTOR = "every_extractor"


# Every `extractor:` asserter is served as a lead: the extractors' serving state could not
# be read, or holds more pairs than a statement binds.
EVERY_EXTRACTOR: Final = _Every.EVERY_EXTRACTOR


@dataclass(frozen=True, slots=True)
class StrongOnly:
    """Every `extractor:` asserter is served as a lead but these `(owner namespace,
    asserter)` pairs, the extractor versions whose audit lets them serve strong links."""

    pairs: frozenset[tuple[str, str]]


Downgraded = StrongOnly | Literal[_Every.EVERY_EXTRACTOR]


@dataclass(frozen=True)
class LinkScope:
    """What one reader's links read may read: the ordinary namespaces it reads, sorted
    (the fan-out past its cap left out and counted in `skipped`), the mirrored sources it
    is admitted to and their mirrors, its label scope, and the extractor versions whose
    rows it serves as leads."""

    org: str
    namespaces: tuple[str, ...]
    skipped: int
    plan: ReadPlan
    mirrors: tuple[str, ...]
    labels: LabelScope
    downgraded: Downgraded

    def owner_namespaces(self) -> list[str]:
        """The namespaces a link row may be asserted in for this reader to read it."""
        return _owner_namespaces(self.namespaces, self.mirrors, self.labels)

    def mirror_sources(self, mirror: str) -> list[str]:
        """The ids of the admitted sources whose copies `mirror` holds."""
        return sorted(sid for m, sid in self.plan.sources if m == mirror)


def _owner_namespaces(
    namespaces: Iterable[str], mirrors: Iterable[str], labels: LabelScope
) -> list[str]:
    return sorted({*namespaces, *mirrors, *labels.shadows})


async def scope_for(org: str, namespace: str, *, also: Iterable[str] = ()) -> LinkScope:
    """The scope of a links read addressed to `namespace`: it and the caller's fan-out,
    as a knowledge search reads them (an end user reads the namespace it names alone),
    with `also`, the namespaces of the items it starts from or a search served the
    caller, each authorized already."""
    split = await namespaces_to_search(
        org,
        namespace,
        "this" if is_end_user(current_auth()) else "all_mine",
        cap=settings.knowledge_search_max_namespaces,
        kinds=settings.knowledge_search_fanout_kinds,
    )
    return await _scope_of(org, sorted({namespace, *split.read, *also}), len(split.skipped))


async def scope_over(org: str, namespaces: Iterable[str]) -> LinkScope:
    """The scope of a links read over exactly `namespaces`, each authorized already and
    with no fan-out: a tracker binding on Loom's store reads its own namespaces' links."""
    return await _scope_of(org, sorted(set(namespaces)), 0)


async def _scope_of(org: str, read: list[str], skipped: int) -> LinkScope:
    """The scope over `read` (sorted): the mirrored sources it is admitted to, their
    mirrors, its label scope and the extractor versions whose rows it may serve strong
    (`link_audits.downgrade_for` over its owner namespaces)."""
    # Imported here: the audit reads links through this module.
    from server.knowledge.app import link_audits

    plan = await source_access.prepare(org, read)
    labels = await label_scope.scope(org, read)
    mirrors = tuple(sorted({mirror for mirror, _ in plan.sources}))
    downgraded = await link_audits.downgrade_for(org, _owner_namespaces(read, mirrors, labels))
    return LinkScope(org, tuple(read), skipped, plan, mirrors, labels, downgraded)


_EXTRACTOR: Final = "startsWith(asserter, 'extractor:')"


# A row under a decision relation's name or inverse is served only as decision lineage
# asserted it, and lineage stores the names alone: a row another writer stored under one,
# such as an older replica's or a namespace relation's that an earlier build registered
# under one, never is.
_RESERVED: Final = (
    "(relation NOT IN {reserved_relations:Array(String)} OR asserter = {lineage_asserter:String})"
)


def authority_terms(scope: LinkScope, authority: Literal["strong", "all"]) -> AuthorityTerms:
    """The one authority rule of every link read: with `strong` only rows stored strong
    and not downgraded, with `all` every row, a downgraded one served as a lead. A row is
    downgraded when its asserter is an extractor version the scope does not let serve
    strong links. Under both, a row under a decision relation's name or inverse is kept
    only when decision lineage asserted it. One of two fixed texts, every value bound."""
    params: dict[str, Any] = {
        "reserved_relations": sorted(relations.reserved_spellings()),
        "lineage_asserter": LINEAGE_ASSERTER,
    }
    if isinstance(scope.downgraded, StrongOnly):
        down = (
            f"({_EXTRACTOR} AND NOT ((namespace, asserter) IN "
            "{strong:Array(Tuple(String, String))}))"
        )
        params["strong"] = sorted(scope.downgraded.pairs)
    else:
        down = _EXTRACTOR
    served = f"if({down}, 'lead', toString(authority))"
    where = _RESERVED
    if authority == "strong":
        where += f" AND authority = 'strong' AND NOT ({down})"
    return AuthorityTerms(where, served, params)


# --- Seeds and the relations a read follows ------------------------------------------


@dataclass(frozen=True, slots=True)
class SeedRef:
    """An item a read starts from, or a node a walk expands: where it is stored, the
    address its node shows, the address keys it is linked by, its own first (none for an
    address no link can name), its title, the tags that name the source that wrote it
    (`_source_tags`) and its source class."""

    namespace: str
    source_uri: str
    address: str
    shown_namespace: str
    keys: tuple[int, ...]
    title: str = ""
    tags: tuple[str, ...] = ()
    source_class: str = ""

    @property
    def node_key(self) -> int:
        return self.keys[0]


def _keys(org: str, forms: Iterable[str]) -> dict[int, str]:
    """The address key of each of `forms` a link can name, in order, each key once."""
    out: dict[int, str] = {}
    for form in forms:
        try:
            out.setdefault(key(org, form), form)
        except ValueError:  # not an address a link can name
            continue
    return out


async def with_keys(org: str, refs: Sequence[SeedRef]) -> list[SeedRef]:
    """`refs`, each with the keys it is linked by: those of its address and of the stored
    forms of it, then those of the addresses its aliases name it by: the aliases it
    asserts whose canonical address is its stored one or, for a mirrored copy, its
    `address` without the suffix. One alias read serves every item a form field holds; an
    item at an address no link can name keeps no key."""
    own = [_keys(org, (r.address, *document_addresses(r.address))) for r in refs]
    names: dict[Address, set[str]] = {}
    for r, keys in zip(refs, own, strict=True):
        if keys:
            names.setdefault(_at(r), set()).update((r.source_uri, r.address))
    aliases = await store.owned_alias_addresses(
        org, {at: sorted(named) for at, named in names.items()}
    )
    return [
        replace(r, keys=tuple(dict.fromkeys([*keys, *_keys(org, aliases.get(_at(r), ()))])))
        if keys
        else r
        for r, keys in zip(refs, own, strict=True)
    ]


def _at(ref: SeedRef) -> Address:
    return (ref.namespace, ref.source_uri)


def stored_pairs(
    ix: RelationIndex,
    names: Sequence[str] | None,
    direction: Literal["out", "in", "both"],
    *,
    field: str = "links.relations",
) -> list[tuple[str, str]]:
    """The stored `(relation, direction)` pairs the requested relation spellings read in
    `direction`: an inverse spelling reads its relation the other way. [] for every
    relation. A name the namespace does not register is refused, naming the request
    `field` that sent it."""
    if names is None:
        return []
    flip = {"out": "in", "in": "out"}
    wanted = ("out", "in") if direction == "both" else (direction,)
    pairs: set[tuple[str, str]] = set()
    for name in names:
        hit = ix.spellings.get(relations.fold(name))
        if hit is None:
            raise ValidationError(
                f"{field}: " + relations.unknown_text(name, ix),
                reason="relation_unknown",
                field=field,
            )
        stored, inverse = hit
        pairs |= {(stored, flip[d] if inverse else d) for d in wanted}
    return sorted(pairs)


def _seed_candidates(scope: LinkScope, item: Address) -> list[Address]:
    """Where an item a call names may be stored: its namespace's own document, then the
    copy each admitted source registered in that namespace holds."""
    namespace, uri = item
    copies = [
        (mirror, uri + mirror_uri_suffix(sid))
        for (mirror, sid), registered in sorted(scope.plan.sources.items())
        if registered == namespace
    ]
    return [item, *copies]


async def seed_refs(
    scope: LinkScope, items: Sequence[Address]
) -> tuple[list[SeedRef], tuple[Admitted, ...]]:
    """The seeds of the items `(namespace, source_uri)` of `items` that the reader may
    read live, in the order named: the namespace's own document, else a mirrored copy of
    a source registered there that the scope admits; and the admission of each copy, the
    proof an answer that lists it retains. An item missing, deleted or unreadable is
    absent. One node, one seed: of the items at one address, or at one address key
    (spellings that differ by a web fragment or the case of a host), the first named."""
    candidates = {item: _seed_candidates(scope, item) for item in dict.fromkeys(items)}
    heads = await head_rows(scope.org, {a for found in candidates.values() for a in found})
    seen = await visible(scope.org, scope, heads.values())
    found: dict[str, SeedRef] = {}  # by the address its node shows
    for item, where in candidates.items():
        if (at := next((a for a in where if a in seen), None)) is None:
            continue
        head = heads[at]
        tags = tuple(head.get("tags") or ())
        address = strip_mirror(at[1], tags)
        found.setdefault(
            address,
            SeedRef(
                namespace=at[0],
                source_uri=at[1],
                address=address,
                shown_namespace=item[0],
                keys=(),
                title=str(head.get("title") or ""),
                tags=_source_tags(tags, str(head.get("actor") or "")),
                source_class=fenced_class(str(head.get("source_class") or "")),
            ),
        )
    seeds: dict[int | str, SeedRef] = {}
    for ref in await with_keys(scope.org, list(found.values())):
        seeds.setdefault(ref.node_key if ref.keys else ref.address, ref)
    proofs = (seen[_at(ref)] for ref in seeds.values())
    return list(seeds.values()), tuple(p for p in proofs if p is not None)


async def _row_seed(org: str, row: DocumentRow, namespace: str) -> SeedRef:
    """The seed of `row`, the live item a read addressed to `namespace` served, by the
    address its node shows (a mirrored copy's without its suffix)."""
    address = strip_mirror(row.source_uri, row.tags)
    ref = SeedRef(
        namespace=row.namespace,
        source_uri=row.source_uri,
        address=address,
        shown_namespace=namespace,
        keys=(),
        title=row.title,
        tags=_source_tags(row.tags, row.actor),
        source_class=fenced_class(row.source_class),
    )
    (keyed,) = await with_keys(org, [ref])
    return keyed


def entity_seed(address: str, namespace: str, shown_namespace: str) -> SeedRef:
    """The seed of the entity record at `address`, held in `namespace`, that a read
    addressed to `shown_namespace` read: linked by its address and the aliases the
    record owns (`with_keys`), as an item is, and listed as an entity end is
    (`_seed_node`)."""
    return SeedRef(namespace, address, address, shown_namespace, ())


# --- Resolving the other ends ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EndRef:
    """A link's other end as stored, by its address key, with the items whose rows assert
    that link, by namespace and address: its item is looked for by its own address in
    the namespace of each of them the reader may read, in that order, then in the
    seed's."""

    key: int
    address: str
    owners: tuple[Address, ...]
    seed_namespace: str

    def namespaces(self, readable: Container[Address] | None = None) -> list[str]:
        """The namespace of each owner (each one in `readable`, when given), then the
        seed's, each once."""
        owned = [ns for ns, uri in self.owners if readable is None or (ns, uri) in readable]
        return list(dict.fromkeys([*owned, self.seed_namespace]))


@dataclass(frozen=True, slots=True)
class Resolved:
    """What a link's other end names now. `namespace` and `source_uri` are where it is
    stored, a mirror's name and a copy's suffix kept; `address` and `shown_namespace` are
    what its node shows. `copies` are the plan's admissions of the mirrored copies it
    rests on, the proof an answer that serves it retains: the copy found, the copy whose
    alias named it, and those of the end it stands in for (`_one_item_per_address`)."""

    address: str
    namespace: str
    shown_namespace: str
    source_uri: str
    state: NodeState
    title: str = ""
    # the tags that name the source that wrote it (`_source_tags`)
    tags: tuple[str, ...] = ()
    # an entity's kind; '' for an item, whose kind its served node reads (`_kinds`)
    kind: str = ""
    revision: int = 0
    source_class: str = ""
    moved_from: str | None = None
    copies: tuple[Admitted, ...] = ()
    # true when it stands in for another item at the same address, the one the link's
    # own end found, whose revision the link's `revision` attribute names
    stands_in: bool = False


def _alias_rank(r: Mapping[str, Any]) -> tuple[Any, ...]:
    """An alias's place among those of its key: a move, then a lookup form, then an
    external key; then the newest; then the first by namespace, address and asserting
    item, the whole key of its row, so the order its rows arrive in never decides."""
    return (
        _ALIAS_ORDER.get(str(r["reason"]), 3),
        -as_aware_utc(r["asserted_at"]).timestamp(),
        r["namespace"],
        r["canonical_address"],
        r["owner_uri"],
    )


def _alias_owner(r: Mapping[str, Any]) -> Address | None:
    """The item that asserts the alias `r`; None for a source's own mapping."""
    return (str(r["namespace"]), str(r["owner_uri"])) if r["owner_uri"] else None


def _copies(scope: LinkScope, namespace: str, uri: str) -> list[str]:
    """`uri` as `namespace` stores it: in a mirror, the copy of each admitted source."""
    if namespace not in scope.mirrors:
        return [uri]
    suffixes = [mirror_uri_suffix(sid) for sid in scope.mirror_sources(namespace)]
    if any(uri.endswith(s) for s in suffixes):
        return [uri]
    return [uri + s for s in suffixes]


def _named(scope: LinkScope, alias: Mapping[str, Any]) -> list[Address]:
    """Where `alias` names its item: its canonical address in its namespace."""
    ns = str(alias["namespace"])
    return [(ns, uri) for uri in _copies(scope, ns, str(alias["canonical_address"]))]


def _forms(
    scope: LinkScope, end: EndRef, readable: Container[Address] | None = None
) -> list[Address]:
    """Where `end`'s item may be stored by its own address: each stored form of it in the
    namespace of each item asserting it (each `readable` one, when given), then in the
    seed's."""
    forms = document_addresses(end.address) or [end.address]
    return [
        (ns, uri)
        for ns in end.namespaces(readable)
        for form in forms
        for uri in _copies(scope, ns, form)
    ]


async def head_rows(org: str, wanted: Iterable[Address]) -> dict[Address, HeadRow]:
    """The newest head of each of `wanted`, deleted ones too: a read per namespace and per
    form field's worth of its addresses, `_HEAD_READS_AT_ONCE` at a time."""
    reads = [
        (ns, part)
        for ns, uris in link_targets.by_namespace(wanted).items()
        for part in ch_params.chunks(uris)
    ]
    got = await bounded_gather(
        _HEAD_READS_AT_ONCE,
        (documents.head_columns(org, ns, part, _HEAD_COLUMNS, deleted=True) for ns, part in reads),
    )
    return {
        (ns, uri): row
        for (ns, _), rows in zip(reads, got, strict=True)
        for uri, row in rows.items()
    }


def _live(row: HeadRow) -> bool:
    return row.get("superseded_at") is None


def _address(row: HeadRow) -> Address:
    return (str(row["namespace"]), str(row["source_uri"]))


async def visible(
    org: str, scope: LinkScope, owners: Iterable[HeadRow], ends: Iterable[HeadRow] = ()
) -> dict[Address, Admitted | None]:
    """The head rows the reader may read, by `(namespace, source_uri)`: a live owner, a
    live end, or a deleted end in an ordinary namespace it reads. An ordinary row needs
    the caller's reach (`link_targets.readable`) and its label scope's admission, and
    maps to None; a mirrored copy needs the plan's check of its access list, which admits
    nothing when the plan could not be read, and maps to its admission, the proof an
    answer that serves the copy retains. A deleted copy is never read."""
    rows = [r for r in owners if _live(r)] + [
        r for r in ends if _live(r) or r["namespace"] not in scope.mirrors
    ]
    ordinary = [r for r in rows if r["namespace"] not in scope.mirrors]
    copies = [_address(r) for r in rows if r["namespace"] in scope.mirrors]
    out: dict[Address, Admitted | None] = {}
    if ordinary:
        reach = await link_targets.readable(org, {_address(r) for r in ordinary})
        out |= {
            _address(r): None
            for r in ordinary
            if _address(r) in reach and label_scope.admits(r, scope.labels)
        }
    for part in batched(copies, _CHECK_BATCH):
        candidates = [{"namespace": ns, "source_uri": uri} for ns, uri in part]
        admitted = await scope.plan.check(candidates)
        out |= {(a.candidate["namespace"], a.candidate["source_uri"]): a for a in admitted}
    return out


def _shown(scope: LinkScope, namespace: str, uri: str, tags: Sequence[str]) -> str:
    """The namespace a node shows: a copy's registration, never its mirror; a row's
    target, never its shadow."""
    if namespace in scope.mirrors:
        return scope.plan.sources.get((namespace, source_id(uri, tags)), "")
    return label_scope.present(namespace)


def shown_item(scope: LinkScope, head: HeadRow) -> tuple[str, str]:
    """The namespace and address a reply names for an item `visible` admitted, from its
    head row, as a links read names a node: a copy's registration and its address
    without the mirror's suffix."""
    uri, tags = str(head["source_uri"]), list(head.get("tags") or ())
    return _shown(scope, str(head["namespace"]), uri, tags), strip_mirror(uri, tags)


def _source_tags(tags: Sequence[str], actor: str) -> tuple[str, ...]:
    """The tags of an item, written by `actor`, that name the source that wrote it: a
    mirrored copy's `source-id:` tag (`source_id` holds it only where its address agrees),
    and a `source:<name>` tag the sync worker wrote. A caller tags its own documents
    freely, and such a document is never a source's."""
    synced = actor == SYNC_WORKER_ACTOR
    return tuple(
        t
        for t in tags
        if t.startswith(SOURCE_ID_TAG_PREFIX) or (synced and t.startswith(SOURCE_TAG_PREFIX))
    )


async def _kinds(org: str, tags: Mapping[Address, Sequence[str]]) -> dict[Address, str]:
    """The kind of the source that wrote each item of `tags`, by the tags that name it
    (`_source_tags`): `document` for one no source wrote. One read, none when no source
    wrote any."""
    names = {
        (ns, t.removeprefix(SOURCE_TAG_PREFIX))
        for (ns, _), ts in tags.items()
        for t in ts
        if t.startswith(SOURCE_TAG_PREFIX)
    }
    ids = {
        t.removeprefix(SOURCE_ID_TAG_PREFIX)
        for ts in tags.values()
        for t in ts
        if t.startswith(SOURCE_ID_TAG_PREFIX)
    }
    by_name: dict[tuple[str, str], str] = {}
    by_id: dict[str, str] = {}
    for ns, name, sid, kind in await sources_store.source_kinds(org, sorted(names), sorted(ids)):
        by_name[(ns, name)], by_id[sid] = kind, kind
    out: dict[Address, str] = {}
    for (ns, uri), ts in tags.items():
        sid = source_id(uri, ts)
        name = next(
            (t.removeprefix(SOURCE_TAG_PREFIX) for t in ts if t.startswith(SOURCE_TAG_PREFIX)), ""
        )
        out[(ns, uri)] = (by_id.get(sid) if sid else by_name.get((ns, name))) or "document"
    return out


async def resolve[K: Hashable](
    scope: LinkScope,
    ends: Mapping[K, EndRef],
    owners: Collection[Address] = (),
    *,
    readable: Collection[Address] = (),
) -> tuple[dict[K, Resolved], dict[Address, Admitted | None]]:
    """What each of `ends` names now, and which of `owners` the reader may read, each with
    its admission when it is a mirrored copy (`visible`), in the same head reads. An
    entity is `unresolved` until the answer that serves its link resolves it
    (`_with_entities`), and so is a board (`github_boards.board_at`), of kind `board`,
    which no item stands for. An item is found through its alias, then by its stored forms
    in the namespace of each item asserting its link that the reader may read (one of
    `readable`, or of `owners` once checked) and in the seed's, the first live head the
    reader may read winning, else a deleted one (`gone`); an end no readable head answers
    is absent, as one that names nothing. So an item the reader cannot read never decides
    where an end is found. An alias counts only when the reader may read the item that
    asserts it (a mirror holds no mapping of a source's own, whose access list could be
    checked)."""
    org = scope.org
    out: dict[K, Resolved] = {}
    items: dict[K, EndRef] = {}
    owners = set(owners)
    # A record's own label columns are not read: a namespace whose rows the reader's label
    # scope may leave out shows none of its records.
    record_namespaces = [ns for ns in scope.namespaces if not scope.labels.leaves_out(ns)]
    records = await findings.resolve_records(
        org, record_namespaces, [*(e.address for e in ends.values()), *(u for _, u in owners)]
    )
    for k, end in ends.items():
        if (entity := parse_entity(end.address)) is not None:
            out[k] = Resolved(end.address, "", "", "", "unresolved", kind=entity.kind)
        elif github_boards.board_at(end.address) is not None:
            out[k] = Resolved(end.address, "", "", "", "unresolved", kind=github_boards.NODE_KIND)
        elif end.address in records:
            if (node := records[end.address]) is not None:
                out[k] = _finding_end(end.address, node)
        else:
            items[k] = end
    # A finding's links are owned by its record: readable where the record is.
    record_owners: dict[Address, Admitted | None] = {
        (ns, uri): None
        for ns, uri in owners
        if uri in records and (node := records[uri]) is not None and node.namespace == ns
    }
    owners = {(ns, uri) for ns, uri in owners if uri not in records}
    if not items and not owners:
        return out, record_owners
    aliases: dict[int, list[Mapping[str, Any]]] = {}
    keys = sorted({end.key for end in items.values()})
    for r in await store.alias_rows(org, keys, scope.owner_namespaces()):
        if r["owner_uri"] or r["namespace"] not in scope.mirrors:
            aliases.setdefault(int(r["alias_key"]), []).append(r)
    wanted = {*owners}
    for end in items.values():
        wanted.update(_forms(scope, end))
    for of_key in aliases.values():
        for alias in of_key:
            wanted.update(_named(scope, alias))
            if (owner := _alias_owner(alias)) is not None:
                wanted.add(owner)
    heads = await head_rows(org, wanted)
    seen = await visible(org, scope, (), heads.values())
    live = {a for a in seen if _live(heads[a])}
    asserting = {*readable, *record_owners, *(a for a in owners if a in live)}
    # Each key's alias: its first by rank whose asserter the reader may read.
    alias_of = {
        k: min(counted, key=_alias_rank)
        for k, of_key in aliases.items()
        if (counted := [a for a in of_key if (o := _alias_owner(a)) is None or o in live])
    }
    for k, end in items.items():
        if (hit := _found(scope, end, alias_of.get(end.key), heads, seen, asserting)) is not None:
            out[k] = hit
    return out, record_owners | {a: seen[a] for a in owners if a in live}


def _finding_end(address: str, node: findings.RecordNode) -> Resolved:
    """A finding's record as a link end: live, titled with its own text, of its class."""
    return Resolved(
        address,
        node.namespace,
        node.namespace,
        address,
        "live",
        node.title,
        kind="record",
        source_class=node.source_class,
    )


def _found(
    scope: LinkScope,
    end: EndRef,
    alias: Mapping[str, Any] | None,
    heads: Mapping[Address, HeadRow],
    seen: Mapping[Address, Admitted | None],
    asserting: Container[Address],
) -> Resolved | None:
    """What `end` names: the first live head the reader may read (one in `seen`) where
    `alias` names its item, then by its stored forms in the namespace of each of its
    `asserting` items and in the seed's, else a deleted one; None when none answers. A
    move names the end's own address in `moved_from` only when its item is the one found,
    and the copy whose alias named the item found is one the item rests on."""
    named = _named(scope, alias) if alias is not None else []
    candidates = dict.fromkeys([*named, *_forms(scope, end, asserting)])
    rows = [heads[a] for a in candidates if a in seen]
    pick = next((r for r in rows if _live(r)), None) or next(iter(rows), None)
    if pick is None:
        return None
    (ns, uri), tags = _address(pick), tuple(pick.get("tags") or ())
    moved, copies = False, [seen[(ns, uri)]]
    if alias is not None and (ns, uri) in named:  # the alias named the item found
        moved = str(alias["reason"]) == AliasReason.MOVED
        if (owner := _alias_owner(alias)) is not None:
            copies.append(seen[owner])
    return Resolved(
        address=strip_mirror(uri, tags),
        namespace=ns,
        shown_namespace=_shown(scope, ns, uri, tags),
        source_uri=uri,
        state="live" if _live(pick) else "gone",
        title=str(pick.get("title") or ""),
        tags=_source_tags(tags, str(pick.get("actor") or "")),
        revision=int(pick.get("revision") or 0),
        source_class=fenced_class(str(pick.get("source_class") or "")),
        moved_from=end.address if moved else None,
        copies=tuple(c for c in copies if c is not None),
    )


@dataclass(frozen=True, slots=True)
class TargetEnd:
    """A link target the link target check looks for: the link's namespace, its
    canonical `to_address` and that address's key."""

    namespace: str
    address: str
    key: int


async def resolve_keys(org: str, ends: Sequence[TargetEnd]) -> dict[int, tuple[Holder, ...]]:
    """Who holds each target, by address key, with no reach filter: only the link target
    check calls it, and its answer never reaches a caller. An item is held where a live
    alias of its key names a live head, or where a stored form of its address has a live
    head in the link's own namespace; an entity where a live record answers it
    (`entity_read.holders`), an alias to an entity address included. A namespace with a
    reserved name holds it as a mirror. A key nothing holds is absent. One alias read,
    one head read per namespace and one entity read, each per form field's worth."""
    items = {e.key: e for e in ends if parse_entity(e.address) is None}
    entities: dict[str, set[int]] = defaultdict(set)
    for e in ends:
        if e.key not in items:
            entities[e.address].add(e.key)
    candidates: dict[Address, set[int]] = defaultdict(set)
    for e in items.values():
        for form in document_addresses(e.address) or [e.address]:
            candidates[(e.namespace, form)].add(e.key)
    for k, ns, address in await store.alias_targets(org, sorted(items)):
        if parse_entity(address) is not None:
            entities[address].add(k)
        else:
            candidates[(ns, address)].add(k)
    found: dict[int, set[Holder]] = defaultdict(set)
    for ns, uri in await link_targets.document_heads(org, candidates):
        for k in candidates[(ns, uri)]:
            found[k].add(Holder(ns, naming.is_reserved_name(ns)))
    if entities:
        for address, namespaces in (await entity_read.holders(org, entities)).items():
            for k in entities[address]:
                found[k].update(Holder(ns, naming.is_reserved_name(ns)) for ns in namespaces)
    return {k: tuple(sorted(hs, key=lambda h: h.namespace)) for k, hs in found.items()}


Derivation = store.Derivation


async def derivations(org: str, namespace: str, prefix: str) -> dict[str, Derivation]:
    """The derivation record of each owner of `namespace` whose address starts with
    `prefix`, by address: a writer that owns its own owners (`code:closing/`) reads its
    records back to find the owners it has not derived. ValueError for an empty prefix,
    which would read every writer's."""
    with query_step_tag("knowledge.links.derivations"):
        return await store.derivations_by_prefix(org, namespace, prefix)


async def derivation_totals(
    org: str, namespace: str, prefix: str, digests: Collection[str]
) -> tuple[int, int]:
    """`derivations`, counted: how many of the owners under `prefix` hold a record under
    one of `digests`, and the sum of those records' revisions. A writer that knows how
    many owners it should hold, at which revisions, tells from it whether any is behind
    without reading each record."""
    with query_step_tag("knowledge.links.derivations"):
        return await store.derivation_totals(org, namespace, prefix, digests)


# --- The paged end read ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NodeLinks:
    """A seed's links one `node_links` call gathered, in served order past its `after`."""

    links: list[LogicalLink]
    # the visible logical links counted from the node's first; None past a key-order
    # position, where the count starts at that position
    degree: int | None
    # true: the read stopped before the rows ended
    degree_bounded: bool
    # where a key-order tail starts: the last link held, in key order; None when the
    # rows ended
    last_key: LinkKey | None
    # what each link's other end names, by the link (`LogicalLink.link`): one item per
    # address (`_one_item_per_address`); empty for a read of stored ends
    resolved: Mapping[LinkKey, Resolved]
    # the items asserting the links of every seed of the call the reader may read, each
    # mirrored copy with its admission (`visible`)
    owners: Mapping[Address, Admitted | None]
    # the admissions of the mirrored copies the node itself rests on, which each link
    # served from it keeps, so a page that replays the walk past the link that reached
    # the node still holds them: for a node a walk reached, those of the end that
    # reached it (`Resolved.copies`, set by `_Walk.look_ahead`); none for an item read,
    # whose proofs the walk keeps
    copies: tuple[Admitted, ...] = ()


@dataclass(eq=False)
class _Read:
    """One seed's read in progress (`node_links`): the keys it reads, those not yet
    ended, where each next page starts, the rows of links a page left partial, the links
    gathered and what each one's other end names."""

    seed: SeedRef
    unended: list[int]
    pos: dict[int, LinkPosition | RowPosition] = field(default_factory=dict)
    carried: list[EndRow] = field(default_factory=list)
    links: list[LogicalLink] = field(default_factory=list)
    resolved: dict[LinkKey, Resolved] = field(default_factory=dict)

    def nodes(self, link: LogicalLink) -> tuple[str, str]:
        return self.seed.address, self.resolved[link.link].address

    def page(self, got: Mapping[int, list[EndRow]], per_end: int) -> list[EndRow]:
        """Take one page's rows of this read's keys (`got`) and return its rows of whole
        links. A key whose page is full reads on past the furthest row of it, whatever
        order the statements' arms sent their rows in. A link is whole once every key not
        yet ended has read past it; a link the page leaves partial carries into the next."""
        rows = [*self.carried, *(r for k in self.unended for r in got.get(k, ()))]
        self.unended = [k for k in self.unended if len(got.get(k, ())) >= per_end]
        for k in self.unended:
            self.pos[k] = max(
                RowPosition(*r.link, r.namespace, r.owner_uri, r.asserter) for r in got[k]
            )
        bound = min((self.pos[k].link for k in self.unended), default=None)
        if bound is None:
            self.carried = []
            return rows
        self.carried = [r for r in rows if r.link >= bound]
        return [r for r in rows if r.link < bound]


async def node_links(
    scope: LinkScope,
    seeds: Sequence[SeedRef],
    pairs: Sequence[tuple[str, str]],
    terms: AuthorityTerms,
    want: int,
    *,
    hub_degree: int,
    skip: Sequence[str],
    direction: Literal["out", "in", "both"] = "both",
    after: LinkPosition | None = None,
    at: datetime | None = None,
    valid_at: datetime | None = None,
    ends: Literal["resolved", "stored"] = "resolved",
) -> dict[SeedRef, NodeLinks]:
    """Each seed's visible logical links: pages of `max(want, hub_degree) + 1` rows per key
    (`hub_degree` as the read's `WalkLimits` holds it), each past the furthest row the
    key's page before returned, until the seed holds more than `want` whole links, of
    which it keeps the first `want + 1` in key order, or its keys end. Each page reads
    the keys of every seed still reading in one `end_rows` call, a key for the first
    seed that holds it, and resolves their whole links in one `resolve`. A link's rows
    are checked once it is whole (`_Read.page`), every row of it at hand, its other end
    resolved from the items asserting it alone, so no link is served or dropped by the
    size of a page. An address names one item: among a seed's links kept, the first live
    one a link toward it finds in key order, else the first deleted one
    (`_one_item_per_address`). From the start, or after a position in the sorted block
    (rank 0 or 1), the links come in `hub_order` with each position up to `after`
    dropped; after a rank-2 position they come in key order past it. With `at`, the rows
    live then, with `valid_at` the links that hold then (`store.end_rows`).
    `ends="stored"` keeps the owner check, the authority rule and `collapse`, resolves no
    other end and leaves checking it to the caller: each link's `other_address` is its
    end as stored, and `resolved` is empty. No row stored under a relation `skip` names
    is read: every caller passes the derived rules' names of the registry its relations
    resolve in (`RelationIndex.derived_names`), whose links are computed at read."""
    stored = ends == "stored"
    per_end = max(want, hub_degree) + 1
    owner_namespaces = scope.owner_namespaces()
    seed_of = {k: s for s in reversed(seeds) for k in s.keys}
    reads = [_Read(s, [k for k in s.keys if seed_of[k] is s]) for s in seeds]
    if after is not None and after.rank == 2:
        for read in reads:
            read.pos = dict.fromkeys(read.unended, after)
    # The seeds were read, so their own rows need no check; a caller that serves one keeps
    # its proof.
    readable: dict[Address, Admitted | None] = {_at(s): None for s in seeds}
    checked = set(readable)
    pending = reads
    while pending:
        rows = await store.end_rows(
            scope.org,
            [k for read in pending for k in read.unended],
            owner_namespaces,
            pairs=pairs,
            direction=direction,
            terms=terms,
            after={k: p for read in pending for k, p in read.pos.items() if k in read.unended},
            per_end=per_end,
            at=at,
            valid_at=valid_at,
            skip=skip,
        )
        got: dict[int, list[EndRow]] = {}
        for r in rows:
            got.setdefault(r.end_key, []).append(r)
        whole = [read.page(got, per_end) for read in pending]
        others = (
            {}
            if stored
            else {
                (i, link): end
                for i, (read, mine) in enumerate(zip(pending, whole, strict=True))
                for link, end in _ends(mine, read.seed).items()
            }
        )
        owners = {(r.namespace, r.owner_uri) for mine in whole for r in mine} - checked
        found, seen = await resolve(scope, others, owners, readable=readable)
        checked |= owners
        readable |= seen
        for i, (read, mine) in enumerate(zip(pending, whole, strict=True)):
            kept = [
                r
                for r in mine
                if (r.namespace, r.owner_uri) in readable and (stored or (i, r.link) in found)
            ]
            if stored:
                read.links += collapse(kept)
                continue
            read.resolved |= {r.link: found[(i, r.link)] for r in kept}
            read.links = merge_forms([*read.links, *collapse(kept)], read.nodes)
        pending = [read for read in pending if read.unended and len(read.links) <= want]
    return {
        read.seed: _served(read.links, bool(read.unended), want, after, read.resolved, readable)
        for read in reads
    }


def _ends(rows: Iterable[EndRow], seed: SeedRef) -> dict[LinkKey, EndRef]:
    """The other end of each link of `rows` that does not name the seed, with the items
    whose rows assert that link by namespace and address, as one key's rows hold them. A
    link's rows are all at hand once it is whole, so its end is looked for in the same
    namespaces in the same order whatever shares its page, and whichever key or
    statement its rows came from first."""
    own = frozenset(seed.keys)
    owners: dict[LinkKey, set[Address]] = {}
    addresses: dict[LinkKey, str] = {}
    for r in rows:
        if r.other_key not in own:
            owners.setdefault(r.link, set()).add((r.namespace, r.owner_uri))
            addresses.setdefault(r.link, r.other_address)
    return {
        link: EndRef(link[2], addresses[link], tuple(sorted(o)), seed.namespace)
        for link, o in owners.items()
    }


def _one_item_per_address(
    found: Mapping[LinkKey, Resolved], through: LinkKey | None
) -> dict[LinkKey, Resolved]:
    """What each link of `found` up to `through` (every one, when None) names. An edge
    names its ends by address alone, so an address names one item in a read: the first
    live item a link toward it found in key order, else the first deleted one. Every
    other link toward that address names that item too, its own proofs kept beside the
    item's; when its own end found another item there, what it names stands in for that
    one (`Resolved.stands_in`)."""
    held = sorted(link for link in found if through is None or link <= through)
    items: dict[str, Resolved] = {}
    for link in held:
        end = found[link]
        if items.setdefault(end.address, end).state != "live" and end.state == "live":
            items[end.address] = end
    out: dict[LinkKey, Resolved] = {}
    for link in held:
        end = found[link]
        if end != (item := items[end.address]):
            other = (end.namespace, end.source_uri) != (item.namespace, item.source_uri)
            end = replace(item, copies=item.copies + end.copies, stands_in=other)
        out[link] = end
    return out


def _served(
    links: list[LogicalLink],
    bounded: bool,
    want: int,
    after: LinkPosition | None,
    resolved: Mapping[LinkKey, Resolved],
    owners: Mapping[Address, Admitted | None],
) -> NodeLinks:
    """A seed's gathered links in served order past `after`, each naming what its other
    end's address names among them (`_one_item_per_address`). A read that stopped before
    its rows ended keeps its first `want + 1` links in key order, so what it holds, and
    what an address names, does not move with the size of its pages."""
    if bounded:
        links = sorted(links, key=lambda link: link.link)[: want + 1]
    last_key = links[-1].link if bounded and links else None
    resolved = _one_item_per_address(resolved, last_key)
    if after is not None and after.rank == 2:
        tail = sorted((link for link in links if link.link > after.link), key=lambda x: x.link)
        return NodeLinks(tail, None, bounded, last_key, resolved, owners)
    ordered = hub_order(links)
    if after is not None:
        ordered = [link for link in ordered if position_of(link, sorted_block=True) > after]
    return NodeLinks(ordered, len(links), bounded, last_key, resolved, owners)


# --- A links read and its answer ----------------------------------------------------------


def walk_limits() -> WalkLimits:
    """The bounds of one links read, read once."""
    return WalkLimits(
        max_hops=settings.knowledge_links_traverse_max_hops,
        max_nodes=settings.knowledge_links_traverse_max_nodes,
        hub_degree=settings.knowledge_links_hub_degree,
        max_seeds=settings.knowledge_links_traverse_max_seeds,
    )


@dataclass(frozen=True, slots=True)
class Room:
    """What the reply budget leaves an answer's graph: `chars`, as `measure` counts a
    graph, and the reason a graph cut to fit names."""

    chars: int
    measure: Callable[[Graph], int]
    reason: BudgetCutReason

    def fits(self, graph: Graph) -> bool:
        return self.measure(graph) <= self.chars


def graph_chars(graph: Graph, source_class: str | None, budget: ReplyBudget) -> int:
    """What `graph` takes in an answer of `source_class` sent under `budget`, as
    `units.reply_chars` measures a reply: as dumped, with each continuation as the reply
    names it (`ReplyBudget.part_as_sent`). When the transport fences copied text
    (`ReplyBudget.fences_copied_text`, MCP), as the reply fences it: a node's title by the
    node's class, or the answer's when it names none, and every edge's attributes, with
    the line that says what the markers mean when the reply fences any or the graph holds
    a marker (`units.note_chars`)."""
    sent: Any = budget.part_as_sent("graph", graph.model_dump(mode="json"))
    if not budget.fences_copied_text:
        return units.reply_chars(sent)
    held, count = prompt_fence.fence_untrusted(
        {"source_class": source_class or "", "graph": sent}, prompt_fence.new_nonce()
    )
    return units.reply_chars(held["graph"]) + units.note_chars(held["graph"], count)


def widest_continuations(graph: Graph) -> Graph:
    """`graph` with each continuation naming `reply_chars` at the widest a call may send,
    the form a least budget is measured from: the call sent back with that budget as its
    `reply_chars` names it in each continuation, whatever its digits, where the call it
    retries may name another or none."""

    def widest(call: NextCall) -> NextCall:
        arguments = {**call.arguments, "reply_chars": REPLY_CHARS_WIRE_MAX}
        return call.model_copy(update={"arguments": arguments})

    nodes = [
        node
        if node.cut is None
        else node.model_copy(
            update={"cut": node.cut.model_copy(update={"next": widest(node.cut.next)})}
        )
        for node in graph.nodes
    ]
    cut = (
        None if graph.cut is None else graph.cut.model_copy(update={"next": widest(graph.cut.next)})
    )
    return graph.model_copy(update={"nodes": nodes, "cut": cut})


@dataclass(frozen=True, slots=True)
class _Served:
    """One link a page serves, as the answer lists it: where the walk served it, its edge,
    the node it reaches first, listed with it, and the admissions of the mirrored copies
    it rests on (`link_proofs`)."""

    point: WalkPoint
    edge: GraphEdge
    node: GraphNode | None
    proofs: tuple[Admitted, ...] = ()


@dataclass(frozen=True, slots=True)
class Seeded:
    """Where a read of one item started, for the derived rules that walk on from it
    (`links_derived`): the reader's scope, the item read, its namespace's relation
    registry, the read's bounds, the time it read the links at and, for a read at a past
    time, the time they must hold at."""

    scope: LinkScope
    seed: SeedRef
    ix: RelationIndex
    lim: WalkLimits
    at: datetime
    valid_at: datetime | None


@dataclass(frozen=True)
class LinkWalk:
    """The result of a links read, never serialized: `graph` builds the answer's graph of
    the items read and the links served, `applied` names the request fields served
    otherwise than sent and `skipped` counts the caller's namespaces past the fan-out cap
    it did not read. `resume` is the call that serves the links past a point, which a cut
    by the reply budget names; `start` is the point the page started from. `plan` and
    `proofs` hold the admissions of the mirrored copies the items read rest on, which an
    answer that lists them retains. `seconds` is how long the read took, None for one
    that read no link table. `seeded` is where a read of one item started, for its
    derived rules; `derived` holds the links they computed (`links_derived.add`), which
    every graph of the walk serves whole, None when the read serves none."""

    seeds: list[GraphNode]
    served: list[_Served] = field(default_factory=list)
    cut: GraphCut | None = None
    applied: tuple[Applied, ...] = ()
    skipped: int = 0
    depth: int = 1
    start: WalkPoint | None = None
    resume: Callable[[WalkPoint], NextCall] | None = None
    plan: ReadPlan | None = None
    proofs: tuple[Admitted, ...] = ()
    seconds: float | None = None
    seeded: Seeded | None = None
    derived: DerivedGraph | None = None

    def graph(self, n: int | None = None, reason: BudgetCutReason = "reply_budget") -> Graph:
        """The graph of the items read and the first `n` links served (every one when
        None), cut with `reason` when `n` leaves links out, and the derived links whole,
        with each node they reach that the graph does not list yet."""
        n = len(self.served) if n is None else n
        nodes = [*self.seeds, *(s.node for s in self.served[:n] if s.node is not None)]
        edges = [s.edge for s in self.served[:n]]
        cut = self.cut
        if n < len(self.served):
            point = self.served[n - 1].point if n else self.start
            assert self.resume is not None and point is not None
            cut = GraphCut(reason=reason, next=self.resume(point))
        derived = self.derived
        if derived is not None:
            shown = {(node.namespace, node.address) for node in nodes}
            nodes += [x for x in derived.nodes if (x.namespace, x.address) not in shown]
            edges += derived.edges
        return Graph(
            nodes=nodes,
            edges=edges,
            truncated=cut is not None
            or any(node.truncated for node in nodes)
            or (derived is not None and derived.cut),
            cut=cut,
            derived_warnings=derived.warnings if derived is not None else None,
        )

    def retain(self, n: int) -> None:
        """Retain the proof of the mirrored copies an answer of the first `n` links
        serves: those the items read and its nodes rest on, each copy asserting one of
        its links, and those each derived link's path rests on. An answer that retains it
        is refused when access to any of them ends before it is sent."""
        if self.plan is None:
            return
        held = [*self.proofs, *(p for s in self.served[:n] for p in s.proofs)]
        if self.derived is not None:
            held += self.derived.proofs
        by_copy = {(a.candidate["namespace"], a.candidate["source_uri"]): a for a in held}
        source_publication.retain(Proofs(self.plan, tuple(by_copy.values())))


def answer_graph(walk: LinkWalk, room: Room | None, *, graph_only: bool = False) -> Graph:
    """The graph `walk` answers in `room`: whole when it fits or no budget bounds the
    reply, else the items read and the most links served that fit, cut with the room's
    reason and a `next` that asks for the graph alone. Retains the proof of what it
    serves and records the read. Raises `ReplyBudgetTooSmallError` when not even the
    items read fit, or when the answer already asks for the graph alone (`graph_only`)
    and not one link fits, which no continuation mends."""
    graph, n = walk.graph(), len(walk.served)
    if room is not None and not room.fits(graph):
        least = least_links(walk, graph_only)
        lo, hi, best = least, n - 1, None
        while lo <= hi:  # the most links that fit: each one more makes the graph longer
            mid = (lo + hi) // 2
            if room.fits(walk.graph(mid, room.reason)):
                best, lo = mid, mid + 1
            else:
                hi = mid - 1
        if best is None:
            budget = current_budget()
            assert budget.chars is not None and budget.bound_by is not None
            derived = walk.derived is not None and bool(walk.derived.edges)
            raise ReplyBudgetTooSmallError(
                min_reply_chars=budget.chars
                - room.chars
                + room.measure(widest_continuations(walk.graph(least, room.reason))),
                bound_by=budget.bound_by,
                chars=budget.chars,
                narrow=(*_LINKS_NARROW, "links.derived") if derived else _LINKS_NARROW,
            )
        n = best
        graph = walk.graph(n, room.reason)
    walk.retain(n)
    if walk.seconds is not None:  # a read that ran
        cuts: set[str] = {node.cut.reason for node in graph.nodes if node.cut is not None}
        if graph.cut is not None:
            cuts.add(graph.cut.reason)
        metrics.record_link_read(walk.seconds, depth=walk.depth, cuts=sorted(cuts))
    return graph


def least_links(walk: LinkWalk, graph_only: bool) -> int:
    """The fewest links `answer_graph` serves of `walk` in a room that cuts it: one when the
    answer already asks for the graph alone (`graph_only`), which a `next` with none could
    not continue, else none, the items read alone; at most the links `walk` served."""
    return min(int(graph_only), len(walk.served))


def note_walk(output: KnowledgeGetOutput, walk: LinkWalk, input: KnowledgeGetInput) -> None:
    """Note on `output` how `walk` served `input.links`: the depth it walked otherwise
    than sent in `applied`, `links.derived` on a read that serves no derived link (a read
    of several documents) in `ignored_args`, and the caller's namespaces past the
    fan-out cap it did not read. Set before the graph is fitted, so the graph is measured
    beside them."""
    assert input.links is not None
    output.applied.extend(walk.applied)
    if input.links.derived and walk.derived is None:
        output.ignored_args = [*(output.ignored_args or []), "links.derived"]
    if walk.skipped:
        output.namespaces_unread_count = walk.skipped


def budget_shape(walk: LinkWalk) -> str:
    """The budget shape of a read of one document that served `walk`: `links` at depth 1,
    `links_walk` past it."""
    return WALK_SHAPE if walk.depth > 1 else LINKS_SHAPE


# What a continuation of a graph asks for: the address alone beside what every answer
# keeps, the graph among them (`FETCH_ALWAYS`), not the text again.
GRAPH_ONLY: Final = ("source_uri",)
# The arguments of a read of one document that select a span of its text: the `next` of
# a node other than the item read leaves them out.
_SPAN_ARGUMENTS: Final = frozenset({"chars", "lines"})
# Those a read of an entity address refuses, which a read of several sends again for its
# documents: the `next` of an entity's node leaves them out.
_ENTITY_REFUSED: Final = frozenset(ENTITY_REFUSED)
# The links fields a refusal of a links read past its reply budget offers to narrow by,
# with `links.derived` when the graph holds derived links, which it serves whole whatever
# `limit` and `depth` say.
_LINKS_NARROW: Final = ("links.limit", "links.depth", "links.relations")
# A cursor naming a node, or a hop, the read it was sent with does not walk.
_NOT_THIS_READ: Final = (
    "Start again without a cursor. The cursor names a node this read does not continue."
)


def graph_only(fields: Sequence[str] | None) -> bool:
    """Whether a read with `links` whose `fields` are these asks for the graph alone: they
    name the address alone, as a cut graph's `next` does (`GRAPH_ONLY`). Any other
    `fields` are read whole, with every field they name and every answer keeps."""
    return fields is not None and set(fields) == set(GRAPH_ONLY)


def _cursor_scope(org: str, namespace: str) -> tuple[str, ...]:
    """The scope a links cursor is bound to: the op, the org and namespace it read, and
    the caller, so another caller's cursor reads back as not issued."""
    auth = current_auth()
    return ("knowledge.get", org, namespace, (auth.subject or "") if auth is not None else "")


def _digest(seeds: Sequence[str], req: LinksRequest) -> str:
    return walk_digest(
        seeds,
        relations=req.relations,
        authority=req.authority,
        direction=req.direction,
        depth=req.depth,
        limit=req.limit,
        as_of=req.as_of,
    )


def _seed_name(namespace: str, address: str) -> str:
    """An item read as a cursor's digest names it."""
    return f"{namespace}\n{address}"


@dataclass(frozen=True)
class _Call:
    """What a links read was called with beside its links fields: the namespace it is
    addressed to, the arguments that name its items and those every continuation of it
    sends again, and the digest its cursors are bound to."""

    org: str
    namespace: str
    arguments: Mapping[str, Any]
    digest: str

    def decode(self, req: LinksRequest) -> WalkCursor | None:
        """The cursor `req` sent, once it reads back under this caller and call. One from
        another caller or not issued here reads as not issued, one made for other items
        or other fields is refused as made for other filters."""
        if req.cursor is None:
            return None
        packed = cursors.decode_bound_key(req.cursor, _cursor_scope(self.org, self.namespace))
        fields = cursor_envelope.unpack(
            packed, CHECKS, self.digest, CURSOR_CHARS_MAX, position="hop, node, after"
        )
        return WalkCursor.of(fields)

    def next(self, req: LinksRequest, cursor: WalkCursor | None, *, graph_only: bool) -> NextCall:
        """The call that serves the links past `cursor` (None: from the start): the same
        items, the arguments every continuation sends again and the same links fields,
        with the graph alone when `graph_only`."""
        sent = req.model_dump(mode="json", exclude_defaults=True, exclude={"cursor"})
        if cursor is not None:
            packed = cursor_envelope.pack(cursor.fields(), self.digest)
            scope = _cursor_scope(self.org, self.namespace)
            sent["cursor"] = cursors.encode_bound_key(scope, packed)
        arguments = {**self.arguments, "links": sent}
        if graph_only:
            arguments["fields"] = list(GRAPH_ONLY)
        return NextCall(op="knowledge.get", arguments=arguments)


def _page(
    links: Sequence[LogicalLink],
    resolved: Mapping[LinkKey, Resolved],
    limit: int | None,
    max_nodes: int,
) -> tuple[list[LogicalLink], Literal["limit", "nodes"] | None]:
    """The links one answer serves, and the bound that stopped it before `links` ended,
    if one did: `limit` links at most, and none that would make a node past `max_nodes`,
    the seed's included. A node is an item, however many of its addresses the links
    name."""
    page: list[LogicalLink] = []
    nodes: set[str] = set()
    for link in links:
        if limit is not None and len(page) == limit:
            return page, "limit"
        node = resolved[link.link].address
        if node not in nodes and len(nodes) + 1 >= max_nodes:
            return page, "nodes"
        nodes.add(node)
        page.append(link)
    return page, None


def _edge(node: str, link: LogicalLink, other: str, hop: int, ix: RelationIndex) -> GraphEdge:
    """`link` as the node at `node` lists it, served at `hop`."""
    relation, direction = render(link, ix.inverse_of)
    ends = (node, other) if link.direction == "out" else (other, node)
    return GraphEdge.model_validate(
        {
            "from": ends[0],
            "to": ends[1],
            "relation": relation,
            "direction": direction,
            "authority": "strong" if link.authority == Authority.STRONG else "lead",
            "basis": link.basis,
            "asserters": list(link.asserters),
            "attributes": dict(link.attributes),
            "validity": {"from": link.valid_from, "to": link.valid_to},
            "hop": hop,
        }
    )


def _state(end: Resolved, links: Iterable[LogicalLink]) -> NodeState:
    """`revised` for a live item whose revision is past one a link that found it names."""
    if end.state != "live":
        return end.state
    # `str.isdigit` passes digits `int` refuses.
    stated = (link.attributes.get("revision", "") for link in links)
    named = [int(r) for r in stated if r.isascii() and r.isdigit()]
    return "revised" if any(end.revision > n for n in named) else "live"


def _seed_node(seed: SeedRef) -> GraphNode:
    """An item read, at hop 0, by the address and namespace it was read by; its kind is
    read with the answer's (`with_kinds`). An entity record read is listed as an entity
    end is: its kind, no title and no namespace."""
    if (entity := parse_entity(seed.address)) is not None:
        return GraphNode(address=seed.address, kind=entity.kind, state="live", hop=0)
    node = GraphNode(
        address=seed.address,
        title=seed.title,
        kind="",
        namespace=seed.shown_namespace,
        source_class=seed.source_class or None,
        state="live",
        hop=0,
    )
    node._stored_at = (seed.namespace, seed.source_uri)
    return node


def _node(end: Resolved, found: Iterable[LogicalLink], hop: int) -> GraphNode:
    """The node of a link's other end, first reached at `hop`; `found` are the links that
    found its item, not one they stand in for. An item's kind is read with the answer's
    (`with_kinds`)."""
    node = GraphNode(
        address=end.address,
        title=end.title,
        kind=end.kind,
        namespace=end.shown_namespace,
        source_class=end.source_class or None,
        state=_state(end, found),
        hop=hop,
        moved_from=end.moved_from,
    )
    if end.namespace:
        node._stored_at = (end.namespace, end.source_uri)
    return node


async def with_kinds(org: str, nodes: Iterable[tuple[GraphNode, Address, Sequence[str]]]) -> None:
    """Set the kind of each item's node of `nodes` (its node, where it is stored, the
    tags that name the source that wrote it), in one read; an entity's kind is its own."""
    items = [(node, at, tags) for node, at, tags in nodes if not node.kind]
    if items:
        kinds = await _kinds(org, {at: tags for _, at, tags in items})
        for node, at, _ in items:
            node.kind = kinds[at]


def _entity(res: entity_read.Resolution) -> EntityResolution:
    return EntityResolution(
        targets=list(res.targets), strength=res.strength, outcome=res.outcome, rule=res.rule
    )


@dataclass(frozen=True, slots=True)
class _ServedEnd:
    """A link an answer serves, as its entity end's resolution reads it: where the item of
    the node that lists it is stored, what its other end names, its edge and the node
    listed with it."""

    link: LogicalLink
    owner: Address
    end: Resolved
    edge: GraphEdge
    node: GraphNode | None


def entity_live(call: LiveCall | None) -> EntityLive | None:
    """A record's live call as an answer serves it: a value to call, never run here."""
    if call is None:
        return None
    return EntityLive(
        registration=call.registration, operation=call.operation, params=dict(call.params)
    )


async def _with_entities(org: str, served: Sequence[_ServedEnd]) -> None:
    """Set how the entity end of each link of `served` resolves, as the item of the node
    that lists the link mentions it: the edge carries the resolution, and the node listed
    with it takes its state (`entity_read.node_state`) and, when one record answers it
    strongly, the live call a fetch of that record carries (`entity_read.live_calls`).
    One `entity_read.resolve_links` call for every entity end, a link each, and one
    `live_calls` call per MAX_ADDRESSES records."""
    at = [s for s in served if parse_entity(s.end.address) is not None]
    if not at:
        return
    mentions = [entity_read.MentionRef(s.end.address, *s.owner) for s in at]
    by_record: dict[str, list[GraphNode]] = defaultdict(list)
    for s, res in zip(at, await entity_read.resolve_links(org, mentions), strict=True):
        s.edge.entity = _entity(res)
        if s.node is not None:
            s.node.state = entity_read.node_state(res)
            if s.node.state == "live" and len(res.targets) == 1:
                by_record[res.targets[0]].append(s.node)
    for part in batched(sorted(by_record), entity_read.MAX_ADDRESSES):
        for record, call in (await entity_read.live_calls(org, part)).items():
            for node in by_record[record]:
                node.live = entity_live(call)


def _end_nodes(
    links: Iterable[LogicalLink],
    resolved: Mapping[LinkKey, Resolved],
    kinds: Mapping[Address, str],
) -> dict[str, GraphNode]:
    """The hop-1 node of each item `links` link a seed to, by its address, in the order
    they first reach it: once however many links and addresses reach it, its state read
    over those links, its kind its own or that of `kinds`."""
    by_node: dict[str, list[LogicalLink]] = {}
    for link in links:
        by_node.setdefault(resolved[link.link].address, []).append(link)
    nodes: dict[str, GraphNode] = {}
    for address, reaching in by_node.items():
        end = resolved[reaching[0].link]
        node = _node(end, (link for link in reaching if not resolved[link.link].stands_in), 1)
        node.kind = node.kind or kinds[(end.namespace, end.source_uri)]
        nodes[address] = node
    return nodes


def link_proofs(nl: NodeLinks, link: LogicalLink) -> tuple[Admitted, ...]:
    """The admissions of the mirrored copies `link`, served from the node `nl` read, rests
    on: those that node rests on (`NodeLinks.copies`), those its other end rests on
    (`Resolved.copies`) and each copy asserting it."""
    owned = (nl.owners.get(owner) for owner in link.owners)
    return (*nl.copies, *nl.resolved[link.link].copies, *(a for a in owned if a is not None))


def _finding(
    steps: Iterable[WalkStep], end_at: Mapping[WalkPoint, Resolved]
) -> dict[str, list[LogicalLink]]:
    """The links of `steps` that found each node's item, by the node's address: not one
    that stands in for an item another link found."""
    found: dict[str, list[LogicalLink]] = {}
    for s in steps:
        if not end_at[s.point].stands_in:
            found.setdefault(s.other, []).append(s.link)
    return found


def _admitted(page: Iterable[LogicalLink], nl: NodeLinks) -> dict[Address, Admitted]:
    """The admission of each mirrored copy `page`, served from the node `nl` read, rests
    on (`link_proofs`), by where the copy is stored."""
    return {
        (a.candidate["namespace"], a.candidate["source_uri"]): a
        for link in page
        for a in link_proofs(nl, link)
    }


@dataclass(frozen=True, slots=True)
class _Hop:
    """The nodes one hop expands (`_Walk.items_read`, `_Walk.look_ahead`): its frontier in
    the order its read takes them, each node's links read and the links it serves, and
    the degree and cut each node read shows, by address."""

    frontier: Sequence[SeedRef] = ()
    reads: Mapping[SeedRef, NodeLinks] = field(default_factory=dict)
    expand: Mapping[SeedRef, list[LogicalLink]] = field(default_factory=dict)
    updates: Mapping[str, dict[str, Any]] = field(default_factory=dict)

    def node(self, ref: SeedRef) -> FrontierNode:
        """`ref` as the hop expands it: the links it serves and the address each names."""
        links, read = self.expand[ref], self.reads[ref]
        others = {link.link: read.resolved[link.link].address for link in links}
        return FrontierNode(ref.node_key, ref.address, links, others)


@dataclass
class _Walk:
    """One page of a walk over several hops (`_neighbours`): what it reads with and the
    page it builds."""

    scope: LinkScope
    req: LinksRequest
    pairs: Sequence[tuple[str, str]]
    ix: RelationIndex
    lim: WalkLimits
    call: _Call
    depth: int
    # the time every page reads the links at: the request's `as_of`, else the first page's
    as_of: datetime
    # the time the links must hold at: the request's `as_of` alone
    valid_at: datetime | None
    # what every continuation of the call sends again, and the address of the item a read
    # of one document read, whose own `next` also repeats the span of its text
    repeated: Mapping[str, Any]
    item: str | None
    terms: AuthorityTerms = field(init=False)

    def __post_init__(self) -> None:
        self.terms = authority_terms(self.scope, self.req.authority)

    async def read(
        self, refs: Sequence[SeedRef], want: int, after: LinkPosition | None = None
    ) -> dict[SeedRef, NodeLinks]:
        if not refs:
            return {}
        return await node_links(
            self.scope,
            refs,
            self.pairs,
            self.terms,
            want,
            hub_degree=self.lim.hub_degree,
            direction=self.req.direction,
            after=after,
            at=self.as_of,
            valid_at=self.valid_at,
            skip=self.ix.derived_names,
        )

    def alone(self, ref: SeedRef, req: LinksRequest) -> _Call:
        """A read of `ref`'s links alone, as a node's own `next` calls it: the arguments
        every continuation sends again, the span of the text only for the item read, and
        none an entity address refuses for an entity's."""
        if parse_entity(ref.address) is not None:
            dropped = _ENTITY_REFUSED
        elif ref.address == self.item:
            dropped = frozenset()
        else:
            dropped = _SPAN_ARGUMENTS
        repeated = {k: v for k, v in self.repeated.items() if k not in dropped}
        arguments = {"namespace": ref.shown_namespace, "source_uri": ref.address, **repeated}
        digest = _digest([_seed_name(ref.shown_namespace, ref.address)], req)
        return _Call(self.scope.org, ref.shown_namespace, arguments, digest)

    def node_next(self, ref: SeedRef, after: LinkPosition) -> NextCall:
        """The call that serves one node's links past `after`: a read of that item alone at
        depth 1, which either build continues the same way."""
        req = self.req.model_copy(update={"depth": 1, "cursor": None})
        cursor = WalkCursor("limit", 1, node_name(ref.node_key), after, self.as_of)
        return self.alone(ref, req).next(req, cursor, graph_only=False)

    def hub_next(self, ref: SeedRef, hops: int) -> NextCall:
        """The call that walks on from a hub: a read of it alone, with the same fields and
        the hops left, that asks for the graph alone."""
        req = self.req.model_copy(update={"depth": hops, "cursor": None})
        return self.alone(ref, req).next(req, None, graph_only=True)

    def expansion(
        self, ref: SeedRef, nl: NodeLinks, *, seed: bool, hop: int
    ) -> tuple[list[LogicalLink], dict[str, Any]]:
        """The links a node reached at `hop` (0 for an item read) serves, and what its
        node says of them: its degree, and a cut when it is a hub, which serves none, or
        when `limit` or a read item's sorted block left links over."""
        assert nl.degree is not None  # a walk reads each node from its first link
        update: dict[str, Any] = {"degree": nl.degree, "degree_bounded": nl.degree_bounded or None}
        if not seed and nl.degree > self.lim.hub_degree:
            update |= {
                "hub": True,
                "truncated": True,
                "cut": NodeCut(reason="hub", next=self.hub_next(ref, self.depth - hop)),
            }
            return [], update
        limit = self.req.limit
        links = list(nl.links[:limit]) if limit is not None else list(nl.links)
        after: LinkPosition | None = None
        remaining: int | None = None
        if len(links) < len(nl.links):
            after = position_of(links[-1], sorted_block=True)
            remaining = None if nl.degree_bounded else len(nl.links) - len(links)
        elif nl.degree_bounded and nl.last_key is not None:  # the key-order tail follows
            after = LinkPosition(2, 0, *nl.last_key)
        if after is not None:
            next_call = self.node_next(ref, after)
            update |= {
                "truncated": True,
                "cut": NodeCut(reason="limit", remaining=remaining, next=next_call),
            }
        return links, update

    def next_at(self, mode: CursorMode, point: WalkPoint) -> NextCall:
        """The call that replays the walk and serves what follows `point`, the graph alone."""
        cursor = WalkCursor(mode, point.hop, node_name(point.node), point.position, self.as_of)
        return self.call.next(self.req, cursor, graph_only=True)

    def resume(self, point: WalkPoint) -> NextCall:
        return self.next_at("reply", point)

    async def look_ahead(
        self, ends: Mapping[str, Resolved], hop: int, walked: Container[int]
    ) -> _Hop:
        """Read the nodes `hop` reached (`ends`, in the order it reached them) as the next
        hop's nodes: every live item read but a hub is walked. An entity, a deleted item
        and an item at an address no link can name are not walked through, nor is an item
        at the address key of a node read before (`walked`) or earlier in the hop, whose
        links that node reads: one node per address key, the first reached, as for the
        items a read starts from (`seed_refs`)."""
        reached = [
            SeedRef(e.namespace, e.source_uri, address, e.shown_namespace, ())
            for address, e in ends.items()
            if e.namespace and e.state != "gone"
        ]
        refs: dict[int, SeedRef] = {}
        for ref in await with_keys(self.scope.org, reached):
            if ref.keys and ref.node_key not in walked:
                refs.setdefault(ref.node_key, ref)
        reads = {
            ref: replace(nl, copies=ends[ref.address].copies)
            for ref, nl in (await self.read(list(refs.values()), self.lim.hub_degree)).items()
        }
        frontier: list[SeedRef] = []
        expand: dict[SeedRef, list[LogicalLink]] = {}
        updates: dict[str, dict[str, Any]] = {}
        for ref in refs.values():
            links, update = self.expansion(ref, reads[ref], seed=False, hop=hop)
            updates[ref.address] = update
            if not update.get("hub"):
                expand[ref] = links
                frontier.append(ref)
        return _Hop(frontier, reads, expand, updates)

    async def items_read(self, seeds: Sequence[SeedRef]) -> _Hop:
        """Read the items a walk starts from as the first hop's nodes: each item an
        address a link can name, by address key, is walked whatever its degree."""
        frontier = sorted((s for s in seeds if s.keys), key=lambda r: r.node_key)
        reads = await self.read(frontier, SEED_ORDER_MAX)
        expand: dict[SeedRef, list[LogicalLink]] = {}
        updates: dict[str, dict[str, Any]] = {}
        for seed in frontier:
            expand[seed], updates[seed.address] = self.expansion(
                seed, reads[seed], seed=True, hop=0
            )
        return _Hop(frontier, reads, expand, updates)

    def own_page(self, items: _Hop, after: WalkPoint | None) -> tuple[SeedRef, WalkCursor] | None:
        """The item read, and the `limit` cursor that serves its own links past `after`,
        when `after` stands past the links a walk serves of it before its `limit` cut: a
        point a build that reads at depth 1 alone names on a page of the item's own
        `next` that the node cap or the reply budget stopped. A walk names none such, and
        a replay would serve that item's first `limit` links alone. None for any other
        point."""
        if after is None or after.hop != 1:
            return None
        ref = next((r for r in items.frontier if r.node_key == after.node), None)
        if ref is None:
            return None
        links = items.expand[ref]
        if not links or len(links) == len(items.reads[ref].links):
            return None
        if after.position <= position_of(links[-1], sorted_block=True):
            return None
        return ref, WalkCursor("limit", 1, node_name(ref.node_key), after.position, self.as_of)

    async def run(self, seeds: Sequence[SeedRef], after: WalkPoint | None) -> LinkWalk:
        """The page past `after`: every item read at hop 0, then the links of each hop's
        frontier in walk order, each node reached listed with the link that reaches it
        first. Before a hop's links are planned, the nodes the hop before reached are read,
        which decides which are hubs; a page stops when one more node would pass the node
        cap, cut with reason `nodes`. `seeds` hold one item a node (`seed_refs`). A point
        past the links an item read serves before its `limit` cut serves that item's own
        page (`own_page`)."""
        ahead = await self.items_read(seeds)
        if (own := self.own_page(ahead, after)) is not None:
            seed, cursor = own
            return await self.node_page(seed, cursor, ahead.reads[seed])
        nodes = [_seed_node(s).model_copy(update=ahead.updates.get(s.address)) for s in seeds]
        kinds = [(node, _at(seed), seed.tags) for node, seed in zip(nodes, seeds, strict=True)]
        reached: set[str] = {seed.address for seed in seeds}
        walked: set[int] = {seed.node_key for seed in ahead.frontier}
        seen: set[tuple[str, str, str]] = set()
        room = max(self.lim.max_nodes - len(reached), 1)
        served: list[_Served] = []
        cut: GraphCut | None = None
        start = WalkPoint(1, ahead.frontier[0].node_key, WALK_START) if ahead.frontier else None
        served_ends: list[_ServedEnd] = []
        for hop in range(1, self.depth + 1):
            read_at = {r.node_key: ahead.reads[r] for r in ahead.frontier}
            ref_at = {r.node_key: r for r in ahead.frontier}
            steps = plan_hop(hop, [ahead.node(r) for r in ahead.frontier], reached, seen)
            end_at = {s.point: read_at[s.point.node].resolved[s.link.link] for s in steps}
            kept, capped = take_steps(steps, after=after, room=room)
            room -= sum(s.reaches for s in kept)
            reaching = kept if capped else steps
            ends = {s.other: end_at[s.point] for s in reaching if s.reaches}
            if not capped:
                reached |= ends.keys()
                seen |= {s.edge for s in steps}
            ahead = _Hop()
            if hop < self.depth:
                ahead = await self.look_ahead(ends, hop, walked)
                walked |= {ref.node_key for ref in ahead.reads}
            found = _finding(steps, end_at)
            for s in kept:
                end = end_at[s.point]
                node = None
                if s.reaches:
                    node = _node(end, found.get(s.other, ()), hop)
                    if s.other in ahead.updates:
                        node = node.model_copy(update=ahead.updates[s.other])
                    kinds.append((node, (end.namespace, end.source_uri), end.tags))
                edge = _edge(s.node, s.link, s.other, hop, self.ix)
                served.append(
                    _Served(s.point, edge, node, link_proofs(read_at[s.point.node], s.link))
                )
                served_ends.append(_ServedEnd(s.link, _at(ref_at[s.point.node]), end, edge, node))
            if capped:
                last = served[-1].point if served else after
                assert last is not None  # a page reaches one node at least before the cap
                cut = GraphCut(reason="nodes", next=self.next_at("nodes", last))
                break
            if not ahead.frontier:
                break
        await with_kinds(self.scope.org, kinds)
        await _with_entities(self.scope.org, served_ends)
        return LinkWalk(
            nodes,
            served,
            cut,
            _depth_applied(self.req.depth, self.depth, by_hops=True),
            depth=self.depth,
            start=after or start,
            resume=self.resume,
            plan=self.scope.plan,
        )

    async def node_page(
        self, seed: SeedRef, cursor: WalkCursor, read: NodeLinks | None = None
    ) -> LinkWalk:
        """The page a node's own `next` serves: its links past the cursor's position at
        depth 1, as a read that stopped at a `limit`, or at the end of an item's sorted
        block, continues on either build. `limit` at most (unset: up to the node cap),
        with a node cut and its `next` when `limit` left links over, else, or when the
        node cap stopped the page, a graph cut. With `limit` every cursor it names is a
        `limit` one, which serves this node's links again: a replay of the walk serves
        an item's first `limit` links alone. `read` holds the item's links a walk read
        already from its first, of which those past a position in its sorted block are
        the ones a read past it would gather, so they are not read again."""
        if not seed.keys or cursor.hop != 1 or cursor.node != node_name(seed.node_key):
            raise CursorInvalidError(_NOT_THIS_READ)
        after = cursor.after
        block = after.rank < 2
        if read is not None and block:
            past = [x for x in read.links if position_of(x, sorted_block=True) > after]
            nl = replace(read, links=past)
        else:
            want = SEED_ORDER_MAX if block else (self.req.limit or self.lim.max_nodes)
            nl = (await self.read([seed], want, after))[seed]
        page, stop = _page(nl.links, nl.resolved, self.req.limit, self.lim.max_nodes)
        last: LinkPosition | None = None
        if stop is not None:  # more in this order
            last = position_of(page[-1], sorted_block=block)
        elif nl.last_key is not None:  # the block ended; the key-order tail follows
            last = LinkPosition(2, 0, *nl.last_key)
        node = _seed_node(seed)
        if nl.degree is not None:  # a key-order page counts from its position, not the node's
            node.degree, node.degree_bounded = nl.degree, nl.degree_bounded or None
        mode: CursorMode = "limit" if self.req.limit else "nodes"
        cut: GraphCut | None = None
        if last is not None:
            again = WalkCursor(mode, 1, cursor.node, last, self.as_of)
            nxt = self.call.next(self.req, again, graph_only=False)
            if mode == "limit" and stop != "nodes":
                remaining = None if nl.degree_bounded else len(nl.links) - len(page)
                node.cut = NodeCut(reason="limit", remaining=remaining, next=nxt)
                node.truncated = True
            else:
                cut = GraphCut(reason="nodes", next=nxt)
        kinds = [(node, _at(seed), seed.tags)]
        served: list[_Served] = []
        listed: set[str] = set()
        for link in page:
            end = nl.resolved[link.link]
            other: GraphNode | None = None
            if end.address not in listed:  # a node is listed with the first link that reaches it
                listed.add(end.address)
                found = [
                    x
                    for x in page
                    if (e := nl.resolved[x.link]).address == end.address and not e.stands_in
                ]
                other = _node(end, found, 1)
                kinds.append((other, (end.namespace, end.source_uri), end.tags))
            point = WalkPoint(1, seed.node_key, position_of(link, sorted_block=block))
            edge = _edge(seed.address, link, end.address, 1, self.ix)
            served.append(_Served(point, edge, other, link_proofs(nl, link)))
        await with_kinds(self.scope.org, kinds)
        ends = [
            _ServedEnd(link, _at(seed), nl.resolved[link.link], s.edge, s.node)
            for link, s in zip(page, served, strict=True)
        ]
        await _with_entities(self.scope.org, ends)

        def resume(point: WalkPoint) -> NextCall:
            again = WalkCursor(mode, 1, cursor.node, point.position, self.as_of)
            return self.call.next(self.req, again, graph_only=True)

        return LinkWalk(
            [node],
            served,
            cut,
            _depth_applied(self.req.depth, 1),
            start=WalkPoint(1, seed.node_key, after),
            resume=resume,
            plan=self.scope.plan,
        )


def _depth_applied(requested: int, served: int, *, by_hops: bool = False) -> tuple[Applied, ...]:
    """The `applied` entry of a walk served at fewer hops than `requested`, naming
    `knowledge_links_traverse_max_hops` when that setting bounded it (`by_hops`); none
    for a walk of every hop asked for."""
    if served >= requested:
        return ()
    if by_hops:
        bounded = Applied(
            field="links.depth",
            requested=requested,
            served=served,
            setting="knowledge_links_traverse_max_hops",
        )
        return (bounded,)
    return (Applied(field="links.depth", requested=requested, served=served),)


async def _neighbours(
    walk: _Walk, seeds: Sequence[SeedRef], cursor: WalkCursor | None, proofs: tuple[Admitted, ...]
) -> LinkWalk:
    """One page of the links of `seeds` as `walk.req` asks: walked hop by hop to `depth`,
    at most `knowledge_links_traverse_max_hops` (a deeper request is named in `applied`),
    each node reached listed once and each logical link served once. A node reached
    before the last hop with more visible links than `knowledge_links_hub_degree` is a
    hub: listed, with a `next` that walks on from it, and not walked through; an item
    read is always walked. A node serves `limit` links at most, with a `next` that serves
    the rest of it. A page stops before the node past `knowledge_links_traverse_max_nodes`,
    with a `next` that replays the walk past where it stopped, at the first page's time.
    A cursor a node's own `next` carried serves that node's links (`node_page`). Every
    page reads at one time, the request's `as_of` or the first page's, so a link asserted
    or retracted between pages moves nothing. `proofs` are the admissions of the copies
    the items read rest on, which the answer retains with what it serves."""
    if cursor is not None and (cursor.mode == "limit" or cursor.after.rank == 2):
        if len(seeds) != 1:
            raise CursorInvalidError(_NOT_THIS_READ)
        page = await walk.node_page(seeds[0], cursor)
    else:
        after: WalkPoint | None = None
        if cursor is not None:
            if cursor.hop > walk.depth:
                raise CursorInvalidError(
                    "Start again without a cursor. The cursor names a hop this read does not walk."
                )
            after = WalkPoint(cursor.hop, int(cursor.node, 16), cursor.after)
        page = await walk.run(seeds, after)
    return dataclasses.replace(page, proofs=proofs)


def _walk(
    scope: LinkScope,
    input: KnowledgeGetInput,
    pairs: Sequence[tuple[str, str]],
    ix: RelationIndex,
    call: _Call,
    cursor: WalkCursor | None,
    *,
    repeated: Mapping[str, Any],
    item: str | None,
) -> _Walk:
    """The walk of `input.links` over `scope`: at most `knowledge_links_traverse_max_hops`
    deep, every page at the cursor's time, else the request's `as_of`, else now in whole
    milliseconds, as a cursor carries it."""
    req = input.links
    assert req is not None
    lim = walk_limits()
    at = cursor.as_of if cursor is not None else (req.as_of or to_whole_ms(utc_now()))
    return _Walk(
        scope,
        req,
        pairs,
        ix,
        lim,
        call,
        min(req.depth, lim.max_hops),
        as_of=at,
        valid_at=at if req.as_of is not None else None,
        repeated=repeated,
        item=item,
    )


async def read_links(
    input: KnowledgeGetInput,
    seed: DocumentRow | SeedRef | None = None,
    *,
    call: Mapping[str, Any],
) -> LinkWalk:
    """The links of the live item `knowledge.get` reads for `input`, as `input.links`
    asks (`_neighbours`): of `seed`, the row it served or the entity record it read
    (`entity_seed`), else, for a read that asks for the graph alone and reads no
    document, of the item at its address the reader may read live, found as an item of a
    read of several is (`seed_refs`). Each `next` repeats
    `call`, the arguments of the call that select its text and its reply budget; that of
    a node other than the item read leaves out its span. The relations and the cursor
    are checked before anything else, so every build refuses the same requests. Before
    every live replica reads the link tables no row can exist, and the graph is empty."""
    req = input.links
    assert req is not None
    started = time.perf_counter()
    with query_tag("knowledge.links.read"), plain_reads():
        ix = await load_relations(input.org, input.namespace)
        pairs = stored_pairs(ix, req.relations, req.direction)
        if isinstance(seed, DocumentRow):
            address = strip_mirror(seed.source_uri, seed.tags)
        else:
            address = input.source_uri if seed is None else seed.address
        arguments = {"namespace": input.namespace, "source_uri": address, **call}
        digest = _digest([_seed_name(input.namespace, address)], req)
        target = _Call(input.org, input.namespace, arguments, digest)
        cursor = target.decode(req)
        if not await fleet_at_cached(LINK_STORE_MIGRATION):
            return LinkWalk(seeds=[])
        # The namespace of an entity record read, authorized before the record was served
        # (`entity_fetch`), holds the links the record's catalogue wrote.
        also = (seed.namespace,) if isinstance(seed, SeedRef) else ()
        scope = await scope_for(input.org, input.namespace, also=also)
        if seed is None:
            seeds, proofs = await seed_refs(scope, [(input.namespace, input.source_uri)])
            if not seeds:  # nothing at the address the reader may read live
                return LinkWalk(seeds=[])
        elif isinstance(seed, SeedRef):  # an entity record, which no access list holds
            seeds, proofs = await with_keys(input.org, [seed]), ()
        else:
            seeds, proofs = [await _row_seed(input.org, seed, input.namespace)], ()
        walk = _walk(scope, input, pairs, ix, target, cursor, repeated=call, item=address)
        page = await _neighbours(walk, seeds, cursor, proofs)
        if seeds[0].keys:  # an address a link can name, which derived rules walk from
            seeded = Seeded(scope, seeds[0], ix, walk.lim, walk.as_of, walk.valid_at)
            page = dataclasses.replace(page, seeded=seeded)
    return _timed(page, scope, started)


async def read_item_links(
    input: KnowledgeGetInput,
    items: Sequence[Address],
    *,
    call: Mapping[str, Any],
    records: Mapping[str, entity_read.Served],
) -> LinkWalk:
    """One walk from every item of `items`, the `(namespace, source_uri)` of the items a
    `knowledge.get` of several names whose namespaces the caller reads, as `input.links`
    asks: an item missing, deleted or unreadable is absent from the graph (`seed_refs`),
    and an entity address seeds the walk with the record `records` holds for it, the
    record a read of it serves where the call may serve from its namespace
    (`_entity_seeds`), and that namespace is noted as served. Each `next` repeats `call`,
    the arguments every continuation of the call sends again."""
    req = input.links
    assert req is not None and input.items is not None
    started = time.perf_counter()
    with query_tag("knowledge.links.read"), plain_reads():
        ix = await load_relations(input.org, input.namespace)
        pairs = stored_pairs(ix, req.relations, req.direction)
        named = [
            _seed_name(item.namespace or input.namespace, item.source_uri) for item in input.items
        ]
        arguments = {
            "namespace": input.namespace,
            "items": [item.model_dump(exclude_none=True) for item in input.items],
            **call,
        }
        target = _Call(input.org, input.namespace, arguments, _digest(named, req))
        cursor = target.decode(req)
        if not await fleet_at_cached(LINK_STORE_MIGRATION):
            return LinkWalk(seeds=[])
        entities = _entity_seeds(items, records)
        also = {ns for ns, _ in items} | {seed.namespace for seed in entities}
        scope = await scope_for(input.org, input.namespace, also=also)
        documents = [item for item in items if parse_entity(item[1]) is None]
        seeds, proofs = await seed_refs(scope, documents)
        seeds += await with_keys(input.org, entities)
        walk = _walk(scope, input, pairs, ix, target, cursor, repeated=call, item=None)
        page = await _neighbours(walk, seeds, cursor, proofs)
        for seed in entities:
            request_work.note_served(seed.namespace)
        live = {served.record.address: served.live for served in records.values()}
        for node in page.seeds:
            if node.address in live:
                node.live = entity_live(live[node.address])
    return _timed(page, scope, started)


def _entity_seeds(
    items: Sequence[Address], records: Mapping[str, entity_read.Served]
) -> list[SeedRef]:
    """The seed of the record `records` holds for each entity address among `items`, by
    the address as sent: each record once, under the namespace of the first item that
    names it, walked after the items' own seeds as a read of the address alone walks it
    (`entity_seed`). An address `records` holds no record for is absent, as a missing
    item is."""
    seeds: dict[str, SeedRef] = {}
    for namespace, address in items:
        if (served := records.get(address)) is not None:
            r = served.record
            seeds.setdefault(r.address, entity_seed(r.address, r.namespace, namespace))
    return list(seeds.values())


def _timed(walk: LinkWalk, scope: LinkScope, started: float) -> LinkWalk:
    """`walk` with the namespaces its scope left unread and the seconds since `started`,
    taken when the read ends, so the read's time leaves out what the answer does after."""
    return dataclasses.replace(walk, skipped=scope.skipped, seconds=time.perf_counter() - started)


# --- Expanding search hits ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HitAt:
    """The item a served search hit names: the namespace and address the hit shows, and
    where the item is stored when the hit knows it (a mirrored copy's mirror and
    suffixed address)."""

    namespace: str
    source_uri: str
    stored: Address | None = None


@dataclass(frozen=True, slots=True)
class Following:
    """The links the items shown in one namespace follow, as `knowledge.get` there reads
    them: the namespace's relation registry, which renders each edge, and the stored
    pairs the requested relations read in it ([] for every relation)."""

    ix: RelationIndex
    pairs: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class Expansion:
    """A hit's linked items as a search answer serves them, and the cut of the rest."""

    linked: list[LinkedItem]
    cut: NodeCut | None = None


_UNEXPANDED: Final = Expansion([])


def _hit_candidates(scope: LinkScope, hit: HitAt) -> list[Address]:
    """Where a hit's item may be stored: where the hit says, else the namespace's own
    document, then its readable shadow's, then the copy of each admitted source
    registered there, the order `knowledge.get` of its address reads them in."""
    if hit.stored is not None:
        return [hit.stored]
    shadow = naming.shadow_of(hit.namespace)
    shadows = [(shadow, hit.source_uri)] if shadow in scope.labels.shadows else []
    copies = [
        (mirror, hit.source_uri + mirror_uri_suffix(sid))
        for (mirror, sid), registered in sorted(scope.plan.sources.items())
        if registered == hit.namespace
    ]
    return [(hit.namespace, hit.source_uri), *shadows, *copies]


async def _placed(
    scope: LinkScope, hits: Sequence[HitAt]
) -> tuple[list[Address | None], dict[Address, Admitted | None]]:
    """Where each hit's item is stored: the first of its candidates with a live head the
    reader may read, in one head read per namespace, with the admission of each such
    head (`visible`). A seed's own rows are read unchecked, so an item the reader may not
    read is never one, whatever item the search served at its address. None for a hit
    placed nowhere."""
    candidates = [_hit_candidates(scope, hit) for hit in hits]
    heads = await head_rows(scope.org, {at for found in candidates for at in found})
    seen = await visible(scope.org, scope, heads.values())
    return [next((at for at in found if at in seen), None) for found in candidates], seen


def disjoint(seeds: Iterable[SeedRef]) -> list[list[SeedRef]]:
    """`seeds` in batches in which no two share a key, each seed in the first batch it
    fits: a read gives each row to the one seed of its key, and items of one address in
    two namespaces share their keys."""
    batches: list[tuple[list[SeedRef], set[int]]] = []
    for seed in seeds:
        batch = next((b for b in batches if b[1].isdisjoint(seed.keys)), None)
        if batch is None:
            batch = ([], set())
            batches.append(batch)
        batch[0].append(seed)
        batch[1].update(seed.keys)
    return [batch for batch, _ in batches]


def rest_call(namespace: str | None, address: str, req: ExpandLinks) -> NextCall:
    """The `knowledge.get` that serves every link of the item at `address` under `req`,
    in the fetch's own order from its first; with no namespace, in the caller's default
    one."""
    links = LinksRequest(relations=req.relations, authority=req.authority)
    arguments = {
        "source_uri": address,
        "links": links.model_dump(mode="json", exclude_defaults=True),
    }
    return NextCall(
        op="knowledge.get",
        arguments={"namespace": namespace, **arguments} if namespace else arguments,
    )


def _expansion(
    seed: SeedRef,
    nl: NodeLinks,
    req: ExpandLinks,
    limit: int,
    ix: RelationIndex,
    kinds: Mapping[Address, str],
) -> Expansion:
    """The first `limit` of the seed's links, each with the node at its other end as the
    fetch builds them: a node's state is read over every link the read gathered to it,
    as the fetch's page holds them. A cut follows when more are left, with their count
    unless the read stopped before counting them all."""
    page = nl.links[:limit]
    addresses = [nl.resolved[link.link].address for link in page]
    served = set(addresses)
    reaching = [link for link in nl.links if nl.resolved[link.link].address in served]
    nodes = _end_nodes(reaching, nl.resolved, kinds)
    linked = [
        LinkedItem(edge=_edge(seed.address, link, at, 1, ix), node=nodes[at])
        for link, at in zip(page, addresses, strict=True)
    ]
    if len(nl.links) <= limit:
        return Expansion(linked)
    remaining = None if nl.degree_bounded else len(nl.links) - limit
    rest = rest_call(seed.shown_namespace, seed.address, req)
    return Expansion(linked, NodeCut(reason="limit", remaining=remaining, next=rest))


async def expand(
    scope: LinkScope,
    hits: Sequence[HitAt],
    req: ExpandLinks,
    limit: int,
    follows: Mapping[str, Following],
) -> list[Expansion]:
    """Each hit's readable links at depth 1 as a search answer serves them, aligned with
    `hits`: the first `limit` in served order over what the read gathered, and a cut
    with the fetch that reads the rest. A hit follows its shown namespace's `follows`,
    and one shown in a namespace that has none is neither placed nor expanded. The read
    stops past `max(limit, knowledge_links_hub_degree)` links, so for an item with at
    most that many they are the first page `knowledge.get` serves, and a busier item
    reads pages of that many rows plus one until it holds more. As `knowledge.get`, it
    sets no cap on its pages: rows the reader may not read fill no seed, and a cap would
    cut off just the items whose rows are out of reach. One paged end read serves the
    items of every hit, a second only items sharing a key with one already read or
    following other relations. No row stored under a derived rule's name of a hit's
    namespace is read (`RelationIndex.derived_names`). Hits of one item share its
    expansion; a hit placed nowhere, or whose address no link can name, has none. The
    entity ends of every hit resolve in one `entity_read.resolve_links` call, as the
    hit's item mentions each (`_with_entities`). The answer retains the proof of every
    mirrored copy the expansion rests on: each seed's and those its served links rest
    on (`_admitted`)."""
    followed = [i for i, hit in enumerate(hits) if hit.namespace in follows]
    if not followed:
        return [_UNEXPANDED] * len(hits)
    placed: list[Address | None] = [None] * len(hits)
    found, seen = await _placed(scope, [hits[i] for i in followed])
    for i, at in zip(followed, found, strict=True):
        placed[i] = at
    shown: dict[Address, HitAt] = {}
    for at, hit in zip(placed, hits, strict=True):
        if at is not None:
            shown.setdefault(at, hit)
    refs = [SeedRef(*at, hit.source_uri, hit.namespace, ()) for at, hit in shown.items()]
    seeds = {_at(ref): ref for ref in await with_keys(scope.org, refs) if ref.keys}
    if not seeds:
        return [_UNEXPANDED] * len(hits)
    # a group's stored pairs to read and the rule names to skip
    groups: dict[tuple[tuple[tuple[str, str], ...], tuple[str, ...]], list[SeedRef]] = {}
    for seed in seeds.values():
        follow = follows[seed.shown_namespace]
        groups.setdefault((follow.pairs, follow.ix.derived_names), []).append(seed)
    hub_degree = settings.knowledge_links_hub_degree
    want = max(limit, hub_degree)
    terms = authority_terms(scope, req.authority)
    read: dict[SeedRef, NodeLinks] = {}
    for (pairs, skip), group in groups.items():
        for batch in disjoint(group):
            read |= await node_links(
                scope, batch, pairs, terms, want, hub_degree=hub_degree, skip=skip
            )
    ends = [nl.resolved[link.link] for nl in read.values() for link in nl.links[:limit]]
    kinds = await _kinds(
        scope.org, {(e.namespace, e.source_uri): e.tags for e in ends if not e.kind}
    )
    admitted = {at: a for at in seeds if (a := seen[at]) is not None}
    for nl in read.values():
        admitted |= _admitted(nl.links[:limit], nl)
    source_publication.retain(Proofs(scope.plan, tuple(admitted.values())))
    built = {
        at: _expansion(seed, read[seed], req, limit, follows[seed.shown_namespace].ix, kinds)
        for at, seed in seeds.items()
    }
    linked = [
        _ServedEnd(link, at, read[seed].resolved[link.link], item.edge, item.node)
        for at, seed in seeds.items()
        for link, item in zip(read[seed].links[:limit], built[at].linked, strict=True)
    ]
    await _with_entities(scope.org, linked)
    return [built.get(at, _UNEXPANDED) if at is not None else _UNEXPANDED for at in placed]


# ---- a writer's read-back of its own rows ----

OWNED_ENDS_MAX: Final = 20_000  # not a setting: a bound on one read, not a page


@dataclass(frozen=True, slots=True)
class OwnedEnd:
    """One live row a writer's class holds at an end: the item owning it, the asserter,
    the other end, the stored authority, the attributes, the revision asserted at and the
    owner head's label columns the row was written with."""

    owner_uri: str
    asserter: str
    other_address: str
    authority: Authority
    attributes: Mapping[str, str]
    asserted_revision: int
    label_set_id: int = 0
    reach_removed: tuple[str, ...] = ()


async def owned_ends(
    org: str,
    namespace: str,
    ends: Sequence[str],
    *,
    relation: str,
    direction: Literal["out", "in"],
    asserters: AsserterClass,
    authority: Authority | None = None,
    limit: int = OWNED_ENDS_MAX,
) -> dict[str, list[OwnedEnd]]:
    """The caller's own live links in `namespace` whose `direction` end is one of `ends`,
    by end: rows of `asserters` only (`item_links.owns`), at their stored authority, which
    `authority` filters. Neither another writer's rows on the same end nor the serving
    rule of an extractor's audit apply: a reader reads those through `node_links`. No
    reach check: the caller's own gate admitted `namespace` (a github source's board step
    for its own source, the code plane's closure readers for the repository's). No label
    condition: the board step rewrites or retracts rows that carry their owner head's
    label columns and serves none of them, and the closure readers (`closing._closure`)
    serve rows owned under `code:closing/`, which carry no label columns and where a
    caller's write stores no document (`document_review.refuse_reserved_address`). `limit`
    rows at most in all. ValueError for an empty class or an empty entry of one, which
    would read other writers' rows."""
    prefixes = (asserters,) if isinstance(asserters, str) else tuple(asserters)
    if not prefixes or not all(prefixes):
        raise ValueError("owned_ends: an empty asserter class reads other writers' rows")
    with query_step_tag("knowledge.links.owned_ends"):
        rows = await store.owned_end_rows(
            org,
            namespace,
            ends,
            relation=relation,
            direction=direction,
            prefixes=prefixes,
            authority=str(authority or ""),
            limit=limit,
        )
    out: dict[str, list[OwnedEnd]] = {e: [] for e in ends}
    for r in rows:
        out.setdefault(str(r["end_address"]), []).append(
            OwnedEnd(
                str(r["owner_uri"]),
                str(r["asserter"]),
                str(r["other_address"]),
                Authority(str(r["authority"])),
                dict(r["attributes"] or {}),
                int(r["asserted_revision"]),
                int(r.get("label_set_id") or 0),
                tuple(r.get("reach_removed") or ()),
            )
        )
    return out
