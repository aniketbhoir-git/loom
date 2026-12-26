"""A search's link filters as the documents its legs keep or leave out
(docs/architecture/links.md#filters).

`linked_to` keeps the documents a visible link reaches from the item it names, and
`not_linked` leaves out each candidate document that holds a visible link of its
relations. Both read links as a links read serves them (`item_links_read.node_links`),
under the one authority rule: a link counts only when the reader reads the item that
asserts it and both its ends, so a link an unreadable item asserts neither keeps nor
leaves out a document, and no refusal counts one. A search compiles them once, before
any leg reads, and refuses past a bound rather than filter part of what it names: past
`knowledge_links_traverse_max_nodes` links of the item or candidates holding one, or
past the candidates one `not_linked` reads, it answers 422 with the narrowing to send.
When the finding records cannot be read, a link with a finding at an end or owned by one
counts for neither filter, and `degraded` names `knowledge: finding_records_unread`. A
copy of a source past the withhold bound (`copy_freshness`) is no candidate, as no leg
reads it; one whose stamps could not be read is, as a leg that reads them later may serve
it. A later page of the search reads the links of the documents it serves again alone.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

from server.core.ch import caller_shaped, plain_reads, query_tag
from server.core.errors import ValidationError
from server.core.instances import fleet_at_cached
from server.core.tag_sql import exact_tag_filter
from server.identity.app.namespace_ontology import load_relations
from server.identity.domain.relations import RelationIndex
from server.knowledge.api.models_knowledge import KnowledgeSearchInput
from server.knowledge.api.models_links import LinkedTo, NotLinked
from server.knowledge.app import copy_freshness, item_links_read
from server.knowledge.app.item_links_read import Address, LinkScope, SeedRef
from server.knowledge.app.readable import readable_named
from server.knowledge.app.source_filter import SourceSelection
from server.knowledge.domain.addresses import canonical, strip_mirror
from server.knowledge.domain.date_range import date_filters
from server.knowledge.domain.item_links import LINK_STORE_MIGRATION, AuthorityTerms
from server.knowledge.domain.source_links import document_addresses
from server.knowledge.store import item_links as store
from server.settings import LINK_NODES_MAX_SETTING, settings

# not a setting: candidates read per page
WITNESS_CANDIDATES: Final = 1_000
# not a setting: pages one filter reads
WITNESS_PAGES_MAX: Final = 20
# What a search past a bound narrows by.
NARROW: Final = "kinds, sources, tags, uri_prefix or dates"

Direction = Literal["out", "in", "both"]


@dataclass(frozen=True, slots=True)
class LinkFilterTerms:
    """A search's link filters as the documents they keep and leave out, each
    `(namespace, source_uri)` as stored: a mirrored copy under its mirror and its own
    address."""

    # `linked_to`: the documents a visible link reaches; () keeps none; None = no such
    # filter.
    linked: tuple[Address, ...] | None = None
    # `not_linked`: the candidates holding a visible link; () leaves none out.
    unlinked: tuple[Address, ...] = ()

    def __deepcopy__(self, memo: dict[int, object]) -> LinkFilterTerms:
        # Immutable: a deep copy of the input it rides on shares it rather than copying
        # up to two node caps of addresses.
        return self


async def compile_link_filters(
    input: KnowledgeSearchInput,
    namespaces: Sequence[str],
    selection: SourceSelection | None,
    *,
    among: Collection[Address] | None = None,
) -> LinkFilterTerms:
    """`input`'s link filters over the documents its search reads, of `namespaces` and
    the sources `selection` keeps. A relation the addressed namespace's registry does not
    know, or an address no link can name, is refused before any link read. An item the
    caller cannot read, or none at `linked_to`'s address, reaches nothing, as one with no
    links does. A row stored under a derived rule's name of the addressed namespace is no
    link: a rule's links are computed at read, so a filter naming one matches none. With
    `among`, the documents a later page of the search serves again, `not_linked` reads
    their links alone, under no bound: the page's first answer kept them under the
    bounds."""
    lt, nl = input.linked_to, input.not_linked
    if lt is None and nl is None:
        return LinkFilterTerms()
    with query_tag("knowledge.links.filter"), plain_reads():
        # Refused before any link read.
        ix = await load_relations(input.org, input.namespace)
        if lt is not None:
            _check_address(lt.address)
        lt_pairs = _pairs(ix, lt, "linked_to")
        nl_pairs = _pairs(ix, nl, "not_linked")
        skip = ix.derived_names
        if among is not None:
            # A later page reads the links of the documents it serves again, in their
            # namespaces whatever its source filter selects now.
            namespaces = sorted({*namespaces, *(ns for ns, _ in among)})
        elif selection is not None and not selection.homes:
            namespaces = []  # the source filter selects no document to search
        # Before every live replica reads the link tables no link exists.
        if not namespaces or not await fleet_at_cached(LINK_STORE_MIGRATION):
            return LinkFilterTerms(None if lt is None else ())
        scope = await item_links_read.scope_for(input.org, input.namespace, also=namespaces)
        limit = settings.knowledge_links_traverse_max_nodes
        linked = None
        if lt is not None:
            linked = await _linked_to(input, scope, lt, lt_pairs, skip, limit)
        unlinked: tuple[Address, ...] = ()
        if nl is not None and among is not None:
            unlinked = await _holding_among(scope, nl, nl_pairs, skip, among)
        elif nl is not None:
            candidates = _candidates(input, scope, namespaces, selection)
            unlinked = await _not_linked(scope, nl, nl_pairs, skip, candidates, limit)
    return LinkFilterTerms(linked, unlinked)


def _pairs(
    ix: RelationIndex, sent: LinkedTo | NotLinked | None, field: str
) -> list[tuple[str, str]]:
    """The stored `(relation, direction)` pairs filter `field` reads: [] for every
    relation, or for no filter."""
    if sent is None:
        return []
    return item_links_read.stored_pairs(
        ix, sent.relations, sent.direction, field=f"{field}.relations"
    )


def _check_address(address: str) -> None:
    try:
        canonical(address)
    except ValueError:
        raise ValidationError(
            "linked_to.address is not an address a link can name: send an item's address "
            "as a search hit or a graph node names it",
            reason="link_filter_address",
            field="linked_to.address",
        ) from None


async def _item_namespace(input: KnowledgeSearchInput, lt: LinkedTo) -> str | None:
    """The namespace `linked_to` reads its item in: the addressed one when unset, else
    the one it names (`@me` the caller's personal collection), gated as a read of its
    own; None for one the caller may not read."""
    if lt.namespace is None:
        return input.namespace
    read, _ = await readable_named(input.org, input.namespace, [lt.namespace])
    return read[0] if read else None


def _past_nodes(field: str, what: str, narrow: str, limit: int) -> ValidationError:
    return ValidationError(
        f"{field}: {what} than one filter reads ({limit}, setting {LINK_NODES_MAX_SETTING}); "
        f"{narrow}, or ask a platform admin to raise the setting",
        reason="limit_exceeded",
        field=field,
        setting=LINK_NODES_MAX_SETTING,
        limit=limit,
    )


async def _linked_to(
    input: KnowledgeSearchInput,
    scope: LinkScope,
    lt: LinkedTo,
    pairs: Sequence[tuple[str, str]],
    skip: Sequence[str],
    limit: int,
) -> tuple[Address, ...]:
    """The live documents the visible links of the item at `lt.address` reach, none
    stored under a relation `skip` names, each the copy the read resolved its end to. The
    item's namespace widens `scope` for this read alone, so the links `not_linked` counts
    do not depend on it. More than `limit` links refuse; an entity end is no document."""
    at = await _item_namespace(input, lt)
    if at is None:
        return ()
    if at not in scope.namespaces:
        also = {*scope.namespaces, at}
        scope = await item_links_read.scope_for(scope.org, input.namespace, also=also)
    forms = [(at, form) for form in document_addresses(lt.address)]
    seeds, _ = await item_links_read.seed_refs(scope, forms)
    if not seeds:
        return ()
    seed = seeds[0]
    terms = item_links_read.authority_terms(scope, lt.authority)
    got = (
        await item_links_read.node_links(
            scope,
            [seed],
            pairs,
            terms,
            limit,
            hub_degree=settings.knowledge_links_hub_degree,
            skip=skip,
            direction=lt.direction,
        )
    )[seed]
    if len(got.links) > limit:
        raise _past_nodes(
            "linked_to", "the item has more links", "name relations or a direction", limit
        )
    reached = (got.resolved.get(link.link) for link in got.links)
    return tuple(
        sorted({(end.namespace, end.source_uri) for end in reached if end and end.state == "live"})
    )


def _candidates(
    input: KnowledgeSearchInput,
    scope: LinkScope,
    namespaces: Sequence[str],
    selection: SourceSelection | None,
) -> store.CandidateFilter:
    """The documents `input`'s legs may read, a superset: those of `namespaces` and of
    the mirrors that hold copies of sources registered there, under the filters a
    document row answers as its chunks do, its date bounds as the legs read them."""
    mirrors = {m for (m, _), registered in scope.plan.sources.items() if registered in namespaces}
    return store.CandidateFilter(
        namespaces=tuple(sorted({*namespaces, *mirrors})),
        source_homes=selection.homes if selection is not None else (),
        tags=exact_tag_filter(input.tags, every=input.tags_every, exclude=input.exclude_tags),
        uri_prefixes=tuple(input.uri_prefix),
        **date_filters(input),
    )


async def _not_linked(
    scope: LinkScope,
    nl: NotLinked,
    pairs: Sequence[tuple[str, str]],
    skip: Sequence[str],
    candidates: store.CandidateFilter,
    limit: int,
) -> tuple[Address, ...]:
    """The candidates the reader may read that hold a visible link of `pairs`, none
    stored under a relation `skip` names. Every candidate is read before any link, so a
    search past the candidates one filter reads refuses at the cost of those reads alone;
    their links are read a page of whole candidates at a time, and more than `limit`
    candidates holding one refuse rather than leave out part of them. When the finding
    records cannot be read, a link with a finding at an end or owned by one counts for
    neither filter (`findings.resolve_records`)."""
    terms = item_links_read.authority_terms(scope, nl.authority)
    held = await copy_freshness.withheld(scope.org, candidates.namespaces)
    holding: set[Address] = set()
    for rows in await _candidate_pages(scope.org, candidates, held.past_bound_only().sql):
        holding |= await _holding(scope, rows, pairs, skip, terms, nl.direction)
        if len(holding) > limit:
            raise _past_nodes(
                "not_linked",
                "more documents hold such a link",
                f"narrow the search by {NARROW}",
                limit,
            )
    return tuple(sorted(holding))


async def _holding_among(
    scope: LinkScope,
    nl: NotLinked,
    pairs: Sequence[tuple[str, str]],
    skip: Sequence[str],
    among: Collection[Address],
) -> tuple[Address, ...]:
    """Those of `among` the reader may read that hold a visible link of `pairs` now, none
    stored under a relation `skip` names."""
    heads = await item_links_read.head_rows(scope.org, among)
    terms = item_links_read.authority_terms(scope, nl.authority)
    held = await _holding(scope, list(heads.values()), pairs, skip, terms, nl.direction)
    return tuple(sorted(held))


async def _candidate_pages(
    org: str, candidates: store.CandidateFilter, exclude: Callable[[dict[str, Any]], str]
) -> list[list[dict[str, Any]]]:
    """Every candidate of `candidates` in key order, less the copies `exclude` leaves
    out, WITNESS_CANDIDATES a page. One past WITNESS_PAGES_MAX pages refuses, read by a
    page of one."""
    pages: list[list[dict[str, Any]]] = []
    after: Address = ("", "")
    for page in range(WITNESS_PAGES_MAX + 1):
        past = page == WITNESS_PAGES_MAX
        with caller_shaped(narrow=NARROW):
            rows = await store.witness_candidates(
                org, candidates, after=after, n=1 if past else WITNESS_CANDIDATES, exclude=exclude
            )
        if rows and past:
            raise ValidationError(
                f"not_linked: the search has more than {WITNESS_PAGES_MAX * WITNESS_CANDIDATES} "
                f"candidate documents, more than one filter reads; narrow it by {NARROW}",
                reason="link_filter_candidates",
                field="not_linked",
            )
        if rows:
            pages.append(rows)
        if len(rows) < WITNESS_CANDIDATES:
            break
        after = (str(rows[-1]["namespace"]), str(rows[-1]["source_uri"]))
    return pages


async def _holding(
    scope: LinkScope,
    rows: Sequence[Mapping[str, Any]],
    pairs: Sequence[tuple[str, str]],
    skip: Sequence[str],
    terms: AuthorityTerms,
    direction: Direction,
) -> set[Address]:
    """The candidates of `rows` the reader may read that hold a visible link of `pairs`,
    none stored under a relation `skip` names: each a seed of `node_links`, which stops
    it at its first."""
    readable = await item_links_read.visible(scope.org, scope, rows)
    refs: list[SeedRef] = []
    for row in rows:
        ns, uri = str(row["namespace"]), str(row["source_uri"])
        if (ns, uri) in readable:
            refs.append(SeedRef(ns, uri, strip_mirror(uri, list(row.get("tags") or ())), ns, ()))
    if not refs:
        return set()
    seeds = [ref for ref in await item_links_read.with_keys(scope.org, refs) if ref.keys]
    hub_degree = settings.knowledge_links_hub_degree
    found: set[Address] = set()
    # Copies of one address are each their own seed, read in separate calls: a links read
    # gives a key's rows to one seed, and copies of one address share its key.
    for part in item_links_read.disjoint(seeds):
        got = await item_links_read.node_links(
            scope, part, pairs, terms, 0, hub_degree=hub_degree, skip=skip, direction=direction
        )
        found |= {(s.namespace, s.source_uri) for s in part if got[s].links}
    return found
