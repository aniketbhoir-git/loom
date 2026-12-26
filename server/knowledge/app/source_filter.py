"""A search's source filter: the registered sources `sources` and `kinds` name, resolved
under the caller's reach to where their documents live and the tags that mark them.

A source name is looked up among the active sources of the namespaces the search reads,
and nowhere else, so a name that does not exist and one in a namespace the caller cannot
read get the same refusal (`errors.unknown_source`), whose suggestions are ranked over
the readable names alone; an inactive source is refused as a missing one. A kind that the
profile of such a source declares in a key output is a key kind: it keeps the sources
that declare it, and the chunks of theirs that hold one of its keys
(`SourceSelection.key_kinds`). A kind that no readable source has, as its kind or as a
key kind, selects nothing and is not refused. A source's documents carry
`source:<name>` in its own namespace and `source-id:<id>` in its namespace's live mirror
(`sources.home`). A registry row names no mirror, so the live mirrors of the selected
mirrored sources' namespaces are read once, as the sync reads them
(`mirrors.homed_all`). The filter keeps a row whose namespace and one of whose tags
make such a pair: a name is unique only in its namespace, so a tag alone would keep
another namespace's source of that name. No source name reaches a statement. A source a
worker paused is still selected: pausing stops its syncs, not its documents.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from server.core.errors import refuse_unknown_source
from server.knowledge.app import key_outputs, mirrors
from server.knowledge.domain.sources import ROW_KINDS, KnowledgeSource, has_home, home
from server.knowledge.store import sources as store


@dataclass(frozen=True)
class SourceSelection:
    """The sources a search keeps documents of: active, in namespaces the caller reads."""

    sources: tuple[KnowledgeSource, ...]
    # Where their documents live and the tag that marks them there, one (namespace, tag)
    # per source, sorted (`sources.home`); empty selects no document.
    homes: tuple[tuple[str, str], ...]
    # The namespaces they are registered on.
    namespaces: frozenset[str]
    # The key kinds among the request's `kinds`, in the order sent: a kept chunk holds
    # one of their keys with a term of the query (`exact_keys.kind_keys`). Empty = no
    # such filter.
    key_kinds: tuple[str, ...] = ()

    @classmethod
    def of(
        cls, sources: Iterable[KnowledgeSource], key_kinds: Sequence[str] = ()
    ) -> SourceSelection:
        """The selection of `sources`, with where each one's documents live, under the
        key kinds `key_kinds`."""
        chosen = tuple(sources)
        homes = sorted({home(s) for s in chosen if has_home(s)})
        return cls(chosen, tuple(homes), frozenset(s.namespace for s in chosen), tuple(key_kinds))

    def named(self) -> frozenset[tuple[str, str]]:
        """The `(namespace, name)` of each source selected."""
        return frozenset((s.namespace, s.name) for s in self.sources)

    def within(self, namespaces: Iterable[str]) -> SourceSelection:
        """The selection less its sources registered outside `namespaces`, the ones a
        search reads: a source past its namespace limit binds no home and is not judged
        in its coverage."""
        searched = set(namespaces)
        if self.namespaces <= searched:
            return self
        kept = (s for s in self.sources if s.namespace in searched)
        return SourceSelection.of(kept, self.key_kinds)


async def resolve(
    org: str,
    readable: Sequence[str],
    *,
    sources: Sequence[str],
    kinds: Sequence[str],
    refuse: bool = True,
) -> SourceSelection | None:
    """The active sources of `readable` that `sources` and `kinds` name, both holding;
    None when neither is sent. Only the named sources are read, or with no name those of
    the kinds sent, or every readable one when a kind sent is no kind a source row
    carries (`reads_key_kinds`), since it may be a key kind one of them declares
    (`_kept`), read from their profiles (`key_outputs.declared_key_kinds`). The first
    name of `sources` that no readable active source has is refused, before any other
    read; with `refuse` off it selects nothing, as on a later page of a listing, which
    serves what is left and says the listing changed. A mirrored source keeps the copies
    in its namespace's live mirror; in a namespace with none it holds no copy to keep."""
    if not sources and not kinds:
        return None
    keyed = reads_key_kinds(kinds)
    if not sources and not keyed:
        found = await store.selectable_sources_in(org, readable, kinds=kinds)
        return SourceSelection.of(await mirrors.homed_all(org, found))
    # A name is judged whatever its kind, so the kinds narrow the named sources after.
    found = await store.selectable_sources_in(org, readable, names=sources)
    if sources and refuse:
        await _refuse_unknown(org, readable, sources, {s.name for s in found})
    declared = await key_outputs.declared_key_kinds(org, found) if keyed else {}
    kept, key_kinds = _kept(found, kinds, declared)
    return SourceSelection.of(await mirrors.homed_all(org, kept), key_kinds)


def reads_key_kinds(kinds: Sequence[str]) -> bool:
    """Whether `kinds` may name a key kind, so the selected sources' declared key kinds
    are read: one of them is no kind a source row carries (`sources.ROW_KINDS`), which a
    key kind never takes (`profile_key_kind_reserved`)."""
    return not ROW_KINDS.issuperset(kinds)


def _kept(
    found: Sequence[KnowledgeSource],
    kinds: Sequence[str],
    declared: Mapping[tuple[str, str], frozenset[str]],
) -> tuple[list[KnowledgeSource], tuple[str, ...]]:
    """The sources of `found` that `kinds` keep, and the key kinds among `kinds`: those
    the profile of a source of `found` declares (`declared`, by namespace and name), each
    keeping the sources that declare it. Every other kind, and a kind a source row
    carries whatever a profile declares, is a source kind, keeping the sources of that
    kind. Sent both, a source must hold both."""
    every = frozenset[str]().union(*declared.values()) - ROW_KINDS
    key_kinds = tuple(dict.fromkeys(k for k in kinds if k in every))
    of_kind = {k for k in kinds if k not in every}
    declaring = {source for source, held in declared.items() if not held.isdisjoint(key_kinds)}
    kept = [
        s
        for s in found
        if (not of_kind or s.kind in of_kind)
        and (not key_kinds or (s.namespace, s.name) in declaring)
    ]
    return kept, key_kinds


async def _refuse_unknown(
    org: str, readable: Sequence[str], sources: Sequence[str], known: set[str]
) -> None:
    """Refuse the first name of `sources` not in `known`, with the readable names close
    to it, which only a refusal reads."""
    if any(name not in known for name in sources):
        refuse_unknown_source(sources, known, among=await store.active_names_in(org, readable))


async def selectable(org: str, readable: Sequence[str]) -> tuple[KnowledgeSource, ...]:
    """Every active source of `readable`, each mirrored one homed in its namespace's live
    mirror (`mirrors.homed_all`), for a caller that selects from them for several filters
    (`select`) and reads them once."""
    return await mirrors.homed_all(org, await store.selectable_sources_in(org, readable))


def select(
    found: Sequence[KnowledgeSource],
    *,
    sources: Sequence[str],
    kinds: Sequence[str],
    declared: Mapping[tuple[str, str], frozenset[str]] | None = None,
) -> SourceSelection:
    """The sources of `found` (`selectable`) that `sources` and `kinds` name, as `resolve`
    selects them: a kind the profile of one of them declares is a key kind (`declared`,
    `key_outputs.declared_key_kinds` of `found`, which the caller reads when
    `reads_key_kinds`). The first name of `sources` that none of `found` has is refused,
    with the names close to it."""
    refuse_unknown_source(sources, {s.name for s in found})
    named = set(sources)
    kept, key_kinds = _kept(
        [s for s in found if not named or s.name in named], kinds, declared or {}
    )
    return SourceSelection.of(kept, key_kinds)


__all__ = ["SourceSelection", "reads_key_kinds", "resolve", "select", "selectable"]
