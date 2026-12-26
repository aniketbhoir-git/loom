"""Key outputs of source extractors (docs/guides/source-profiles.md#key-outputs): a
write that leaves the sync as its item's author keys the item's chunks with the key
outputs of the item's source profile (`key_profile`) before it takes the source's
claim (`keyed`), through the one matcher (`key_spans`) the dry run (`rows_matcher`)
and a check of stored chunk keys (`document_keys`) read too. Each reads the text a read
serves with no passage shown (`key_text`), so no key comes from a passage a read leaves
out, and a write keys its chunks at the spans' offsets in the stored text.

Keys never enter the embedding input, so a write that changes only keys reuses every
stored vector. A search that names a key kind in `kinds` keeps the sources whose
profiles declare it (`declared_key_kinds`).
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from server.core.ch import query_step_tag
from server.core.ttl_cache import MISS, TtlCache
from server.knowledge.app import item_links_write, source_profile
from server.knowledge.domain import extraction, hidden_text, item_keys, reference_rules
from server.knowledge.domain.chunking import Chunk
from server.knowledge.domain.extraction import CompiledExtractor
from server.knowledge.domain.item_keys import KeyRun, KeySpan
from server.knowledge.domain.item_links import DeriveInput, ItemRef
from server.knowledge.domain.reference_rules import Range
from server.knowledge.domain.source_profile import (
    KEYS_CLASS,
    ProfileUnreadable,
    SourceProfile,
    StoredProfile,
    class_digests,
    extractor_specs,
)
from server.knowledge.domain.sources import SYNC_WORKER_ACTOR, KnowledgeSource, json_object
from server.knowledge.store import source_rules
from server.knowledge.store.documents import DocumentRow
from server.settings import settings

# The key kinds the live profile of each source of an org declares, for the org's
# sources that declare any, by (registration namespace, name), with the id of the source
# that wrote the profile row.
type _Declaring = Mapping[tuple[str, str], tuple[str, frozenset[str]]]
_DECLARED: TtlCache[str, _Declaring] = TtlCache(
    60, name="knowledge.declared_key_kinds", maxsize=1_024
)


@dataclass(frozen=True, slots=True)
class Keyed:
    """A write's chunks with the keys of its item's profile, and the `keys` digest of that
    profile; '' for chunks no key output keyed, or keyed without a key rule this build
    does not run, so the record names no `keys` part."""

    chunks: list[Chunk]
    digest: str


@dataclass(frozen=True, slots=True)
class KeyProfile:
    """The source profile whose key outputs key a write of an item whose stored row keeps
    the sync as its author: the item as its derive names it, the profile, and the
    profile's `keys` digest, never ''."""

    item: ItemRef
    stored: StoredProfile
    digest: str


def key_spans(stored: StoredProfile, inp: DeriveInput, hidden: Sequence[tuple[int, int]]) -> KeyRun:
    """The one matcher of key outputs: the item's facts, the key matches of the profile's
    extractors with a key output over its body outside the passages it keeps (`hidden`),
    then the spans whose value fits, and the counts of what gives no key: the candidates
    in a hidden passage, the matches past the limit or whose value does not fit, and the
    extractors whose scan stopped short. ([], {}) for a profile with no key output. A
    range check reads the highest numbers in `inp.known_numbers`, as the derive's does.
    Pure: the compiled extractors and the known numbers come from `inp`, read before, so
    it runs in a worker thread."""
    extractors = [e for e in inp.extractors if e.emits_keys]
    if not extractors:
        return [], Counter()
    facts = extraction.item_facts(inp, source_profile.container_spec(stored.profile))
    matches, unmatched = extraction.key_matches(
        facts, extractors, limit=settings.knowledge_extractor_matches_per_item_max, hidden=hidden
    )
    spans, dropped = item_keys.spans_of(matches)
    return spans, dropped + unmatched


def keys_author(actor: str) -> bool:
    """Whether a write whose stored row names `actor` as its author takes its item's key
    outputs: only one that keeps the sync as the author, whom the item's derive reads."""
    return actor == SYNC_WORKER_ACTOR


@contextlib.contextmanager
def profiles_kept() -> Iterator[None]:
    """The block's `key_profile` reads keep each source's profile and each mirrored
    source's registration in the bound memos, or in fresh ones when none is bound
    (`source_profile.profiles_kept`, `item_links_write.registry_kept`): a bulk write
    reads them once for all its entries of one source."""
    with source_profile.profiles_kept(), item_links_write.registry_kept():
        yield


async def key_profile(
    org: str, namespace: str, *, actor: str, source_uri: str, tags: Sequence[str]
) -> KeyProfile | None:
    """The source profile whose key outputs key a write of the item at `source_uri` with
    `tags` in `namespace` whose stored row names `actor` as its author, as the item's
    derive reads it (`source_profile.for_item`). None, with no read, for an author that
    is not the sync (`keys_author`), and None for an item no source profile governs, for
    a profile with no key output and for one whose stored rows this build cannot decode:
    its derive fails the same way and leaves the record pending. Any other failed read
    raises, so the write fails and the sync takes the item up again: a write never
    stores unkeyed chunks under a record that names a profile with key outputs."""
    if not keys_author(actor):
        return None
    try:
        found = await source_profile.for_item(org, namespace, source_uri, tags)
    except ProfileUnreadable:
        return None
    if found is None:
        return None
    item, stored = found
    digest = class_digests(stored.profile, (KEYS_CLASS,))[KEYS_CLASS]
    return KeyProfile(item, stored, digest) if digest else None


async def keyed(
    profile: KeyProfile | None,
    *,
    tags: Sequence[str],
    title: str,
    content: str,
    metadata: Mapping[str, Any],
    chunks: list[Chunk],
    spans: Sequence[hidden_text.HiddenSpan],
) -> Keyed:
    """`chunks` with the key outputs of the item's source profile (`key_profile`;
    `item_keys.assign`) over `content` without the passages of `spans` a read leaves
    out, verified, a hidden slide or sheet among them kept in the text and giving no key
    (`key_text`), each key at its span's offsets in `content` (`_at_stored`), and the
    profile's `keys` digest, which the write's derive stamps on the item's record; with
    no profile, `chunks` as they are, digest ''. The digest is '' too when this build
    does not run an extractor of the profile with a key output (`_runs_every_key_rule`):
    the record then reads behind on `keys`, so a build that runs it keys the item again.
    The extractors with a key output, and no other, compile and match in one
    worker-thread call however short the text (`_compiled_spans`), as the derive's run,
    since a deployment's rule may scan even a short text slowly. Only a range check of a
    key output reads first, the highest number stored in the item's container
    (`_known_numbers`)."""
    if profile is None:
        return Keyed(chunks, "")
    item, stored = profile.item, profile.stored
    known = await _known_numbers(item, stored.profile)
    text = key_text(content, spans)
    inp = _key_input(
        item, stored, (), known, title=title, text=text.text, tags=tags, metadata=metadata
    )
    found, every = await asyncio.to_thread(_compiled_spans, stored, inp, _kept(text))
    digest = profile.digest if every else ""
    at = _at_stored(found, text.cuts)
    return Keyed(item_keys.assign(chunks, at) if at else chunks, digest)


def key_text(content: str, spans: Sequence[hidden_text.HiddenSpan]) -> hidden_text.Served:
    """The text key outputs read of `content`, whose verified passages are `spans`: the
    text a read serves when no person shows a passage (`hidden_text.served_spans`), so a
    passage a read leaves out gives no key and nothing around it, while a hidden slide
    or sheet stays in it and gives none (`_kept`). A person's choice is not read: it
    re-flags the stored chunks and keeps their keys, so a passage a person shows gives
    no key either, and a match across the place it was cut is read as if it were."""
    return hidden_text.served_spans(content, spans)


def _kept(text: hidden_text.Served) -> list[tuple[int, int]]:
    """The passages `text` keeps, offsets into it: they give no key."""
    return [(p.start, p.end) for p in text.passages]


def _at_stored(spans: Sequence[KeySpan], cuts: Sequence[tuple[int, int]]) -> list[KeySpan]:
    """`spans` of a served text as offsets into the stored text, which holds `cuts` that
    text leaves out (`hidden_text.stored_span`): where a write's chunks were cut."""
    if not cuts:
        return list(spans)
    return [KeySpan(s.kind, s.value, *hidden_text.stored_span(cuts, s.start, s.end)) for s in spans]


async def _known_numbers(item: ItemRef, p: SourceProfile) -> Mapping[str, int]:
    """The highest numbers a range check of a key output of `p` reads for `item`
    (`source_profile.known_numbers`, which takes those extractors and the container rule
    compiled, in a worker thread as the derive's); none, with no compile, when no key
    output checks a range under a container rule."""
    if p.container is None or not any(
        s.emits_keys and any(isinstance(v, Range) for v in s.rule.validators)
        for s in extractor_specs(p.extractors, reference_rules.default_rules())
    ):
        return {}
    loaded = await asyncio.to_thread(source_profile.compiled_extractors, p, keys=True)
    owner = item_links_write.owner_address(item.owner_uri)
    return await source_profile.known_numbers(item.org, item.namespace, p, loaded, [owner])


def _compiled_spans(
    stored: StoredProfile, inp: DeriveInput, hidden: Sequence[tuple[int, int]]
) -> tuple[list[KeySpan], bool]:
    """The key spans of `inp` (`key_spans`) under the extractors of `stored` with a key
    output, compiled here (`source_profile.compiled_extractors`), and whether this build
    runs every one of them (`_runs_every_key_rule`): a write's one worker-thread step."""
    loaded = source_profile.compiled_extractors(stored.profile, keys=True)
    spans, _ = key_spans(stored, replace(inp, extractors=loaded.compiled), hidden)
    return spans, _runs_every_key_rule(stored.profile, loaded)


def _runs_every_key_rule(p: SourceProfile, loaded: source_profile.Loaded) -> bool:
    """Whether this build runs every extractor of `p` with a key output: none of them is
    `loaded.unloaded`, as a stored rule it cannot compile is."""
    if not loaded.unloaded:
        return True
    unloaded = set(loaded.unloaded)
    specs = extractor_specs(p.extractors, reference_rules.default_rules())
    return not any(s.emits_keys and (s.origin, s.rule.id) in unloaded for s in specs)


def _key_input(
    item: ItemRef,
    stored: StoredProfile,
    extractors: Sequence[CompiledExtractor],
    known_numbers: Mapping[str, int],
    *,
    title: str,
    text: str,
    tags: Sequence[str],
    metadata: Mapping[str, Any],
) -> DeriveInput:
    """The matcher's input for `item`'s `text` under `stored`, as the item's derive
    builds it for a row the sync wrote (`writer_is_sync`)."""
    return DeriveInput(
        item=item,
        owner_address=item_links_write.owner_address(item.owner_uri),
        title=title,
        text=text,
        tags=tuple(tags),
        metadata=metadata,
        profile=stored,
        writer_is_sync=True,
        known_numbers=known_numbers,
        extractors=tuple(extractors),
    )


def rows_matcher(
    stored: StoredProfile, rows: Sequence[DocumentRow]
) -> Callable[[DeriveInput], KeyRun]:
    """`key_spans` over the key text of one of `rows` (`key_text` of its
    `hidden_text.row_spans`), as `document_keys` reads a stored row: a dry run's key
    step, which runs beside the contributors. The dry run passes each row as a read
    serves it (`source_profile._as_served`), whose key text is the stored row's, so each
    span is an offset into the text a read serves, as the dry run's matches are."""
    # An ingested file's row is left out: its chunks hold its artifact's keys, none of a
    # key output.
    by_uri = {r.source_uri: r for r in rows if not r.format}

    def run(inp: DeriveInput) -> KeyRun:
        row = by_uri.get(inp.item.owner_uri)
        if row is None:
            return [], Counter()
        text = key_text(row.content, hidden_text.row_spans(row))
        # the key text alone: `cuts` and `hidden` of the derive's input index another text
        keyed = replace(inp, text=text.text, cuts=(), hidden=())
        spans, counts = key_spans(stored, keyed, _kept(text))
        return _at_stored(spans, text.cuts), counts

    return run


def document_keys(
    stored: StoredProfile,
    extractors: Sequence[CompiledExtractor],
    row: DocumentRow,
    *,
    known_numbers: Mapping[str, int],
) -> frozenset[str]:
    """The keys `<kind>:<value>` the key outputs of `stored` give the chunks of the stored
    `row` when a write keys them as the sync's, over the text a read serves (`keyed`):
    the key outputs' keys its chunks hold once written under that profile, since each
    key reaches a chunk the insert keeps it on, none of a held value's
    (`item_keys.assign`). No key for an ingested file's row (`row.format`), whose chunks
    follow its blocks and hold only its artifact's keys, which these leave out. Pure:
    `extractors` is `source_profile.compiled_extractors(stored.profile).compiled` and
    `known_numbers` the highest numbers a range check reads
    (`source_profile.known_numbers` for the row's owner address), both read by the
    caller."""
    if row.format:
        return frozenset()
    item = ItemRef(row.org, row.namespace, row.source_uri, row.revision)
    text = key_text(row.content, hidden_text.row_spans(row))
    inp = _key_input(
        item,
        stored,
        extractors,
        known_numbers,
        title=row.title,
        text=text.text,
        tags=row.tags,
        metadata=json_object(row.metadata),
    )
    spans, _ = key_spans(stored, inp, _kept(text))
    return frozenset(s.key for s in spans)


async def declared_key_kinds(
    org: str, sources: Iterable[KnowledgeSource]
) -> Mapping[tuple[str, str], frozenset[str]]:
    """The key kinds the live profile of each of `sources` declares, by (registration
    namespace, name), from the rows its own id wrote; a source that declares none is left
    out. The org's sources whose profiles declare any are read in one statement and kept
    60 s (`_declaring`), whatever sources a caller reads, so a search's source filter
    reads them at most once a minute per replica; only those of `sources`, the ones the
    caller reads, are answered."""
    declaring = await _declaring(org)
    return {
        (s.namespace, s.name): held[1]
        for s in sources
        if (held := declaring.get((s.namespace, s.name))) is not None and held[0] == s.source_id
    }


async def _declaring(org: str) -> _Declaring:
    """The org's sources whose live profiles declare a key kind
    (`source_rules.declared_key_kinds`), kept 60 s. A profile applied on this replica
    drops the org's entry (`forget_declared`), and another replica reads a new key kind
    within 60 s. A failed read raises and keeps nothing."""
    found = _DECLARED.get(org, MISS)
    if found is not MISS:
        return found
    generation, started = _DECLARED.generation, time.monotonic()
    with query_step_tag("knowledge.source.key_kinds"):
        rows = await source_rules.declared_key_kinds(org)
    found = {(ns, name): (source_id, frozenset(kinds)) for ns, name, source_id, kinds in rows}
    _DECLARED.put(org, found, generation=generation, started=started)
    return found


def forget_declared(org: str) -> None:
    """Drop the org's declared key kinds (`declared_key_kinds`), after a profile apply."""
    _DECLARED.pop(org)
