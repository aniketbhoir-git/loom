"""Source link profiles (docs/guides/source-profiles.md): the one loader of a source's
stored profile, its check against the namespace's relation registry and the limits, a
namespace admin's change under the sources lease, the preview of a change over a stable
sample of the source's stored items, read as the caller may read them, and the
profile's reference extractors, facet and strip rules as the derive and the sync run
them (`compiled_extractors`, `extraction_contributor`, `known_numbers`,
`compiled_facets`, `strip_of`).

A profile is stored under the source's registration namespace, never a mirror, as rows
of the rules table under the source's id, of the kinds `source_profile.RUN_KINDS` names.
A change is a patch: each top-level key sent replaces that part of the stored profile, a
key left out keeps it, so a build never clears a kind its caller did not send, and the
rows and profile-row keys of kinds this build does not run are written back as they
were."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import Counter
from collections.abc import (
    AsyncGenerator,
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
    Set,
)
from contextvars import ContextVar
from dataclasses import dataclass, replace
from itertools import batched
from typing import TYPE_CHECKING, Any, Final

from server.auth import field_access, machines
from server.core import grant_cache, instances
from server.core.caller_regex import compile_caller_regex
from server.core.ch import get_client, query_step_tag, sequential_reads
from server.core.datetimes import utc_now
from server.core.errors import PreconditionFailedError, ValidationError
from server.core.field_classes import Declaration, check_defined, facet_origin
from server.core.listed_names import quoted_name
from server.core.ttl_cache import MISS, TtlCache
from server.identity.app.namespace_ontology import load_relations
from server.identity.domain import relations
from server.identity.domain.relations import RelationIndex
from server.knowledge.api.models_sources import (
    PreviewBackfill,
    PreviewBlock,
    PreviewFacet,
    PreviewItem,
    PreviewKey,
    PreviewLink,
    PreviewMatch,
    PreviewStrip,
    ProfileAnswer,
    ProfilePreview,
)
from server.knowledge.app import (
    anchoring,
    copy_freshness,
    facet_dictionaries,
    field_masking,
    hidden_reads,
    source_publication,
)
from server.knowledge.domain import (
    extraction,
    facets,
    hidden_text,
    kinds,
    link_checks,
    machine_blocks,
    reference_rules,
    unfurl,
)
from server.knowledge.domain import source_profile as profiles
from server.knowledge.domain import sources as domain
from server.knowledge.domain.addresses import (
    PERSON_KIND,
    endpoint_token,
    is_person_address,
    strip_mirror,
)
from server.knowledge.domain.extraction import (
    KEY_CAPPED,
    KEY_HIDDEN,
    KEY_READ_IN_PART,
    CompiledExtractor,
    ContainerSpec,
)
from server.knowledge.domain.item_keys import KEY_KIND_CHARS_MAX, KEY_TOO_LONG, KeyRun, KeySpan
from server.knowledge.domain.item_links import (
    INVALIDS,
    REFUSALS,
    Contribution,
    DeriveInput,
    ItemRef,
    LinkAssertion,
    LiveRow,
)
from server.knowledge.domain.kinds import github
from server.knowledge.domain.reference_rules import ReferenceRule
from server.knowledge.domain.source_profile import (
    BoilerplateRule,
    DefaultExtractor,
    ExtractorSpec,
    SourceProfile,
    StoredProfile,
)
from server.knowledge.domain.sources import KnowledgeSource
from server.knowledge.store import documents as documents_store
from server.knowledge.store import item_derive as item_derive_store
from server.knowledge.store import link_audits as link_audit_store
from server.knowledge.store import source_rules
from server.knowledge.store import sources as sources_store
from server.knowledge.store.documents import DocumentRow
from server.memory.app.log_once import LogOnce
from server.memory.app.provenance import writer_actor
from server.memory.app.read_receipts import note_document
from server.memory.domain.provenance import fenced_class
from server.observability import audit
from server.observability.metrics import record_extractor_matches
from server.settings import settings

if TYPE_CHECKING:
    from server.knowledge.app.item_links_write import Owned

log = logging.getLogger("loom.knowledge.source_profile")

AUDIT_EVENT: Final = "knowledge.source.profile_changed"
# The refusal of a profile change, on an add or an update, to a caller who is no
# namespace admin.
ADMIN_REASON: Final = "a namespace administrator changes a source's profile"
# not a setting: the readable stored items one preview reads, from twice as many drawn
PREVIEW_ITEMS: Final = 200
# not a setting: the items one read and one plan of a preview take
_PREVIEW_CHUNK: Final = 20
# not a setting: the items a preview answer lists
PREVIEW_LISTED: Final = 50
# not a setting: the links of each side a listed item shows
PREVIEW_LINKS: Final = 20
# not a setting: the matches a listed item shows
PREVIEW_MATCHES_PER_ITEM: Final = 10
# The profile keys a change sends that check its extractors again (`validate_all`).
EXTRACTOR_KEYS: Final = frozenset({"extractors", "container"})
# not a setting: the keys a listed item shows
PREVIEW_KEYS_PER_ITEM: Final = 20
# not a setting: the facet values a listed item shows, added and removed ones first
PREVIEW_FACETS_PER_ITEM: Final = 50
# not a setting: the passages stripped, and the blocks read, a listed item shows
PREVIEW_STRIPS_PER_ITEM: Final = 20
PREVIEW_BLOCKS_PER_ITEM: Final = 20
# not a setting: the characters of a stripped passage a preview quotes
PREVIEW_STRIP_EXCERPT: Final = 80
# The placeholder ends a field rule's relation is checked with.
_FROM, _TO = "profile:from", "profile:to"
# Counts that say how a link was stored or a range check or scan went, not that one was
# dropped.
_STORED_AS: Final = frozenset({"signature_stripped", "range_unchecked", extraction.READ_IN_PART})
# The sources, by profile digest, whose extractors this build does not run were logged.
_UNLOADABLE_LOGGED = LogOnce()
# The facet rule digests whose patterns this build cannot compile were logged.
_FACETS_UNLOADABLE_LOGGED = LogOnce()
# Each profile's compiled facet patterns and map lookups by the digest of its facet
# rules of every kind (`facets_digest`); equal profiles share one entry.
_FACET_COMPILED: TtlCache[str, Mapping[str, Any]] = TtlCache(
    3600, name="knowledge.facets.compiled", maxsize=512
)
# Each profile's compiled strip patterns by the digest of its strip rules; equal
# profiles share one entry.
_BOILERPLATE: TtlCache[str, Mapping[str, Any]] = TtlCache(
    3600, name="knowledge.boilerplate.compiled", maxsize=512
)
# Each source's strip rules as a read outside a sync pass takes them, by (org,
# registration namespace, name, source id); None for one that strips nothing. A profile
# change reaches those reads within READ_STRIP_S.
READ_STRIP_S: Final = 60  # not a setting: how long a fresh read keeps a source's strip rules
_READ_STRIPS: TtlCache[tuple[str, str, str, str], Strip | None] = TtlCache(
    READ_STRIP_S, name="knowledge.boilerplate.read", maxsize=4096
)
# The unreadable profile rows a strip logged, by (source id, row): a pass over a source
# whose profile a later release wrote logs it once an hour, not once a write.
_STRIP_UNREAD: TtlCache[tuple[str, str], bool] = TtlCache(
    3600, name="knowledge.boilerplate.unread", maxsize=1_024
)
# The highest number stored under a container prefix, by (org, namespace, prefix,
# container pattern); 0 when none is.
_KNOWN: TtlCache[tuple[str, str, str, str], int] = TtlCache(
    300, name="knowledge.extractors.known", maxsize=4096
)

# Each source's stored profile by (org, registration namespace, name), with the source id
# whose rows it was read from.
type ProfileMemo = dict[tuple[str, str, str], tuple[str, StoredProfile]]
# The profiles read once a sync pass or a worker's turn (`pass_profiles`).
_PASS: ContextVar[ProfileMemo | None] = ContextVar("source_profiles", default=None)


@contextlib.contextmanager
def pass_profiles(memo: ProfileMemo) -> Iterator[None]:
    """The block's profile reads, a sync pass's or a worker turn's puts', keep each
    source's profile in `memo`: a change applied while one is held is read once a fresh
    memo is bound."""
    token = _PASS.set(memo)
    try:
        yield
    finally:
        _PASS.reset(token)


@contextlib.contextmanager
def profiles_kept() -> Iterator[None]:
    """The block's profile reads kept in the bound memo (`pass_profiles`), or in a fresh
    one when none is bound."""
    if _PASS.get() is not None:
        yield
        return
    with pass_profiles({}):
        yield


# ---- reading ----


async def read_profile_rows(
    org: str, namespace: str, names: Sequence[str]
) -> dict[str, list[dict[str, Any]]]:
    """The live profile rows of the kinds this build runs of each source among `names`
    in `namespace`, by source name: one statement per batch of sources
    (`source_rules.profile_rows`)."""
    out: dict[str, list[dict[str, Any]]] = {n: [] for n in names}
    for row in await source_rules.profile_rows(org, namespace, names, profiles.RUN_KINDS):
        out.setdefault(str(row["source_name"]), []).append(row)
    return out


def _own(row: Mapping[str, Any], source_id: str) -> bool:
    """Whether `source_id` wrote `row`. A source's profile is the rows of its own id, as
    its exclusion rules are (`source_rules.decoded`): rows a retired source left under its
    name are no later source's, which starts from the defaults."""
    return str(row.get("source_id") or "") == source_id


def _of(rows: Iterable[Mapping[str, Any]], source_id: str) -> list[Mapping[str, Any]]:
    """The rows one source id wrote (`_own`)."""
    return [r for r in rows if _own(r, source_id)]


def stored_of(rows: Iterable[Mapping[str, Any]], source_id: str) -> StoredProfile:
    """The profile the rows of one source id hold (`_of`), from `read_profile_rows`: the
    defaults at version 0 while it wrote none. Raises `ProfileUnreadable`."""
    return profiles.decode(_of(rows, source_id))


async def _registered(org: str, keys: Sequence[tuple[str, str]]) -> dict[tuple[str, str], str]:
    """The id each (namespace, name) of `keys` is registered under now, active or not:
    one statement."""
    found = await sources_store.source_kinds(org, keys, ())
    return {(ns, name): source_id for ns, name, source_id, _ in found}


async def for_sources(
    org: str,
    keys: Iterable[tuple[str, str]],
    *,
    ids: Mapping[tuple[str, str], str] | None = None,
) -> dict[tuple[str, str], StoredProfile]:
    """The profile of each (registration namespace, source name) of `keys`: the one a
    derive of its items applies and `behind` compares their records with, from the rows
    of the source's own id (`_of`). That id is the one `ids` gives, else the one the name
    is registered under now, read for the keys that hold rows alone. One statement per
    namespace, memoised in the bound memo (`pass_profiles`); a key with no rows of its id
    reads the defaults. A memoised profile serves a key whose id `ids` does not give or
    gives as the one it was read for. ProfileUnreadable for a row that does not decode,
    so nothing is derived under it; a failed read raises as the store raised it, so a
    retry may pass."""
    memo = _PASS.get()
    given = ids or {}
    found: dict[tuple[str, str], StoredProfile] = {}
    missing: dict[str, list[str]] = {}
    for ns, name in sorted(set(keys)):
        held_id, stored = (memo or {}).get((org, ns, name), ("", None))
        if stored is not None and given.get((ns, name), held_id) == held_id:
            found[(ns, name)] = stored
        else:
            missing.setdefault(ns, []).append(name)
    if not missing:
        return found
    held: dict[tuple[str, str], list[dict[str, Any]]] = {}
    owners = dict(ids or {})
    with query_step_tag("knowledge.source.profile"):
        for ns, names in missing.items():
            by_name = await read_profile_rows(org, ns, names)
            held.update({(ns, name): by_name[name] for name in names})
        if unknown := [k for k, rows in held.items() if rows and k not in owners]:
            owners.update(await _registered(org, unknown))
    for k, rows in held.items():
        owner = owners.get(k, "")
        found[k] = profiles.decode(_of(rows, owner))
        if memo is not None:
            memo[(org, *k)] = (owner, found[k])
    return found


@dataclass(frozen=True, slots=True)
class KindRules:
    """What a derive applies to an item of a source of one kind: the source's profile with
    the kind's default rules (`applied`), and the kind's own derive (`derive`; None for a
    kind without one, and before its gate)."""

    applied: StoredProfile
    derive: Callable[[DeriveInput], Contribution] | None = None


async def kind_gate(kind: str) -> bool | None:
    """Whether a derive of an item of a source of `kind` applies the kind's default link
    rules and runs its own derive (`kind_rules`): True for a kind without a gate
    (`KindSpec.links_gate`) and once every live replica runs it, False while one does
    not, and None while the fleet cannot be read (`fleet_state_cached`), when nothing of
    the kind is derived: a derive under either answer would retract the links and aliases
    the other asserts. A caller reads it once and gives that answer to `kind_rules`."""
    spec = kinds.spec(kind)
    if spec is None or not spec.links_gate:
        return True
    return await instances.fleet_state_cached(spec.links_gate)


async def kind_gates(source_kinds: Iterable[str]) -> dict[str, bool | None]:
    """The gate of each of `source_kinds` (`kind_gate`), read once a kind."""
    return {kind: await kind_gate(kind) for kind in set(source_kinds)}


def applied_profile(stored: StoredProfile, kind: str, *, links: bool) -> StoredProfile:
    """`stored` as a derive applies it to an item of a source of `kind`, with the kind's
    default rules (`KindSpec.default_profile`, `source_profile.with_defaults`): the
    profile the records' digests are compared with. `links` is the kind's gate
    (`kind_gate`): without it only the default facet rules apply, and the stored backport
    rules are left out, so the class digests are those a build before the gate
    computes."""
    spec = kinds.spec(kind)
    if spec is None:
        return stored
    if not links and stored.profile.backports:
        stored = replace(stored, profile=stored.profile.model_copy(update={"backports": []}))
    return profiles.with_defaults(stored, spec.default_profile, links=links)


def kind_rules(stored: StoredProfile, kind: str, *, links: bool) -> KindRules:
    """The profile a derive applies to an item of a source of `kind` (`applied_profile`)
    and, with `links`, the kind's own derive (`KindSpec.derive_extra`), built here for
    that profile, on the event loop, for a wave that derives: a caller that compares
    digests alone reads `applied_profile`, which builds none."""
    applied = applied_profile(stored, kind, links=links)
    spec = kinds.spec(kind)
    derive = spec.derive_extra(applied.profile) if links and spec and spec.derive_extra else None
    return KindRules(applied, derive)


async def read(src: KnowledgeSource) -> StoredProfile:
    """The source's profile (`for_sources`), the defaults at version 0 while none is
    stored."""
    key = (src.namespace, src.name)
    return (await for_sources(src.org, [key], ids={key: src.source_id}))[key]


async def read_org(org: str, sources: Sequence[KnowledgeSource]) -> dict[str, StoredProfile]:
    """The profile `read` answers for each of `sources`, sources of one org across its
    namespaces, by source id: from the rows of its own id, in one statement for them all
    (`source_rules.org_profile_rows`), never one a source. A source whose rows this build
    cannot decode is left out, and counted in one log line; a failed read raises as the
    store raised it."""
    pairs = sorted({(s.namespace, s.name) for s in sources})
    if not pairs:
        return {}
    with query_step_tag("knowledge.source.profile"):
        rows = await source_rules.org_profile_rows(org, pairs, profiles.RUN_KINDS)
    held: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        held.setdefault((str(r["namespace"]), str(r["source_name"])), []).append(r)
    out: dict[str, StoredProfile] = {}
    unreadable = 0
    for s in sources:
        try:
            out[s.source_id] = stored_of(held.get((s.namespace, s.name), []), s.source_id)
        except profiles.ProfileUnreadable:
            unreadable += 1
    if unreadable:
        log.warning("source profiles in %s unreadable: %d sources", org, unreadable)
    return out


async def for_item(
    org: str, namespace: str, source_uri: str, tags: Sequence[str]
) -> tuple[ItemRef, StoredProfile] | None:
    """The owner reference and the profile a derive of a sync's item at `source_uri`
    with `tags` in `namespace` reads (`item_links_write.item_source`, then
    `for_sources`), so the write path keys its chunks under the profile the derive and a
    stored-keys check read; None for an item no source profile governs. Raises as
    `for_sources` does."""
    # Imported here: the link writer imports this module.
    from server.knowledge.app import item_links_write

    found = await item_links_write.item_source(org, namespace, source_uri, tags)
    if found is None:
        return None
    item, source, sid = found
    stored = await for_sources(org, [source], ids={source: sid} if sid else None)
    return item, stored[source]


async def _stored(src: KnowledgeSource) -> tuple[list[dict[str, Any]], StoredProfile]:
    """The live profile rows of the source's name, read in order with the caller's last
    write, and the profile its own id's rows hold (`_of`): what a change is merged over.
    A row of its id that does not decode refuses the change (409 `profile_unreadable`,
    naming the row): a later release wrote it, and a change merged over the defaults
    would drop what it holds."""
    with sequential_reads():
        rows = (await read_profile_rows(src.org, src.namespace, [src.name]))[src.name]
    try:
        return rows, profiles.decode(_of(rows, src.source_id))
    except profiles.ProfileUnreadable as e:
        raise unreadable_refusal(e.row) from e


def unreadable_refusal(row: str) -> PreconditionFailedError:
    """The 409 `profile_unreadable`, naming the row, of a change to a source whose stored
    profile row this build cannot decode: a later release wrote it, and only a server of
    that release reads it. `row` is `ProfileUnreadable.row`, a rule id or the `trust`
    kind, never the row's value or the decode error's text, so the refusal is given the
    id alone and not the exception."""
    return PreconditionFailedError(
        f"this server cannot read the stored profile row {row}; change the source "
        "from a server of the release that wrote it",
        reason="profile_unreadable",
        row=row,
    )


# ---- checking ----


def _refused(i: int, name: str, reason: str, text: str) -> ValidationError:
    where = f"profile.links[{i}].{name}"
    return ValidationError(f"{where}: {text}", reason=reason, field=where)


def _derived_text(name: str) -> str:
    return f"relation {name} is a derived rule, computed at read and never stored"


def _ends(to: str, entity_kind: str | None, reverse: bool) -> tuple[str, str]:
    """The endpoint tokens of a field rule's links: the item, and what its values name."""
    target = {"entity": f"entity:{entity_kind}", "person": "entity:person"}.get(to, "item")
    return (target, "item") if reverse else ("item", target)


def _names_people(rule: profiles.LinkFieldRule) -> str | None:
    """The field by which a rule whose `to` is not `person` names people anyway: an
    entity kind of `person`, or a template that is a person's address."""
    if rule.to == "entity":
        return "entity_kind" if rule.entity_kind == PERSON_KIND else None
    if rule.to == "address" and is_person_address(rule.template):
        return "template"
    return None


def validate(p: SourceProfile, index: RelationIndex) -> None:
    """Refuse a field rule this build would not write links by: a reserved id, a person
    rule while `person_edges` is off, an entity kind without `to` entity (or the
    reverse), a rule that names people without `to` person, a template without
    `{value}` exactly once (a person rule takes none), a relation the registry does not
    hold, has retired, computes at read, keeps for decision lineage, or whose ends do not
    fit, and a constant attribute the relation does not type. Each a ValidationError with
    its reason and the field at fault."""
    for i, rule in enumerate(p.links):
        if rule.id in profiles.RESERVED_RULE_IDS:
            raise _refused(i, "id", "rule_id_reserved", f"{rule.id} names links stated in text")
        if rule.to == "person" and not p.person_edges:
            raise _refused(
                i, "to", "person_edges_off", "a rule naming people needs person_edges on"
            )
        if (rule.entity_kind is None) == (rule.to == "entity"):
            raise _refused(
                i, "entity_kind", "profile_endpoint_type", "entity_kind is set with to entity alone"
            )
        # One spelling names people, so person_edges governs every person edge.
        if where := _names_people(rule):
            raise _refused(
                i, where, "profile_endpoint_type", "a rule naming people takes to person"
            )
        if rule.to == "person" and rule.template != "{value}":
            raise _refused(
                i, "template", "profile_template", "a rule naming people takes no template"
            )
        if rule.template.count("{value}") != 1:
            raise _refused(i, "template", "profile_template", "holds {value} exactly once")
        from_end, to_end = _ends(rule.to, rule.entity_kind, rule.reverse)
        n = relations.normalise(index, rule.relation, from_end, to_end, _FROM, _TO)
        if isinstance(n, relations.Refusal):
            if n.reason == "relation_unknown":
                text = relations.unknown_text(rule.relation, index, writable=True)
                raise _refused(i, "relation", n.reason, text)
            if n.reason == "relation_retired":
                raise _refused(i, "relation", n.reason, f"relation {n.detail} is retired")
            if n.reason == "derived_relation":
                raise _refused(i, "relation", n.reason, _derived_text(n.detail))
            if n.reason == "relation_reserved":
                raise _refused(i, "relation", n.reason, relations.reserved_text(n.detail))
            raise _refused(
                i,
                "to",
                "profile_endpoint_type",
                f"relation {rule.relation} takes no {n.detail} end",
            )
        attrs = relations.check_attributes(n.definition, rule.attributes)
        if isinstance(attrs, relations.Refusal):
            raise _refused(
                i,
                "attributes",
                "profile_attribute",
                f"{attrs.reason}: {attrs.field} {attrs.detail}",
            )


async def validate_all(
    org: str,
    namespace: str,
    p: SourceProfile,
    sent: Set[str] | None = None,
    *,
    kind: str,
    unread: Collection[str] = (),
    before: SourceProfile | None = None,
) -> None:
    """The one check of a merged profile of a source of `kind`, which an apply, a preview
    and an add run: its field rules, then its extractors and container rule, then its
    facet rules beside the stored ones of a kind this build does not read (`unread`, by
    rule id), against the stored profile `before` (None for a new source), then its block
    and strip rules, then the rules a worker's copies never take (`validate_worker_rules`),
    then its backport rules (`validate_backports`), then what its block
    and dictionary facet rules read, then its unresolvable schemes, which it leaves in
    their stored form (`parse_schemes`). `sent` holds the keys a change sends (None on an
    add, which sends them all): the extractors' own checks run only for a change that
    sends one of EXTRACTOR_KEYS (`validate_extractors`), and the backport rules' own only
    for one that sends `backports`. The relation registry is read at most once, when a
    rule checked names a relation (`_names_relations`)."""
    own = sent is None or not sent.isdisjoint(EXTRACTOR_KEYS)
    specs = profiles.extractor_specs(p.extractors, reference_rules.default_rules())
    index = await load_relations(org, namespace) if _names_relations(p, specs, own=own) else None
    if index is not None and p.links:
        validate(p, index)
    await validate_extractors(p, specs, index, own=own)
    # In a worker thread, as the extractors compile: each pattern costs milliseconds.
    await asyncio.to_thread(validate_facets, p, unread=unread, before=before)
    validate_blocks(p, index)
    validate_boilerplate(p)
    validate_worker_rules(p, specs, kind)
    validate_backports(p, kind, own=sent is None or "backports" in sent)
    await validate_facet_sources(org, namespace, p)
    p.unresolvable_schemes = list(link_checks.parse_schemes(p.unresolvable_schemes))


def validate_worker_rules(p: SourceProfile, specs: Sequence[ExtractorSpec], kind: str) -> None:
    """Refuse, on a source whose copies a worker uploads (`domain.WORKER_KIND`), the
    rules only a write of Loom's own sync applies: a worker's put stores the text it sent
    and chunks it with no key, so a strip rule and an extractor with a key output would
    never run (`worker_source_rule`, naming the field at fault). A derive of the copy
    reads every other rule (`item_links_write._worker_profile`)."""
    if kind != domain.WORKER_KIND:
        return
    if p.boilerplate:
        raise _rule_refused(
            "profile.boilerplate",
            "worker_source_rule",
            "a worker's put stores the text it sent, so its copies take no strip rule",
        )
    keyed = {s.rule.id for s in specs if s.emits_keys}
    for i, e in enumerate(p.extractors):
        if (rule_id := profiles.entry_id(e)) in keyed:
            raise _extractor_refused(
                f"profile.extractors[{i}]",
                rule_id,
                "a worker's put keys no chunk, so its copies take no key output",
                "worker_source_rule",
            )


def validate_backports(p: SourceProfile, kind: str, *, own: bool = True) -> None:
    """Refuse backport rules on a source of a kind other than `github`
    (`backports_kind`), and, with `own`, a rule a derive would not run as written
    (`github.check_backports`, `backport_rule_invalid`, naming the rule's part). Without
    `own`, for a change that leaves the stored rules as they are, a stored rule is not
    checked again: one this build cannot compile, as one a later build stored, is held by
    the derive (`backport_rule_unloadable`) and refuses no change that does not touch it."""
    if not p.backports:
        return
    if kind != github.SPEC.kind:
        raise ValidationError(
            "profile.backports: backport rules apply to github sources",
            reason="backports_kind",
            field="profile.backports",
        )
    if own:
        github.check_backports(p.backports)


async def require_backports_open(p: SourceProfile) -> None:
    """A profile that holds backport rules is stored only once every live replica runs
    them (503 `rollout_incomplete`): an earlier build's derive asserts none of their links
    and retracts those this build's derive writes."""
    if p.backports:
        await machines.require_fleet(get_client(), github.GITHUB_LINKS_MIGRATION)


async def require_schemes_open(p: SourceProfile) -> None:
    """Refuse a profile that declares unresolvable schemes until every live replica runs
    the link target checks (503 `rollout_incomplete`): an older build refuses the field at
    the wire (422) and runs no check worker, so no replica takes a declaration another
    refuses, and none is stored before a worker would act on it."""
    if p.unresolvable_schemes:
        await machines.require_fleet(get_client(), link_checks.LINK_CHECKS_MIGRATION)


def _names_relations(p: SourceProfile, specs: Sequence[ExtractorSpec], *, own: bool) -> bool:
    """Whether a rule of `p` the check reads names a relation the registry checks: a
    field rule, a block field's link, or, when its extractors are checked (`own`), an
    output of the extractors it runs (`specs`) that is no key."""
    if p.links or any(f.link for b in p.blocks for f in b.fields.values()):
        return True
    return own and any(o.type != "key" for s in specs for o in s.rule.output)


def _rule_refused(where: str, reason: str, text: str, **extra: Any) -> ValidationError:
    """A profile rule's refusal: its text names the field at fault, then what to fix."""
    return ValidationError(f"{where}: {text}", reason=reason, field=where, **extra)


def validate_blocks(p: SourceProfile, index: RelationIndex | None) -> None:
    """Refuse a profile's block rules this build would not read as written: more than
    BLOCK_RULES_MAX (`block_rules_max`), a marker an earlier rule takes, in any case
    (`block_marker_duplicate`: a scan reads the first rule's blocks alone), an `enums` or
    `required` key that is no field (`block_enum_key`, `block_required_key`), and a field
    link whose extractor the profile does not run (`block_extractor_unknown`) or whose
    relation the registry (`index`, read when a field links) does not hold, has retired,
    computes at read, keeps for decision lineage or takes no item ends
    (`relation_unknown`, `relation_retired`, `derived_relation`, `relation_reserved`,
    `profile_endpoint_type`). Each a ValidationError with its reason and the field at
    fault."""
    if len(p.blocks) > profiles.BLOCK_RULES_MAX:
        raise ValidationError(
            f"profile.blocks holds {len(p.blocks)} rules; at most {profiles.BLOCK_RULES_MAX}",
            reason="block_rules_max",
            field="profile.blocks",
            limit=profiles.BLOCK_RULES_MAX,
        )
    extractors = {profiles.entry_id(e) for e in p.extractors}
    markers: dict[str, str] = {}  # case-folded marker -> the id of the rule that takes it
    for i, rule in enumerate(p.blocks):
        where = f"profile.blocks[{i}]"
        if (first := markers.setdefault(rule.marker.casefold(), rule.id)) != rule.id:
            raise _rule_refused(
                f"{where}.marker",
                "block_marker_duplicate",
                f"block {rule.id}: block {first} already reads marker {rule.marker}; "
                "choose another marker",
            )
        for name, keys in (("enums", rule.enums), ("required", rule.required)):
            if missing := next((k for k in keys if k not in rule.fields), None):
                raise _rule_refused(
                    f"{where}.{name}",
                    f"block_{name.removesuffix('s')}_key",
                    f"block {rule.id}: {name} names {missing}, which is not a field",
                )
        for key, fdef in rule.fields.items():
            if (link := fdef.link) is None:
                continue
            at = f"{where}.fields.{key}"
            if link.extractor not in extractors:
                raise _rule_refused(
                    f"{at}.extractor",
                    "block_extractor_unknown",
                    f"block {rule.id} field {key}: extractor {link.extractor} is not in "
                    "profile.extractors; add it or drop the link",
                )
            assert index is not None  # read for every profile whose block field links
            n = relations.normalise(index, link.relation, "item", "item", _FROM, _TO)
            if not isinstance(n, relations.Refusal):
                continue
            if n.reason == "relation_unknown":
                text, reason = relations.unknown_text(link.relation, index, writable=True), n.reason
            elif n.reason == "relation_retired":
                text, reason = f"relation {n.detail} is retired in this namespace", n.reason
            elif n.reason == "derived_relation":
                text, reason = _derived_text(n.detail), n.reason
            elif n.reason == "relation_reserved":
                text, reason = relations.reserved_text(n.detail), n.reason
            else:
                text = f"relation {link.relation} takes no {n.detail} end"
                reason = "profile_endpoint_type"
            raise _rule_refused(f"{at}.relation", reason, f"block {rule.id} field {key}: {text}")


def validate_boilerplate(p: SourceProfile) -> None:
    """Refuse a profile's strip rules this build would not run as written: more than
    BOILERPLATE_RULES_MAX (`boilerplate_rules_max`), one that sends both or neither of
    `heading` and `pattern` (`boilerplate_rule_shape`), and a pattern RE2 refuses
    (`boilerplate_pattern`). Each a ValidationError with its reason and the field at
    fault."""
    if len(p.boilerplate) > profiles.BOILERPLATE_RULES_MAX:
        raise ValidationError(
            f"profile.boilerplate holds {len(p.boilerplate)} rules; at most "
            f"{profiles.BOILERPLATE_RULES_MAX}",
            reason="boilerplate_rules_max",
            field="profile.boilerplate",
            limit=profiles.BOILERPLATE_RULES_MAX,
        )
    for i, rule in enumerate(p.boilerplate):
        where = f"profile.boilerplate[{i}]"
        if (rule.heading is None) == (rule.pattern is None):
            raise _rule_refused(
                where,
                "boilerplate_rule_shape",
                f"boilerplate {rule.id}: send exactly one of heading and pattern",
            )
        if rule.pattern is not None:
            try:
                compile_caller_regex(rule.pattern)
            except ValidationError as e:  # its text quotes the caller's own pattern
                raise _rule_refused(f"{where}.pattern", "boilerplate_pattern", e.message) from None


async def validate_facet_sources(org: str, namespace: str, p: SourceProfile) -> None:
    """Refuse a block facet rule whose block or key the profile does not declare
    (`block_unknown`) or whose type differs from the key's (`block_facet_type`), a
    dictionary rule whose input no other facet rule sets (`dictionary_input_unknown`),
    whose dataset has no served snapshot in the source's own namespace
    (`dictionary_dataset_missing`: a dataset elsewhere, or one whose document carries a
    removal entry, reads the same to every caller, `facet_dictionaries.served_catalogs`)
    or whose key or value column is no text or number column of it
    (`dictionary_column_unknown`)."""
    blocks = {b.id: b for b in p.blocks}
    written = {r.field for r in p.facets if not isinstance(r.rule, facets.DictionaryFacet)}
    wanted: list[tuple[int, facets.FacetRule, facets.DictionaryFacet]] = []
    for i, r in enumerate(p.facets):
        where = f"profile.facets[{i}].rule"
        if isinstance(r.rule, facets.BlockFacet):
            block, key = blocks.get(r.rule.block), r.rule.key.casefold()
            if block is None or key not in block.fields:
                held = "is not in profile.blocks" if block is None else f"declares no key {key}"
                raise _rule_refused(
                    f"{where}.block", "block_unknown", f"facet {r.id}: block {r.rule.block} {held}"
                )
            if (t := block.fields[key].type) != r.type:
                raise _rule_refused(
                    f"profile.facets[{i}].type",
                    "block_facet_type",
                    f"facet {r.id}: type {r.type} differs from block {block.id} field {key}, "
                    f"which is {t}",
                )
        elif isinstance(r.rule, facets.DictionaryFacet):
            if r.rule.input not in written:
                raise _rule_refused(
                    f"{where}.input",
                    "dictionary_input_unknown",
                    f"facet {r.id}: input {r.rule.input} is not a facet field this profile writes",
                )
            wanted.append((i, r, r.rule))
    if not wanted:
        return
    with query_step_tag("knowledge.facets.dictionary"):
        catalogs = await facet_dictionaries.served_catalogs(
            org, namespace, ((d.source_uri, d.dataset_id) for _, _, d in wanted)
        )
    for i, r, d in wanted:
        where = f"profile.facets[{i}].rule"
        if (catalog := catalogs.get((d.source_uri, d.dataset_id))) is None:
            raise _rule_refused(
                f"{where}.dataset_id",
                "dictionary_dataset_missing",
                f"facet {r.id}: no live dataset {d.dataset_id} of {d.source_uri} in "
                f"{quoted_name(namespace)}; ingest it there first",
            )
        for name in ("key_column", "value_column"):
            column = getattr(d, name)
            if column not in catalog.slots:
                raise _rule_refused(
                    f"{where}.{name}",
                    "dictionary_column_unknown",
                    f"facet {r.id}: dataset {d.dataset_id} has no text or number column {column}",
                )


def validate_facets(
    p: SourceProfile, *, unread: Collection[str] = (), before: SourceProfile | None = None
) -> None:
    """Refuse a profile's facet rules this build would not run as written, or that would
    overwrite the stored rules of a kind it does not read (`unread`, by rule id, which an
    apply keeps): more than `knowledge_facet_rules_per_source_max` of them with the
    unread ones (`facet_rules_max`), the id of an unread one (`facet_id_unread`), an enum
    without its values (`facet_enum_values`), a derived rule whose input no rule before it
    sets, or only a dictionary rule sets (the names are added after every other rule
    ran), or whose duration does not read two datetime fields (`facet_derived_input`), a
    pattern RE2 refuses (`facet_pattern`), a field two rules set with two types
    (`facet_field_type`), a field class the deployment does not define on a rule that
    names it anew against the stored profile `before` (`field_class_undefined`: a class
    removed from `field_classes_custom` refuses new uses only) and a field two rules give
    two classes (`field_class_conflict`). Each a ValidationError with its reason and the
    field at fault."""
    rules = p.facets
    stored = {r.id: r.field_class for r in before.facets} if before is not None else {}
    check_defined(
        (
            r.field_class
            for r in rules
            if r.field_class is not None and stored.get(r.id) != r.field_class
        ),
        field="profile.facets",
    )
    if (held := len(rules) + len(unread)) > (cap := settings.knowledge_facet_rules_per_source_max):
        beside = f" ({len(unread)} stored of a kind this build does not read)" if unread else ""
        raise ValidationError(
            f"the profile holds {held} facet rules{beside}, more than the {cap} one source "
            "may hold (knowledge_facet_rules_per_source_max)",
            reason="facet_rules_max",
            field="profile.facets",
            limit=cap,
        )
    types: dict[str, str] = {}
    classed: dict[str, str] = {}  # field -> class
    # field -> type, of the rules so far that a derived rule reads after: neither a
    # derived rule nor a dictionary rule, whose names are added once every rule ran
    set_before: dict[str, str] = {}
    named: set[str] = set()  # the fields dictionary rules set
    for i, r in enumerate(rules):
        where = f"profile.facets[{i}]"
        if r.id in unread:
            raise _rule_refused(
                f"{where}.id",
                "facet_id_unread",
                f'facets[{i}].id "{r.id}" names a stored rule of a kind this build does not '
                "read; give the rule another id",
            )
        if r.type == "enum" and not r.values:
            raise _rule_refused(
                where, "facet_enum_values", f"facets[{i}] is an enum; list its values"
            )
        if (was := types.setdefault(r.field, r.type)) != r.type:
            raise _rule_refused(
                f"{where}.type",
                "facet_field_type",
                f'facet field "{r.field}" is declared as {was} and {r.type}',
            )
        if (
            r.field_class is not None
            and (other := classed.setdefault(r.field, r.field_class)) != r.field_class
        ):
            raise ValidationError(
                f'{where}.field_class: facet field "{r.field}" is given the classes {other} '
                f"and {r.field_class}; a field carries one class",
                reason="field_class_conflict",
                field=f"{where}.field_class",
                classes=sorted({other, r.field_class}),
            )
        rule = r.rule
        if isinstance(rule, facets.DerivedRule):
            for f in rule.inputs:
                if f not in set_before:
                    setter = (
                        "only a dictionary rule sets, after every derived rule ran"
                        if f in named
                        else "no facet rule before it sets"
                    )
                    raise _rule_refused(
                        f"{where}.rule.inputs",
                        "facet_derived_input",
                        f'facets[{i}].rule.inputs names "{f}", which {setter}',
                    )
            if rule.op == "duration" and (
                len(rule.inputs) != 2 or any(set_before[f] != "datetime" for f in rule.inputs)
            ):
                raise _rule_refused(
                    f"{where}.rule.inputs",
                    "facet_derived_input",
                    f"facets[{i}]: a duration takes two datetime fields, start then end",
                )
        elif isinstance(rule, facets.DictionaryFacet):
            named.add(r.field)
        else:
            set_before.setdefault(r.field, r.type)
        if (pattern := facets.patterned(r)) is not None:
            try:
                compile_caller_regex(pattern)
            except ValidationError as e:
                raise _rule_refused(f"{where}.rule.pattern", "facet_pattern", e.message) from None


def _extractor_refused(
    where: str, rule_id: str, text: str, reason: str, **extra: Any
) -> ValidationError:
    return ValidationError(
        f"extractor {rule_id!r}: {text}", reason=reason, field=where, extractor=rule_id, **extra
    )


async def validate_extractors(
    p: SourceProfile,
    specs: Sequence[ExtractorSpec],
    index: RelationIndex | None,
    *,
    own: bool = True,
) -> None:
    """Refuse `p` unless each extractor it runs (`specs`, `extractor_specs`) passes: an
    id no other entry takes (`extractor_duplicate`), a default Loom ships
    (`extractor_default_unknown` names the ids it does), at most
    `knowledge_extractors_per_source_max` of them (`extractors_max`), an id no field
    rule takes, since a trust entry's `rule` names one origin (`rule_id_shared`, and
    `rule_id_reserved` for the stated links' id), a rule and container rule that compile
    (`reference_rules.compile`'s and `container_of`'s refusals), each key output's kind
    at most 32 characters (`profile_key_kind`) and naming no kind a source row carries,
    a name a key kind may not take (`profile_key_kind_reserved`), no output naming
    people while `person_edges` is off (`person_edges_off`), and each other output's
    relation registered, active and stored in `index`, the registry read when an output
    is no key, with ends that fit (`relation_unknown`, `relation_retired`,
    `derived_relation` for a derived rule's name, `relation_reserved` for a decision
    relation, `profile_endpoint_type`). Each a ValidationError with its reason, the
    extractor and the field at fault. Without `own`, for a change that leaves the stored
    extractors and container as they are, only the checks its other keys can fail run:
    the ids the field rules take and the people the outputs name. A stored extractor
    passed when it was stored; checked again, a rule a later build admits or a count past
    a lowered limit would refuse a change that does not touch it."""
    shipped = reference_rules.default_rules()
    at = _positions(p.extractors, {r.id for r in shipped}, own=own)
    fields = {r.id for r in p.links}
    for s in specs:
        _check_ids_and_people(s.rule, at[s.rule.id], fields, person_edges=p.person_edges)
    if not own:
        return
    if len(specs) > (cap := settings.knowledge_extractors_per_source_max):
        raise ValidationError(
            f"profile.extractors: the profile runs {len(specs)} extractors; the most is {cap}",
            reason="extractors_max",
            field="profile.extractors",
            limit=cap,
        )
    # Compiled in a worker thread, as a derive compiles them: a rule or container rule the
    # compile caches do not hold costs milliseconds each, which the event loop never pays.
    container = (
        await asyncio.to_thread(extraction.container_of, p.container.pattern, p.container.prefix)
        if p.container is not None
        else extraction.NO_CONTAINER
    )
    if specs:
        await asyncio.to_thread(_check_rules, specs, at, container.fields, index)


def _positions(
    entries: Sequence[DefaultExtractor | ReferenceRule], known: Set[str], *, own: bool
) -> dict[str, int]:
    """Each extractor id's position in the profile, its first. With `own`, an id taken
    again is refused at the second (`extractor_duplicate`), and so is a default Loom
    does not ship (`extractor_default_unknown`)."""
    at: dict[str, int] = {}
    for i, e in enumerate(entries):
        rule_id = profiles.entry_id(e)
        first = at.setdefault(rule_id, i)
        if own and first != i:
            raise _extractor_refused(
                f"profile.extractors[{i}]",
                rule_id,
                f"profile.extractors[{first}] has this id; each extractor takes its own",
                "extractor_duplicate",
            )
        if own and isinstance(e, DefaultExtractor) and e.default not in known:
            raise _extractor_refused(
                f"profile.extractors[{i}].default",
                e.default,
                f"Loom ships no such reference rule; it ships {', '.join(sorted(known))}",
                "extractor_default_unknown",
            )
    return at


def _check_ids_and_people(
    rule: ReferenceRule, i: int, fields: Set[str], *, person_edges: bool
) -> None:
    """Refuse the extractor at `profile.extractors[i]` for an id a field rule of `fields`
    or the stated links take, and, while `person_edges` is off, for an output that names
    people."""
    where = f"profile.extractors[{i}]"
    if rule.id in fields or rule.id in profiles.RESERVED_RULE_IDS:
        shared = rule.id in fields
        raise _extractor_refused(
            where,
            rule.id,
            "a field rule has this id, and a trust entry's rule names one origin"
            if shared
            else f"{rule.id} names links stated in text",
            "rule_id_shared" if shared else "rule_id_reserved",
        )
    if person_edges:
        return
    for j, o in enumerate(rule.output):
        # One spelling names people, so person_edges governs every person edge.
        if (o.type == "mention" and o.entity_kind == PERSON_KIND) or (
            o.type == "link" and is_person_address(rule.address.template)
        ):
            raise _extractor_refused(
                f"{where}.output[{j}]",
                rule.id,
                "an extractor naming people needs person_edges on",
                "person_edges_off",
            )


def _check_rules(
    specs: Sequence[ExtractorSpec],
    at: Mapping[str, int],
    context: frozenset[str],
    index: RelationIndex | None,
) -> None:
    """`_check_rule` over `specs` in profile order: the first refusal is raised."""
    for s in specs:
        _check_rule(s, at[s.rule.id], context, index)


def _check_rule(
    s: ExtractorSpec, i: int, context: frozenset[str], index: RelationIndex | None
) -> None:
    """Refuse the extractor at `profile.extractors[i]` for a rule that does not compile
    with the container fields `context`, its `field` the refused part's path, a key
    output whose kind is not a key kind (`_check_key_kind`), and any other output whose
    relation the registry does not hold, has retired, computes at read as a derived rule
    or keeps for decision lineage, or whose ends do not fit."""
    rule, where = s.rule, f"profile.extractors[{i}]"
    try:
        reference_rules.compiled_json(s.rule_json, context)
    except ValidationError as e:
        extra = dict(e.extra)
        path = extra.pop("path", "")
        raise ValidationError(
            e.message,
            **{**extra, "field": f"{where}.{path}" if path else where, "extractor": rule.id},
        ) from None
    for j, o in enumerate(rule.output):
        out = f"{where}.output[{j}]"
        if o.type == "key":
            _check_key_kind(f"{out}.kind", rule.id, o.kind)
            continue
        # each end typed as the derive types the address it writes; a mention's
        # relation is `mentions`, decided by its entity kind
        name, to, part = (
            (o.relation, endpoint_token(rule.address.template), "relation")
            if o.type == "link"
            else (extraction.MENTION_RELATION, f"entity:{o.entity_kind}", "entity_kind")
        )
        assert index is not None  # read for every profile with an output that is no key
        n = relations.normalise(index, name, "item", to, _FROM, _TO)
        if not isinstance(n, relations.Refusal):
            continue
        if n.reason == "relation_unknown":
            text, reason = relations.unknown_text(name, index, writable=True), n.reason
        elif n.reason == "relation_retired":
            text, reason = f"relation {n.detail} is retired in this namespace", n.reason
        elif n.reason == "derived_relation":
            text, reason = _derived_text(n.detail), n.reason
        elif n.reason == "relation_reserved":
            text, reason = relations.reserved_text(n.detail), n.reason
        else:
            text, reason = f"relation {name} takes no {n.detail} end", "profile_endpoint_type"
        raise _extractor_refused(f"{out}.{part}", rule.id, text, reason, relation=name)


async def check_versions(
    src: KnowledgeSource, before: SourceProfile, after: SourceProfile
) -> list[tuple[str, int]]:
    """Refuse a change of `before`, the source's stored profile, to `after` that gives an
    extractor's id and version to another rule (`extraction.reused_version`): the
    version's links and audit labels would be read as the other rule's. 422
    `extractor_version_reused`, naming the extractor, and for an inline rule the highest
    version it holds. The versions holding audit rows are read only for an inline rule at
    a version `before` does not run. The inline versions the change stops running, whose
    audit rows an apply retires (`extraction.stopped_inline`)."""
    shipped = reference_rules.default_rules()
    was = profiles.extractor_specs(before.extractors, shipped)
    now = profiles.extractor_specs(after.extractors, shipped)
    ran = {(s.rule.id, s.rule.version) for s in was}
    new = [
        s.rule.id
        for s in now
        if s.origin == "deployment" and (s.rule.id, s.rule.version) not in ran
    ]
    audited = await link_audit_store.audited_versions(src.org, src.namespace, src.name, new)
    if (spec := extraction.reused_version(was, now, audited)) is None:
        return extraction.stopped_inline(was, now)
    rule = spec.rule
    at = next(i for i, e in enumerate(after.extractors) if profiles.entry_id(e) == rule.id)
    where = f"profile.extractors[{at}]"
    if spec.origin == "deployment":
        held = max(v for rule_id, v in ran | audited if rule_id == rule.id)
        where += ".version"
        fix = f"give the changed rule a version above {held}, or another id"
    else:
        # A shipped rule's version is not the profile's to change.
        fix = (
            "apply the profile without the inline rule first, which retires its audit "
            "labels, then add the shipped one"
        )
    raise _extractor_refused(
        where,
        rule.id,
        f"version {rule.version} names another rule of this id, whose links and audit labels "
        f"it keeps; {fix}",
        "extractor_version_reused",
    )


def _check_key_kind(where: str, rule_id: str, kind: str) -> None:
    """Refuse a key output's kind that is longer than a key kind, or that names a kind a
    source row carries (`sources.ROW_KINDS`, the worker kind among them), which a search's
    `kinds` would read as that source kind; the profile's schema checks its characters."""
    if len(kind) > KEY_KIND_CHARS_MAX:
        raise _extractor_refused(
            where,
            rule_id,
            f'kind "{kind}" is not a key kind: at most {KEY_KIND_CHARS_MAX} characters',
            "profile_key_kind",
        )
    if kind in domain.ROW_KINDS:
        raise _extractor_refused(
            where,
            rule_id,
            f'kind "{kind}" names a source kind, a name a key kind may not take: choose '
            "another key kind",
            "profile_key_kind_reserved",
        )


# ---- extracting ----


def container_spec(p: SourceProfile) -> ContainerSpec:
    """The profile's container rule, compiled; none without one, and for a stored rule
    this build refuses, whose extractors then resolve no bare reference."""
    if p.container is None:
        return extraction.NO_CONTAINER
    try:
        return extraction.container_of(p.container.pattern, p.container.prefix)
    except ValidationError:
        return extraction.NO_CONTAINER


@dataclass(frozen=True, slots=True)
class Loaded:
    """A profile's extractors as this build runs them: the compiled ones in profile
    order, the origin and id of each one it names that this build does not run (a
    default it does not ship, a rule it cannot compile), and its container rule."""

    compiled: tuple[CompiledExtractor, ...] = ()
    unloaded: tuple[tuple[profiles.ExtractorOrigin, str], ...] = ()
    container: ContainerSpec = extraction.NO_CONTAINER

    @property
    def unloaded_ids(self) -> tuple[str, ...]:
        return tuple(rule_id for _, rule_id in self.unloaded)


NOT_LOADED: Final = Loaded()


def compiled_extractors(p: SourceProfile, *, keys: bool = False) -> Loaded:
    """The effective extractors of `p` and its container rule compiled, and the defaults
    it names that this build does not ship; with `keys`, of the extractors only those
    with a key output, which a write keys its chunks by (`key_outputs.keyed`). Each rule
    comes from `reference_rules.compiled_json`, the one cache of compiled rules, so its
    bound holds every rule a replica keeps compiled: nothing here outlives the derive or
    preview that asked, and a profile shares each rule with every other that runs it,
    whatever their trust policies. The container rule comes from
    `extraction.container_of`, whose own cache keeps 64 programs at `PATTERN_MEM_MAX`
    each beside it. A rule either cache no longer holds compiles again, so
    the derive, the preview and a write call this in a worker thread (both caches are
    thread-safe) and pass the result to the matcher (`DeriveInput.extractors`,
    `.container`). A stored rule this build cannot compile (a later build's, or one an
    older check let through) and a default it does not ship are left `unloaded`."""
    if not p.extractors:
        return NOT_LOADED
    shipped = reference_rules.default_rules()
    known = {r.id for r in shipped}
    unloaded: list[tuple[profiles.ExtractorOrigin, str]] = [
        ("default", e.default)
        for e in p.extractors
        if isinstance(e, DefaultExtractor) and e.default not in known
    ]
    container = container_spec(p)
    compiled: list[CompiledExtractor] = []
    for spec in profiles.extractor_specs(p.extractors, shipped):
        if keys and not spec.emits_keys:
            continue
        try:
            rule = reference_rules.compiled_json(spec.rule_json, container.fields)
        except ValidationError:
            unloaded.append((spec.origin, spec.rule.id))
            continue
        compiled.append(CompiledExtractor(spec, rule))
    return Loaded(tuple(compiled), tuple(unloaded), container)


async def source_extractors(
    p: SourceProfile, digest: str, *, org: str, namespace: str, name: str
) -> Loaded:
    """The extractors a derive of source `name`, registered in `namespace`, runs, compiled
    in a worker thread (`compiled_extractors`). Each one it names but does not run is
    counted `extractor_unloadable` at each derive, and logged once per `digest`, the
    profile's `extractors` class digest, with the org and source, by rule id and never
    its text: both on the event loop."""
    if not p.extractors:
        return NOT_LOADED
    loaded = await asyncio.to_thread(compiled_extractors, p)
    if loaded.unloaded:
        record_extractor_matches(Counter((o, "extractor_unloadable") for o, _ in loaded.unloaded))
        if _UNLOADABLE_LOGGED.first((org, namespace, name, digest, loaded.unloaded)):
            log.warning(
                "source profile extractors not loaded: org=%s source=%s/%s digest=%s rules=%s",
                org,
                namespace,
                name,
                digest,
                ",".join(loaded.unloaded_ids),
            )
    return loaded


def _compile_facets(p: SourceProfile) -> tuple[dict[str, Any], list[str]]:
    """Each facet rule's map lookup built (`facets.lookup`) and pattern compiled, by rule
    id, and the ids of the stored patterns this build cannot compile, left out."""
    out: dict[str, Any] = {}
    skipped: list[str] = []
    for r in p.facets:
        if (built := facets.lookup(r)) is not None:
            out[r.id] = built
        elif (pattern := facets.patterned(r)) is not None:
            try:
                out[r.id] = compile_caller_regex(pattern)
            except ValidationError:
                skipped.append(r.id)
    return out, skipped


async def compiled_facets(
    stored: StoredProfile, *, org: str, namespace: str, name: str
) -> Mapping[str, Any]:
    """Each facet rule's pattern compiled and each map rule's lookup built
    (`_compile_facets`), by rule id, for the derive or preview of source `name`,
    registered in `namespace` (`DeriveInput.facet_compiled`). Cached by the digest of the
    facet rules (`facets_digest`), read and filled on the event loop, since the cache is
    not thread-safe; a miss compiles in a worker thread, as `compiled_extractors` does,
    since a profile's patterns cost milliseconds each. A stored pattern this build cannot
    compile is left out, and the rule's values are counted `pattern_unloadable` on each
    item; logged once per digest, with the org and source that first met it, by rule id
    and never the pattern."""
    p = stored.profile
    if not (digest := profiles.facets_digest(p)):
        return {}
    if (hit := _FACET_COMPILED.get(digest)) is not None:
        return hit
    out, skipped = await asyncio.to_thread(_compile_facets, p)
    if skipped and _FACETS_UNLOADABLE_LOGGED.first(digest):
        log.warning(
            "source profile facet patterns not loaded: org=%s source=%s/%s digest=%s rules=%s",
            org,
            namespace,
            name,
            digest,
            ",".join(skipped),
        )
    _FACET_COMPILED.put(digest, out)
    return out


@dataclass(frozen=True, slots=True)
class Strip:
    """A profile's strip rules with their patterns compiled on the event loop, and the
    digest of the rules a stripped item records (`boilerplate_digest`)."""

    rules: Sequence[BoilerplateRule]
    compiled: Mapping[str, Any]
    digest: str

    def __call__(self, text: str) -> machine_blocks.Stripped:
        """`text` stripped on this thread: a short text, or in a worker thread's step."""
        return machine_blocks.strip(text, self.rules, self.compiled)

    async def off_loop(self, text: str) -> machine_blocks.Stripped:
        """`text` stripped, in a worker thread past `anchoring.PARSE_IN_THREAD_CHARS`."""
        return await anchoring.off_loop(len(text), lambda: self(text))


def strip_of(stored: StoredProfile, *, source: str = "") -> Strip | None:
    """The profile's strip rules, each pattern compiled and cached by the digest of the
    strip rules; None for a profile that strips nothing. Read on the event loop: the
    cache is not thread-safe. A stored pattern this build cannot compile strips nothing;
    logged once per digest, by rule id and never the pattern."""
    p = stored.profile
    if not (digest := profiles.boilerplate_digest(p)):
        return None
    if (compiled := _BOILERPLATE.get(digest)) is None:
        out: dict[str, Any] = {}
        skipped: list[str] = []
        for r in p.boilerplate:
            if r.pattern is None:
                continue
            try:
                out[r.id] = compile_caller_regex(r.pattern)
            except ValidationError:
                skipped.append(r.id)
        if skipped:
            log.warning(
                "source profile strip patterns not loaded: source=%s digest=%s rules=%s",
                source,
                digest,
                ",".join(skipped),
            )
        _BOILERPLATE.put(digest, out)
        compiled = out
    return Strip(p.boilerplate, compiled, digest)


async def strip_for(src: KnowledgeSource) -> Strip | None:
    """The source's strip rules (`strip_of`); None while it strips nothing. A profile a
    later release wrote, which this one cannot read, strips nothing, as that release's
    predecessor did: a server that reads it strips the stored copy again; logged once an
    hour by source and row. A failed read raises as the store raised it."""
    try:
        stored = await read(src)
    except profiles.ProfileUnreadable as e:
        if _STRIP_UNREAD.get((src.source_id, e.row)) is None:
            _STRIP_UNREAD.put((src.source_id, e.row), True)
            log.warning(
                "source profile unread, nothing stripped: source=%s row=%s", src.source_id, e.row
            )
        return None
    return strip_of(stored, source=src.source_id)


async def read_strip(src: KnowledgeSource) -> Strip | None:
    """`strip_for`, held READ_STRIP_S by source: for reads outside a sync pass, where no
    pass memo holds the profile, so a run of fresh reads reads it once."""
    key = (src.org, src.namespace, src.name, src.source_id)
    strip: Strip | None = _READ_STRIPS.get(key, MISS)
    if strip is MISS:
        strip = await strip_for(src)
        _READ_STRIPS.put(key, strip)
    return strip


async def strip_text(src: KnowledgeSource, text: str, *, cached: bool = False) -> str:
    """`text` as the source's sync would store it now: without the boilerplate its
    profile strips (`strip_for`; `read_strip` when `cached`), so a fresh read compares
    and quotes the stored form."""
    strip = await (read_strip(src) if cached else strip_for(src))
    return (await strip.off_loop(text)).text if strip is not None else text


def strip_metadata(s: machine_blocks.Stripped, digest: str) -> dict[str, Any]:
    """What a sync write under strip rules records of its strip, none stripped included,
    so a later change tells stripped items from untouched ones: the rules that removed
    text, the digest of the rules run, and the pattern matches left past the bound. A
    write under no strip rule records none: nothing was removed."""
    out: dict[str, Any] = {
        profiles.STRIPPED_BY_KEY: list(s.stripped_by),
        profiles.STRIP_PROFILE_KEY: digest,
    }
    if s.capped:
        out[profiles.STRIP_CAPPED_KEY] = s.capped
    return out


def extraction_contributor(inp: DeriveInput) -> Contribution:
    """The `extractors` contributor: the links and mentions the profile's extractors
    assert of one item, and every version of the ones it does not run held. It reads the
    compiled extractors, container rule and known numbers its input carries and no
    cache, so it may run in a worker thread; nothing while `link_edges` is off."""
    p = inp.profile.profile
    if not p.link_edges or not (inp.extractors or inp.unloaded):
        return Contribution()
    facts = extraction.item_facts(inp, inp.container or extraction.NO_CONTAINER)
    return extraction.contribute(
        inp,
        facts,
        inp.extractors,
        p.trust,
        limit=settings.knowledge_extractor_matches_per_item_max,
        notes=inp.notes,
        unloaded=inp.unloaded,
    )


async def known_numbers(
    org: str,
    namespace: str,
    profile: SourceProfile,
    loaded: Loaded,
    owners: Sequence[str],
) -> dict[str, int]:
    """The highest number stored under each container prefix of `owners` (their
    canonical addresses), read once per prefix (`documents_store.highest_number`) and
    cached 300 s; {} without a container rule that reads a number, or without an
    extractor of `loaded` that checks a range: the profile's compiled extractors the
    caller runs, the derive's link and mention extractors or the write path's key
    extractors. A prefix whose read fails is left out, so the range check abstains on
    its items (`range_unchecked`); logged once a call, with why."""
    rule, container = profile.container, loaded.container
    if rule is None or not any(c.compiled.ranged for c in loaded.compiled):
        return {}
    if not container.number_group:
        return {}
    pattern = rule.pattern
    prefixes = {container.prefix_of(values) for values, _ in map(container.read, owners) if values}
    out: dict[str, int] = {}
    failed: Counter[str] = Counter()
    with query_step_tag("knowledge.links.known_numbers"):
        for prefix in sorted(prefixes - {""}):
            key = (org, namespace, prefix, pattern)
            n = _KNOWN.get(key, MISS)
            if n is MISS:
                try:
                    n = (
                        await documents_store.highest_number(
                            org, namespace, prefix, pattern, container.number_group
                        )
                        or 0
                    )
                except Exception as e:  # noqa: BLE001 — an unread number leaves its range check abstaining
                    failed[type(e).__name__] += 1
                    continue
                _KNOWN.put(key, n)
            if n:
                out[prefix] = n
    if failed:
        log.warning(
            "highest known numbers in %s/%s unread for %d prefixes: %s",
            org,
            namespace,
            failed.total(),
            ",".join(sorted(failed)),
        )
    return out


# ---- changing ----


async def require_open() -> None:
    """Profile rows are link writes: refused until every live replica runs the link
    writers (503 `rollout_incomplete`)."""
    # Imported here: the link writer imports this module.
    from server.knowledge.app import item_links_write

    if not await item_links_write.links_open():
        raise item_links_write.not_ready()


async def check_classes(
    org: str, namespace: str, name: str, p: SourceProfile, *, before: SourceProfile | None = None
) -> bool:
    """Whether source `name`'s profile `p` declares other field classes than `before`.
    One that declares a class `before` does not waits until every live replica serves
    classes (`field_access.require_rollout`), and is refused when another source of the
    namespace gives the field another class (`field_class_conflict`)."""
    classes = _declared(namespace, name, p)
    was = _declared(namespace, name, before) if before is not None else set()
    if added := sorted(classes - was, key=lambda d: (d.origin, d.cls)):
        await field_access.require_rollout()
        await field_masking.check_declarations(org, added, replacing=facet_origin(name))
    return classes != was


def _declared(namespace: str, name: str, p: SourceProfile) -> set[Declaration]:
    return {
        Declaration(namespace, r.field, r.field_class, facet_origin(name, r.id))
        for r in p.facets
        if r.field_class is not None
    }


async def apply(src: KnowledgeSource, sent: SourceProfile) -> ProfileAnswer:
    """Store `sent` merged over the source's profile, for a namespace admin, once every
    live replica runs the link writers: under the sources lease, the source read again
    (a removed one is not found, one added again under its name is refused), the audit
    row first (each rule's kind, id, version, hash and length before and after; never a
    rule's text), then the rows of the kinds this build runs at one version, the trust
    rows dropped from the policy and the rows another source of the name left written
    removed (`_rows`), after the audit samples and labels of each inline extractor version
    the profile stops running are retired, and this replica's declared key kinds of the
    org dropped (`key_outputs.forget_declared`). A merged profile equal to the stored one
    writes nothing, and a stored row this build cannot read refuses it (`_stored`), as does
    an extractor version given to another rule (`check_versions`). Each item takes it when
    it is derived again: at its next write, or at a sync turn that compares its stored copy
    (`item_links_write.behind`)."""
    # Imported here: the sources handlers and the key outputs module import this module.
    from server.knowledge.app import key_outputs
    from server.knowledge.app import sources as source_ops

    await source_ops.require_source_admin(src.org, src.namespace, ADMIN_REASON)
    await require_open()
    async with source_ops.sources_lease(src.org, src.namespace):
        # A source removed while this waited for the lease has its profile rows dropped:
        # none is written back for it, or for a later source of its name.
        src = await source_ops.fresh_under_lease(src, "knowledge.source.update")
        with query_step_tag("knowledge.source.profile"):
            rows, before = await _stored(src)
            p = profiles.merge(before.profile, sent)
            await validate_all(
                src.org,
                src.namespace,
                p,
                sent.model_fields_set,
                kind=src.kind,
                unread=before.unread_facet_rules(),
                before=before.profile,
            )
            stopped = await check_versions(src, before.profile, p)
            digest = profiles.digest(p)
            if digest == profiles.digest(before.profile):
                return ProfileAnswer(profile_version=before.version, digest=digest, changed=False)
            reclassed = await check_classes(
                src.org, src.namespace, src.name, p, before=before.profile
            )
            # Only a change asks: a declaration or rule stored before, or one an older
            # build kept through a rollback, does not hold back the source's other edits.
            if p.unresolvable_schemes != before.profile.unresolvable_schemes:
                await require_schemes_open(p)
            if p.backports != before.profile.backports:
                await require_backports_open(p)
            version = before.version + 1
            actor = writer_actor()
            await audit.emit_strict(
                AUDIT_EVENT,
                org=src.org,
                namespace=src.namespace,
                actor=actor,
                subject={
                    "source": src.name,
                    "profile_version": version,
                    "before": profiles.audit_summary(before.profile),
                    "after": profiles.audit_summary(p),
                },
            )
            # Before the profile rows, whose retry would change nothing and retire nothing:
            # an apply that fails between the two leaves the version running with no
            # label, which serves leads.
            await link_audit_store.retire_versions(src.org, src.namespace, src.name, stopped)
            row_version = await source_rules.rules_next_version(src.org, src.namespace, src.name)
            await source_rules.insert(_rows(src, rows, p, version, before, actor, row_version))
            # And after them: a label written since the first retirement was checked
            # against the profile these rows replace, and is retired here; a later one
            # finds them when it checks (`link_audits._holds_labels`).
            await link_audit_store.retire_versions(src.org, src.namespace, src.name, stopped)
            if reclassed:  # every process reads the declarations again
                await grant_cache.changed(src.org, kind=grant_cache.FIELD_CLASSES)
    key_outputs.forget_declared(src.org)
    log.info(
        "source profile applied: source=%s version=%d digest=%s",
        src.source_id,
        version,
        digest[:16],
    )
    return ProfileAnswer(profile_version=version, digest=digest, changed=True)


def _rows(
    src: KnowledgeSource,
    stored: Sequence[Mapping[str, Any]],
    p: SourceProfile,
    version: int,
    before: StoredProfile,
    actor: str,
    row_version: int,
) -> list[dict[str, Any]]:
    """The rows of `p` at `version`, each keeping who first wrote it, then a removed row
    for each stored row they leave: a trust entry, extractor or facet rule the profile no
    longer holds, and any row another source of the name left (`_own`). A facet rule of
    a kind this build does not read stays as stored, moved only to keep its place among
    the rules this build reads (`source_profile.encode`)."""
    now = utc_now()
    first = {str(r["rule_id"]): r for r in _of(stored, src.source_id)}
    encoded = profiles.encode(p, version, extra=before.extra, stored=before)
    out = []
    for kind, rule_id, value in encoded:
        was = first.get(rule_id, {})
        out.append(
            source_rules.profile_row(
                src,
                kind,
                rule_id,
                value,
                created_by=str(was.get("created_by") or actor),
                created_at=was.get("created_at") or now,
                version=row_version,
            )
        )
    # a facet rule of a kind this build does not read is a later build's, never removed
    written = {rule_id for _, rule_id, _ in encoded} | set(before.unread_facets)
    out += [
        source_rules.removed_from_read(src, r, actor=actor, version=row_version)
        for r in stored
        if str(r["rule_id"]) not in written
        and (r.get("kind") in profiles.ENTRY_KINDS or not _own(r, src.source_id))
    ]
    return out


# ---- previewing ----


async def preview(src: KnowledgeSource, sent: SourceProfile) -> ProfilePreview:
    """What storing `sent` merged over the source's profile would do, with nothing
    written: the rule ids it adds, removes and changes, and the links it would add,
    rewrite (a new authority, trust entry or attributes) and remove on up to
    PREVIEW_ITEMS stored items the caller may read, drawn in a stable order from twice as
    many (`sample_source_uris`), with each item's extractor matches, their spans and a
    little context either side, the keys a write under the change would give its chunks,
    by the write path's matcher (`key_outputs.key_spans`), the facet values it would add,
    remove and keep, with the values its facet rules drop, what its strip rules would
    remove, the machine blocks its block rules read, and whether only a fetch makes the
    item whole under it. All of it is planned over the text a read serves
    (`_as_served`), spans being offsets into that text: a passage a read leaves out gives
    no match, link, key, facet value, strip, block or count. Its links and facet values
    are those a write's derive gives, which reads the same text
    (`item_links_write.served_text`), and its keys those a write gives, read over that
    text with no passage shown (`key_outputs.key_text`). The write reads machine blocks
    over the stored text, which keeps a block written as an HTML comment though no read
    serves it, so for an item with one the preview may list fewer block links and facet
    values than the write gives. An item the caller may not read is neither listed nor
    counted, nor read by a range check, nor is a mirrored copy that search and listing
    do not show the caller (`_readable`), and a stored row this build cannot read refuses
    the preview (`_stored`), as do an extractor version given to another rule
    (`check_versions`) and a fleet the kind's gate cannot read (`kind_gate`, 503
    `rollout_incomplete`). Each listed item is noted at the revision read
    (`note_document`), for the receipts of the update op's dry run. A deployment's rules
    read at most `extraction.DEPLOYMENT_SCAN_CHARS` of each item, which bounds the
    preview's scans. The update op's gate admits a writer of the namespace: a writer
    previews what an admin applies."""
    # Imported here: the link writer and the key outputs module import this module.
    from server.knowledge.app import item_links_write, key_outputs

    with query_step_tag("knowledge.source.profile"):
        _, before = await _stored(src)
        candidate = profiles.merge(before.profile, sent)
        await validate_all(
            src.org,
            src.namespace,
            candidate,
            sent.model_fields_set,
            kind=src.kind,
            unread=before.unread_facet_rules(),
            before=before.profile,
        )
        await check_versions(src, before.profile, candidate)
        rules = profiles.rule_changes(before.profile, candidate)
        # As a derive would apply it, the kind's default rules with its own, both under
        # one read of the kind's gate; none while it cannot be read, as no derive runs.
        if (links := await kind_gate(src.kind)) is None:
            raise machines.rollout_refusal()
        # a write keys its chunks under the source's own profile (`key_outputs.key_profile`)
        own = StoredProfile(candidate, before.version + 1, unread_facets=before.unread_facets)
        # the sent and the stored profile, each as a derive applies it
        after = kind_rules(own, src.kind, links=links)
        after_applied = after.applied.profile
        before_applied = applied_profile(before, src.kind, links=links).profile
        # The profile's extractors and the kind's, compiled in a worker thread, as the
        # derive compiles them, while `link_edges` is on or an extractor has a key output,
        # which keys a write either way. A stored extractor this build does not run, left
        # as it is by the change, holds its links as the derive does.
        specs = profiles.extractor_specs(after_applied.extractors, reference_rules.default_rules())
        loaded = (
            await asyncio.to_thread(compiled_extractors, after_applied)
            if (after_applied.link_edges and after_applied.extractors)
            or any(s.emits_keys for s in specs)
            else NOT_LOADED
        )
        extractors = loaded.compiled
        linking = after_applied.link_edges and any(e.asserts for e in extractors)
        keying = any(e.emits_keys for e in extractors)
        faceting = bool(after_applied.facets or before_applied.facets)
        sample = _Sample(
            extracting=linking,
            keying=keying,
            faceting=faceting,
            stripping=bool(candidate.boilerplate),
            blocking=bool(candidate.blocks),
        )
        strip = strip_of(after.applied, source=src.source_id)
        entries = profiles.strip_entries(candidate)
        namespace = await item_links_write.home_of(src)
        checked = await _readable(src, namespace) if namespace else {}
        # A range check reads the highest number of the items `_readable` keeps, never
        # the store's, which counts the items hidden from the caller.
        known = (
            extraction.highest_numbers(
                loaded.container, map(item_links_write.owner_address, checked)
            )
            if extractors
            else {}
        )
        ext = item_links_write.Extracting(
            loaded,
            known,
            await compiled_facets(
                after.applied, org=src.org, namespace=src.namespace, name=src.name
            ),
        )
        async with contextlib.aclosing(_texts(src, namespace, checked)) as chunks:
            async for rows, served in chunks:
                p, keys = await item_links_write.preview_plan(
                    src.namespace,
                    rows,
                    after.applied,
                    ext,
                    kind_derive=after.derive,
                    notes=PREVIEW_MATCHES_PER_ITEM,
                    beside=key_outputs.rows_matcher(own, rows) if keying else None,
                    served=served,
                )
                strips = await _strips(rows, strip)
                for i, (row, o) in enumerate(zip(rows, p.owners, strict=True)):
                    uri = strip_mirror(row.source_uri, row.tags)
                    if sample.add(
                        uri,
                        row.title,
                        o,
                        keys[i] if keying else None,
                        source_class=fenced_class(row.source_class),
                        stripped=strips[i],
                        refetch=_refetch(row, entries),
                    ):
                        note_document(
                            namespace,
                            row.source_uri,
                            revision=row.revision,
                            doc_version=row.version,
                        )
        answer = sample.answer(rules)
        if namespace and domain.governed(src):
            was = item_links_write.applied_digests(before.profile, before_applied)
            now = item_links_write.applied_digests(candidate, after_applied)
            answer.backfill = await _backfill(src, namespace, was, now)
    return answer


async def _backfill(
    src: KnowledgeSource, namespace: str, was: Mapping[str, str], now: Mapping[str, str]
) -> PreviewBackfill:
    """What the backfill an apply starts would re-derive: every live copy of the source
    when a class this build applies digests otherwise in `now` than in `was`, the class
    digests of the stored and the sent profile (`item_links_write.applied_digests`), else
    none. The copies are counted only for a source shown to every reader of its namespace
    (`served`), as its other sync counts are: a mirrored source's read 0, since its copies
    are each shown only to the readers its access list admits."""
    classes = sorted(c for c, d in now.items() if was[c] != d)
    if not classes or not domain.served(src):
        return PreviewBackfill(classes=classes)
    items = await item_derive_store.live_count(src.org, namespace, domain.copy_tag(src))
    return PreviewBackfill(items=items, classes=classes)


async def _readable(src: KnowledgeSource, namespace: str) -> dict[str, int]:
    """The sampled stored items of the source the caller may read, in the sample's
    order, each with the version of the row that was checked: those a read of the
    namespace serves (`copy_freshness.served`), by the one visibility check of a links
    read (`item_links_read.visible`) over the heads it selects
    (`item_links_read.head_rows`), an ordinary item by the caller's reach and labels, a
    mirrored copy by its access list and, since the sample draws copies the caller did
    not name, only where search and listing show it to them (`ReadPlan.discoverable`).
    The sample is drawn among the copies the caller's label scope admits
    (`sample_source_uris`). The answer may rest on every item returned, listed or not
    (with an extractor a range check reads them all), so it retains the proof of each
    mirrored copy among them: access that ends before the answer is sent refuses it."""
    # Imported here: the links read and the proofs reach the source access module, whose
    # write path imports this one.
    from server.knowledge.app import item_links_read
    from server.knowledge.app.source_corpus import Proofs

    uris = await copy_freshness.served(
        src.org,
        namespace,
        await sources_store.sample_source_uris(
            src.org, namespace, domain.copy_tag(src), 2 * PREVIEW_ITEMS
        ),
    )
    if not uris:
        return {}
    scope = await item_links_read.scope_for(src.org, src.namespace)
    heads = await item_links_read.head_rows(src.org, [(namespace, u) for u in uris])
    seen = await item_links_read.visible(src.org, scope, heads.values())
    # A sample is a listing: a copy search and listing leave out for the caller is no
    # item of it.
    readable = [
        u
        for u in uris
        if (namespace, u) in seen
        and ((a := seen[namespace, u]) is None or scope.plan.discoverable(a))
    ]
    admitted = tuple(a for u in readable if (a := seen[namespace, u]) is not None)
    source_publication.retain(Proofs(scope.plan, admitted))
    checked = {}
    for u in readable:
        admission = seen[namespace, u]
        # A copy's list was checked on the row the plan read, an ordinary item's labels
        # on its head row.
        row = admission.document if admission is not None else heads[namespace, u]
        checked[u] = int(row["version"])
    return checked


async def _texts(
    src: KnowledgeSource, namespace: str, checked: Mapping[str, int]
) -> AsyncGenerator[tuple[list[DocumentRow], dict[str, hidden_text.Served]]]:
    """The first PREVIEW_ITEMS of `checked` still stored at the version its visibility
    check read, a chunk at a time, so a preview plans each chunk before it reads the next
    text, each with what a read serves of its stored text, by address, for those it cuts
    ranges out of (`_as_served`). An item written again since is left out: its new
    row was not checked. A mirrored copy written again also fails its proof, which
    refuses the whole answer."""
    # served: hidden_text.served — each row is read as a read serves it (`_as_served`)
    kept = 0
    for chunk in batched(checked, _PREVIEW_CHUNK):
        wanted = list(chunk[: PREVIEW_ITEMS - kept])
        got = {
            r.source_uri: r
            for r in await documents_store.get_many_by_uris(src.org, namespace, wanted)
        }
        served = [
            _as_served(r)
            for u in wanted
            if (r := got.get(u)) is not None and r.version == checked[u]
        ]
        if served:
            kept += len(served)
            yield [r for r, _ in served], {r.source_uri: s for r, s in served if s is not None}
        if kept >= PREVIEW_ITEMS:
            return


def _as_served(row: DocumentRow) -> tuple[DocumentRow, hidden_text.Served | None]:
    """`row` with the text a read serves, counted as a read of the update op
    (`hidden_reads.served`), and the spans of the passages that text keeps and the
    sections a source's write quoted (`unfurl.served_json`), at their offsets there: what
    a write's derive reads of the stored row
    (`item_links_write.served_text`). A preview's matches, links, keys and counts come
    from no passage a read leaves out, and its key step still gives no key in a kept
    passage, as a write gives none. Stored spans that do not verify serve the stored
    text, as a read does. With it, what the read served, whose `cuts`, the ranges of the
    stored text left out, carry what else holds offsets into that text, such as a turn
    map, onto the served one, and give the places no facet value spans
    (`item_links_write.preview_plan`); None when the read cuts nothing, so the row is its
    stored one."""
    if not row.hidden_json:
        return row, None
    s = hidden_reads.served(
        row.content, row.hidden_json, row.hidden_visible, op="knowledge.source.update"
    )
    if not s.omitted:
        return row, None
    kept = [
        hidden_text.HiddenSpan(p.passage_sha256, p.reason, p.place, p.start, p.end)
        for p in s.passages
    ]
    served_row = row.model_copy(
        update={
            "content": s.text,
            "hidden_json": hidden_text.spans_json(kept, checked=True),
            "unfurl_json": unfurl.served_json(row, s.text, s.cuts),
        }
    )
    return served_row, s


async def _strips(rows: Sequence[DocumentRow], strip: Strip | None) -> list[list[PreviewStrip]]:
    """What the candidate's strip rules would remove from each row's text, as a read
    serves it (`_as_served`): one worker thread call for the rows past
    `anchoring.PARSE_IN_THREAD_CHARS`."""
    if strip is None:
        return [[] for _ in rows]

    def each() -> list[list[PreviewStrip]]:
        out = []
        for r in rows:
            cut = strip(r.content)
            out.append(
                [
                    PreviewStrip(
                        rule=rule_id,
                        start=start,
                        end=end,
                        chars=end - start,
                        excerpt=r.content[start : min(end, start + PREVIEW_STRIP_EXCERPT)],
                    )
                    for start, end, rule_id in cut.removed
                ]
            )
        return out

    return await anchoring.off_loop(sum(len(r.content) for r in rows), each)


def _refetch(row: DocumentRow, entries: Set[str]) -> bool | None:
    """Whether only a fetch makes the row whole under the candidate, whose strip rules
    are `entries`: a strip rule that removed some of its text is gone or changed; None
    when no rule stripped it."""
    held = profiles.stripped_by(domain.json_object(row.metadata))
    return profiles.needs_refetch(held, entries) if held else None


def _link(a: LinkAssertion | LiveRow) -> PreviewLink:
    # Through the wire name: mypy reads the alias as the only constructor keyword.
    return PreviewLink.model_validate(
        {
            "relation": a.relation,
            "from": a.from_address,
            "to": a.to_address,
            "basis": str(a.basis),
            "authority": "strong" if str(a.authority) == "strong" else "lead",
            "authority_rule": a.authority_rule,
            "asserter": a.asserter,
        }
    )


class _Sample:
    """A preview's sums and listed items, as the plans of its chunks come in; while
    `extracting`, each item's extractor matches and the sums of what they matched and
    dropped; with `keying`, each item's keys and the sums of the keys and of the key
    matches that give none; with `faceting`, each item's facet values and drops and
    their sums; with `stripping`, each item's stripped passages and whether only a fetch
    makes it whole, and the sums of both; with `blocking`, each item's blocks as read and
    the sums of the untrusted, invalid and malformed ones."""

    def __init__(
        self,
        *,
        extracting: bool = False,
        keying: bool = False,
        faceting: bool = False,
        stripping: bool = False,
        blocking: bool = False,
    ) -> None:
        self.extracting = extracting
        self.keying = keying
        self.faceting = faceting
        self.stripping = stripping
        self.blocking = blocking
        self.sampled = 0
        self.items: list[PreviewItem] = []
        self.totals: Counter[str] = Counter()
        self.reasons: Counter[str] = Counter()  # the extractors' drops, by reason
        self.truncated = False

    def add(
        self,
        uri: str,
        title: str,
        o: Owned,
        keyed: KeyRun | None = None,
        *,
        source_class: str,
        stripped: Sequence[PreviewStrip] = (),
        refetch: bool | None = None,
    ) -> bool:
        """Count one sampled item; whether it is listed, its title, matches and keys
        shown."""
        self.sampled += 1
        spans, no_key = keyed if keyed is not None else ([], Counter[str]())
        self.totals.update(no_key)
        self.totals["keys"] += len(spans)
        reasons = o.counts.reasons
        added: list[PreviewLink] = []
        changed: list[PreviewLink] = []  # kept, with a new authority, entry or attributes
        for w in o.links.inserts:
            (changed if w.key in o.rewrites else added).append(_link(w.assertion))
        removed = [_link(t) for t in o.links.tombstones]
        invalid = {r: n for r, n in reasons.items() if r in INVALIDS}
        # an extractor's reason is counted again under its label (`<label>:<reason>`)
        dropped = {
            r: n
            for r, n in reasons.items()
            if r not in INVALIDS and r not in REFUSALS and r not in _STORED_AS and ":" not in r
        }
        if o.counts.capped:
            dropped["capped"] = dropped.get("capped", 0) + o.counts.capped
        unchanged = max(0, o.kept - len(added) - len(changed))
        extracted = o.entry.extractors.values()
        matched = sum(c.matched for c in extracted)
        # every candidate found: the accepted ones and those a rule did not accept
        found = matched
        for c in extracted:
            self.reasons.update(c.dropped)
            found += sum(n for r, n in c.dropped.items() if r in reference_rules.REASONS)
        self.totals.update(
            added=len(added),
            changed=len(changed),
            removed=len(removed),
            unchanged=unchanged,
            refused=sum(o.counts.refused.values()),
            invalid=sum(invalid.values()),
            dropped=sum(dropped.values()),
            items_changed=int(bool(added or changed or removed)),
            matched=matched,
            read_in_part=int(any(c.read_in_part for c in extracted)),
        )
        notes = o.entry.notes
        facet_list, facet_drops, facets_dropped = _facets(o) if self.faceting else ([], {}, 0)
        self.totals.update(f"facets_{f.change}" for f in facet_list)
        self.totals["facets_dropped"] += facets_dropped
        facet_changed = any(f.change != "unchanged" for f in facet_list)
        blocks = _blocks(o.entry.blocks) if self.blocking else []
        self.totals["stripped"] += len(stripped)
        self.totals["refetch"] += bool(refetch)
        self.totals.update(f"block_{b.state}" for b in blocks if b.state != "valid")
        self.totals["block_untrusted"] += sum(b.state == "valid" and not b.trusted for b in blocks)
        listed = added or changed or removed or o.counts.refused or invalid or dropped
        shown = facet_changed or facet_drops or notes or spans or stripped or blocks or refetch
        if not (listed or shown):
            return False
        if len(self.items) == PREVIEW_LISTED:
            self.truncated = True
            return False
        if max(len(added), len(changed), len(removed)) > PREVIEW_LINKS:
            self.truncated = True
        if (
            len(spans) > PREVIEW_KEYS_PER_ITEM
            or len(facet_list) > PREVIEW_FACETS_PER_ITEM
            or len(stripped) > PREVIEW_STRIPS_PER_ITEM
            or len(blocks) > PREVIEW_BLOCKS_PER_ITEM
        ):
            self.truncated = True
        keys = sorted(spans, key=lambda s: (s.start, s.end))[:PREVIEW_KEYS_PER_ITEM]
        self.items.append(
            PreviewItem(
                source_uri=uri,
                title=title,
                source_class=source_class,
                added=added[:PREVIEW_LINKS],
                changed=changed[:PREVIEW_LINKS],
                removed=removed[:PREVIEW_LINKS],
                unchanged=unchanged,
                refused=dict(o.counts.refused),
                invalid=invalid,
                dropped=dropped | facet_drops,
                matches=[_match(n) for n in notes] if self.extracting else None,
                matches_total=found if self.extracting else None,
                keys=[_key(s) for s in keys] if self.keying else None,
                keys_total=len(spans) if self.keying else None,
                facets=facet_list[:PREVIEW_FACETS_PER_ITEM] if self.faceting else None,
                stripped=list(stripped[:PREVIEW_STRIPS_PER_ITEM]) if self.stripping else None,
                blocks=blocks[:PREVIEW_BLOCKS_PER_ITEM] if self.blocking else None,
                refetch=refetch,
            )
        )
        return True

    def answer(self, rules: Mapping[str, profiles.RuleChanges]) -> ProfilePreview:
        keys = (
            "items_changed",
            "added",
            "changed",
            "removed",
            "unchanged",
            "refused",
            "invalid",
            "dropped",
        )
        totals = {k: self.totals[k] for k in keys}
        if self.extracting:
            totals["matched"] = self.totals["matched"]
            totals["read_in_part"] = self.totals["read_in_part"]
            # `match_<reason>`: a match reason such as `invalid` names no link count
            totals |= {f"match_{r}": n for r, n in sorted(self.reasons.items())}
        if self.keying:
            keyed = ("keys", KEY_HIDDEN, KEY_TOO_LONG, KEY_CAPPED, KEY_READ_IN_PART)
            totals |= {k: self.totals[k] for k in keyed}
        if self.faceting:
            totals |= {k: self.totals[k] for k in _FACET_TOTALS}
        if self.stripping or self.totals["refetch"]:
            totals |= {k: self.totals[k] for k in ("stripped", "refetch")}
        if self.blocking:
            totals |= {k: self.totals[k] for k in _BLOCK_TOTALS}
        return ProfilePreview(
            sampled=self.sampled,
            items=self.items,
            totals=totals,
            rules=dict(rules),
            truncated=self.truncated,
        )


# A preview's facet sums, with each value's change and the values its rules dropped.
_FACET_TOTALS: Final = ("facets_added", "facets_removed", "facets_unchanged", "facets_dropped")
# A preview's block sums: the blocks a listed author did not write, and those ignored.
_BLOCK_TOTALS: Final = ("block_untrusted", "block_invalid", "block_malformed")


def _blocks(ev: machine_blocks.Evaluated | None) -> list[PreviewBlock]:
    """Every block an item's derive read, in text order, with whether its author is
    listed in its rule."""
    if ev is None:
        return []
    return [
        PreviewBlock(
            block=o.rule.id,
            author=o.author,
            state=o.state,
            trusted=o.trusted,
            reason=o.reason or None,
        )
        for o in ev.outcomes
    ]


def _facets(o: Owned) -> tuple[list[PreviewFacet], dict[str, int], int]:
    """An item's facet values under the change, those it adds and removes first, then
    those it keeps; its facet drops as `facet:<rule id>:<reason>`, a template rule no
    generation of which matched counted `template_unmatched`; and the values its rules
    dropped, as a sync counts them: a template that matched no generation drops none."""
    res = o.entry.facets or facets.FacetResult()
    added: list[PreviewFacet] = []
    kept: list[PreviewFacet] = []
    for v in res.values:
        live = o.facets_live.get(facets.FacetKey(v.field, v.value))
        held = live is not None and not live.removed
        (kept if held else added).append(
            PreviewFacet(
                field=v.field,
                value=v.value,
                type=v.type,
                rule_id=v.rule_id,
                change="unchanged" if held else "added",
            )
        )
    removed = [
        PreviewFacet(
            field=t.field, value=t.value, type=t.value_type, rule_id=t.rule_id, change="removed"
        )
        for t in o.facets.tombstones
    ]
    drops = {f"{facets.COUNT_PREFIX}{k}": n for k, n in res.dropped.items()}
    drops |= {
        f"{facets.COUNT_PREFIX}{r}:{facets.TEMPLATE_UNMATCHED}": n for r, n in res.unmatched.items()
    }
    return [*added, *removed, *kept], drops, sum(res.dropped.values())


def _key(s: KeySpan) -> PreviewKey:
    return PreviewKey(kind=s.kind, value=s.value, span=(s.start, s.end))


def _match(n: extraction.MatchNote) -> PreviewMatch:
    return PreviewMatch(
        extractor=n.extractor,
        field=n.field,
        span=n.span,
        text=n.text,
        before=n.before,
        after=n.after,
        address=n.address,
        outcome=n.outcome,
    )
