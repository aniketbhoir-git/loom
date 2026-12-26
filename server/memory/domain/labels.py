"""Who writes, for the labels a write carries (docs/architecture/labels.md).

A request is written by a bot or by a person (`writer_of`), and belongs to one run family:
the subject whose runs its reads may join (`principal_of`). A bot that holds a person's
delegation, or a trusted caller acting for a person, reads in the bot's family; a person's
own token and a public client read in the person's. A personal agent writes by the
person's rule but reads in a family of its own, its subject: the person's runs take none
of its reads. The rule reads the token's verified claims only (`Claims`): the app layer
copies them out of the request's authorization, with the person behind the credential, so
this module stays pure.

A run's reads are recorded under its run key (`run_key`), and a bot's also under the key
of the token it read with (`token_run_key`): a write of the bot outside any run is
labelled from what that token read for the same delegator and audience.

A write's label is computed from what the app layer gathered (`Evidence`) and what holds
for its target (`TargetFacts`) by `compute`: the entries a reader of the row must hold,
the namespaces the removal rules dropped, or the refusal when no label can be computed.

A key has one current version across a target and its shadow: `pair_of` splits a key's
live versions under both names into the one a request is served and the rest, and a
revision stores the `union` of the label it replaces and its own, held to the width limit
where it widens the label (`widened`).

A worker derives only from rows `derivable` keeps, and a derived row with text of its own
carries their removals (`removals_of`).

A read that serves a mirrored document is recorded as item entries (`ItemEntry`) under each
run that holds it and under the reader's writer identity; `item_evidence` keeps those that
attribute a write.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Any, Final, Literal, cast

from server.core import label_scope, naming, set_ids
from server.core.errors import LabelledCopyRefusedError
from server.core.label_scope import (
    PERSON_ENTRY_PREFIX,
    ItemRef,
    LabelScope,
    RemovalRule,
    entry_namespace,
    person_parts,
)
from server.core.label_scope import is_person_entry as is_person_entry
from server.core.label_scope import person_of as person_of
from server.core.principals import BOT_CREDENTIALS, PERSON_CREDENTIALS, bot_of

WriterRule = Literal["bot", "person"]
WriterKind = Literal[
    "registered_bot",
    "agent",
    "service_account",
    "minted",
    "workload",
    "person",
    "personal_agent",
    "public_client",
]
# The rule each credential kind a token names (`ck`) follows.
RULE_OF: Final[Mapping[str, WriterRule]] = MappingProxyType(
    {**dict.fromkeys(BOT_CREDENTIALS, "bot"), **dict.fromkeys(PERSON_CREDENTIALS, "person")}
)
# The writer rule and kind of a label no write computed (`stored_label` of a
# server-internal write): it names no writer.
NOT_COMPUTED: Final = ""


@dataclass(frozen=True, slots=True)
class Claims:
    """What the writer rule reads of a request's token. `person` is the person behind the
    credential (a sign-in, a personal token, a root user token; '' for any other);
    `bot_flagged` whether the token carries a registered bot's flags; `credential_kind`
    the kind the token names (its `ck` claim; '' for a token minted without one)."""

    subject: str
    token_id: str = ""
    act: str = ""
    impersonated_by: str = ""
    is_service_account: bool = False
    creator: str = ""
    reads_as_creator: bool = False
    bot_flagged: bool = False
    person: str = ""
    credential_kind: str = ""


@dataclass(frozen=True, slots=True)
class Principal:
    """The writer of a request: its token's subject, the bot a delegation reads for
    (`act`), the trusted caller acting for the subject (`impersonated_by`), the writer rule
    and kind, the run family, the token's id, and the subject a bot reads for ('' on its
    own token)."""

    subject: str
    act: str
    impersonated_by: str
    rule: WriterRule
    kind: WriterKind
    family: str
    token_id: str
    delegator: str

    @property
    def principal_set(self) -> str:
        """The three principals of the request, as a row stores them."""
        return f"{self.subject}|{self.act}|{self.impersonated_by}"

    @property
    def bot_name(self) -> str:
        """The registered name of the bot whose family this is (`x` for `sa:x` and its
        agents `sa:x:<agent>`); '' for a family that is no bot."""
        return bot_of(self.family)


def writer_of(claims: Claims | None) -> tuple[WriterRule, WriterKind]:
    """The writer rule and kind of a request: the kind its token names, else the kind its
    other claims show, first match wins. With auth off every request is the one person's."""
    if claims is None:
        return "person", "person"
    kind = claims.credential_kind
    if claims.impersonated_by:
        # A trusted caller acting for a person follows the bot rules, whatever its token is.
        bot_kind = kind if RULE_OF.get(kind) == "bot" else "registered_bot"
        return "bot", cast("WriterKind", bot_kind)
    if kind in RULE_OF:
        # A delegation token of a public client names `public_client`: it acts for the
        # person it signed in, and follows the person rules.
        return RULE_OF[kind], cast("WriterKind", kind)
    if claims.act:
        # A delegation token minted without a kind: the bot reads as the person.
        return "bot", "registered_bot"
    if claims.is_service_account and claims.creator and claims.reads_as_creator:
        return "person", "personal_agent"
    if claims.is_service_account:
        return "bot", "registered_bot" if claims.bot_flagged else "service_account"
    if claims.person:
        return "person", "person"
    return "bot", "minted"


def principal_of(claims: Claims | None) -> Principal | None:
    """The writer of a request; None with auth off, where no run has a family."""
    if claims is None:
        return None
    rule, kind = writer_of(claims)
    if claims.act and rule == "bot":
        family = claims.act
    elif claims.impersonated_by:
        family = claims.impersonated_by
    else:
        family = claims.subject
    acted_for = bool(claims.act or claims.impersonated_by)
    return Principal(
        subject=claims.subject,
        act=claims.act,
        impersonated_by=claims.impersonated_by,
        rule=rule,
        kind=kind,
        family=family,
        token_id=claims.token_id,
        delegator=claims.subject if acted_for else "",
    )


def run_key(run_id: str) -> str:
    """The run key a run's reads are recorded under."""
    return f"run:{run_id}"


def token_run_key(p: Principal, audience: str) -> str:
    """The run key a bot's reads are recorded under for its token, per delegator and
    audience ('' for none)."""
    return f"tok:{p.token_id}:{p.delegator}:{audience}"


# --- Computing a write's label ------------------------------------------------------------

Declaration = Literal["", "external", "implicit", "complete"]
RefusalReason = Literal[
    "derived_from_mirror", "label_too_wide", "derivation_required", "derivation_pending"
]


@dataclass(frozen=True, slots=True)
class Evidence:
    """What a write's label is computed from, each as label entries ('<ns>#<inc>', or a
    person entry whole): the request run and its parent chain (`run`, only when the run is
    in the writer's family, `run_present`; a person's only where the target labels people's
    writes), whether a run of it or the cited run lost reads (`run_incomplete`), and the
    audiences its reads were made for (`run_audiences`, with those of a cited run of the
    writer's own family); a bot's token run for the write's delegator and audience
    (`token_run`); a cited run (`cited_run`, accepted when `cited`), and the audiences of one
    a companion writer cites (`cited_audiences`); the entries the readable `derived_from`
    items contribute; the declared `labels` (`declared`, sent when `labels_given`, `[]`
    included), of which `unread` are those of namespaces the writer does not read; whether
    that `[]` is an ingest op's own, given only when no run of the write recorded a read
    (`implicit`); the audience the write is made for (`request_audience`); and
    `derived_from_complete` (`complete`)."""

    run: tuple[str, ...] = ()
    run_recorded: bool = False
    run_present: bool = False
    run_incomplete: bool = False
    run_audiences: tuple[str, ...] = ()
    token_run: tuple[str, ...] = ()
    token_recorded: bool = False
    cited_run: tuple[str, ...] = ()
    cited: bool = False
    cited_audiences: tuple[str, ...] = ()
    derived_from: tuple[str, ...] = ()
    derived_from_given: bool = False
    declared: tuple[str, ...] = ()
    labels_given: bool = False
    unread: tuple[str, ...] = ()
    implicit: bool = False
    request_audience: str = ""
    complete: bool = False


@dataclass(frozen=True, slots=True)
class TargetFacts:
    """What holds now for the target of a write: its default label, whether the public
    reaches it, the input namespaces granted to the public, those granted to everyone in
    the org with the removal rule each takes (`everyone` or `org_readable`), the input
    namespaces that are access mirrors, the person writer's own personal collection ('' for
    any other writer), and whether the target labels people's writes from their runs
    (`label_person_writes`)."""

    namespace: str
    default_label: frozenset[str] = frozenset()
    public_reachable: bool = False
    granted_public: frozenset[str] = frozenset()
    granted_everyone: Mapping[str, RemovalRule] = field(
        default_factory=lambda: MappingProxyType({})
    )
    mirrors: frozenset[str] = frozenset()
    personal_collection: str = ""
    label_person_writes: bool = False


@dataclass(frozen=True, slots=True)
class ItemEntry:
    """One per-item read a run record holds: the item, the person it was read as ('' for a
    bot read under an audience), the person a delegated or acting-for read was made for
    ('' for none), the audience it was read for, its newest read and the run key it is
    recorded under."""

    item: ItemRef
    reader_person: str
    delegator: str
    audience: str
    read_at: datetime
    key: str


@dataclass(frozen=True, slots=True)
class ItemEvidence:
    """The per-item reads that attribute a write (`entries`), whether a key they were
    gathered under lost item reads (`incomplete`), each mirror a run read with no item
    entry of it under that run (`mirror_without_items`: a read a build that records no
    items served), and whether a level held more item entries than were read
    (`truncated`)."""

    entries: tuple[ItemEntry, ...] = ()
    incomplete: bool = False
    mirror_without_items: tuple[str, ...] = ()
    truncated: bool = False


def item_evidence(
    items: Iterable[ItemEntry],
    mirror_reads: Iterable[tuple[str, str]],
    *,
    incomplete: bool,
    writer_key: str,
    context: tuple[str, str] | None,
    truncated: bool = False,
) -> ItemEvidence:
    """The item evidence of a write's item entries and of `mirror_reads`, the `(run key,
    mirror)` of each read row of a mirror its run records hold. An entry under the writer
    identity key `writer_key` attributes only when its (delegator, audience) is `context`,
    the write's own, for a writer that keeps contexts apart (None for any other); an entry
    under a run attributes whatever its context. A mirror a run read is without items
    unless a kept entry of it is recorded under that run: the item a read records goes
    under the run that holds its read row, so one read in another run, or under the writer
    identity key alone, says nothing of what that run read. `truncated`: whether a level of
    those reads held more item entries than it returned."""
    kept = tuple(
        e
        for e in items
        if context is None or e.key != writer_key or (e.delegator, e.audience) == context
    )
    held = {(e.key, e.item.mirror) for e in kept}
    bare = {mirror for key, mirror in mirror_reads if (key, mirror) not in held}
    return ItemEvidence(kept, incomplete, tuple(sorted(bare)), truncated)


@dataclass(frozen=True, slots=True)
class Refusal:
    """Why a write's label cannot be computed or stored: the wire reason, the namespaces
    the writer read or declared that it names, for `label_too_wide` its cause (`width`, or
    `persons` for a label of more than one person), and the setting that makes the refusal
    apply (`label_person_writes`; '' for none)."""

    reason: RefusalReason
    namespaces: tuple[str, ...] = ()
    cause: str = ""
    setting: str = ""


@dataclass(frozen=True, slots=True)
class LabelSet:
    """A write's label: the entries a reader must hold, the removal entries
    ('<ns>#<inc>:<rule>') of what the removal rules dropped, the writer rule and kind
    (`NOT_COMPUTED` for a label no write computed), the declaration it rests on
    (`external` for content from outside Loom, `implicit` for an ingest write whose runs
    recorded no read, `complete` for one built from its declarations alone), whether a
    write computed it (`checked`; false for a stored label that a server-internal write
    keeps), and the run and items it cites (`memory:<ns>/<key>`, `knowledge:<ns>/<uri>`).
    The write's audit row keeps those, the namespaces only the bot's token run read, left
    out because its run recorded reads (`token_run_excluded`), those its runs read that a
    declared-complete label leaves out (`excluded_reads`), and the bot a public client's
    delegation reads for (`act`)."""

    entries: tuple[str, ...]
    reach_removed: tuple[str, ...]
    writer_rule: WriterRule | Literal[""]
    writer_kind: WriterKind | Literal[""]
    declaration: Declaration = ""
    checked: bool = True
    derived_from_run: str = ""
    derived_from: tuple[str, ...] = ()
    token_run_excluded: tuple[str, ...] = ()
    excluded_reads: tuple[str, ...] = ()
    act: str = ""

    @property
    def label_set_id(self) -> int:
        """The id of the entries (`set_ids.set_id`); 0 when there is none."""
        return set_ids.set_id(self.entries)

    @property
    def names(self) -> tuple[str, ...]:
        """The namespaces of the entries, sorted, as a refusal or an answer names them
        (`input_namespaces`)."""
        return tuple(sorted({entry_namespace(e) for e in self.entries}))

    @property
    def person(self) -> str:
        """The person of the label's person entry, whose row it is ('' for none)."""
        return next((person_of(e) for e in self.entries if is_person_entry(e)), "")

    def to_json(self) -> dict[str, Any]:
        """The label as a JSON object, for a write that stores it later (`from_json`)."""
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> LabelSet:
        """The label `to_json` gave, its lists read back as tuples; a key of a later build
        is left out."""
        known = {f.name for f in dataclasses.fields(cls)}
        fields: dict[str, Any] = {
            k: tuple(v) if isinstance(v, list) else v for k, v in raw.items() if k in known
        }
        return cls(**fields)


def person_entry(audience: str, family: str) -> str:
    """The entry a read for the single-person audience `user:<P>` gives a write of the bot
    family `family`: `user:<p>/<family>`, the person lower-cased."""
    return f"{audience.lower()}/{family}"


def _plain(entry: str) -> str:
    """The plain person entry `user:<p>` of a person entry or a single-person audience, the
    person lower-cased: served to the person alone."""
    return f"{PERSON_ENTRY_PREFIX}{person_of(entry)}"


def _normal(entry: str, family: str) -> str:
    """A person entry as a write of `family` carries it: `user:<p>/<family>` kept, any
    other bot's form read as the plain `user:<p>`."""
    _, bot = person_parts(entry)
    plain = _plain(entry)
    return f"{plain}/{bot}" if bot == family else plain


def compute(
    ev: Evidence,
    t: TargetFacts,
    rule: WriterRule,
    kind: WriterKind,
    *,
    max_namespaces: int,
    family: str,
) -> LabelSet | Refusal:
    """A write's label, or the first refusal that applies: a person's write from a run
    that lost reads, that continues one or that cites one, or a personal agent's that
    declares nothing, into a target that labels people's writes; a mirror in what it read;
    a label that names more than `max_namespaces` namespaces after the removals, or more
    than one person; a bot's write that declares no derivation (or declares content from
    outside Loom after reading some). `family` is the writer's run family, which a person
    entry of a bot's write names."""
    if ev.complete:
        # Declared complete (the app admitted only a bot registered to declare): its
        # declarations alone; what its runs read is audited, never added.
        if not (ev.derived_from_given or ev.labels_given):
            return Refusal("derivation_required")
        gathered = {*ev.derived_from, *ev.declared}
    elif rule == "bot":
        # A bot's token run counts only when its run and chain recorded nothing.
        base = ev.run if ev.run_recorded else ev.token_run
        gathered = {*base, *ev.derived_from, *ev.cited_run, *ev.declared}
    else:
        # A person's run is read only where the target labels people's writes; elsewhere
        # the person's own reach stands in for it.
        if t.label_person_writes and ev.run_incomplete:
            return Refusal("derivation_pending")
        declared = ev.derived_from_given or ev.labels_given
        if (
            t.label_person_writes
            and kind == "personal_agent"
            and not (ev.run_present or ev.cited or declared)
        ):
            return Refusal("derivation_required", setting="label_person_writes")
        base = ev.run if t.label_person_writes else ()
        gathered = {*base, *ev.derived_from, *ev.cited_run, *ev.declared}
    persons = _persons(ev, gathered, rule, family)
    gathered = {e for e in gathered if not is_person_entry(e)}
    if len({person_of(e) for e in persons}) > 1:
        return Refusal("label_too_wide", tuple(sorted(persons)), cause="persons")
    # A mirror's items each have their own readers: never removed, never stored.
    mirrors = sorted({entry_namespace(e) for e in gathered if entry_namespace(e) in t.mirrors})
    if mirrors:
        return Refusal("derived_from_mirror", tuple(mirrors))
    entries, removed = _removals(gathered, t, rule, frozenset(ev.unread))
    # A person entry is never removed, and counts as one namespace.
    if (wide := widened([*entries, *persons], (), max_namespaces)) is not None:
        return wide
    declaration: Declaration = ""
    if ev.complete:
        declaration = "complete"
    elif rule == "bot":
        if ev.labels_given and not ev.declared:
            # `labels: []` declares content from outside Loom: what the run read refuses it.
            outside = sorted({entry_namespace(e) for e in (*ev.run, *ev.token_run)} - {t.namespace})
            if outside:
                return Refusal("derivation_required", tuple(outside))
            # A person entry rests on what was read for that person, as below.
            if not persons:
                declaration = "external"
        elif not ev.run_recorded and not ev.token_recorded:
            if not (ev.labels_given or ev.derived_from_given or ev.cited):
                return Refusal("derivation_required")
            if not entries and not persons:
                declaration = "external"
    if ev.implicit and not ev.complete and not ev.declared:
        # An ingest write's own `labels: []`, given only when no run of it recorded a read.
        declaration = "implicit"
    kept = {entry_namespace(e) for e in entries}
    return LabelSet(
        tuple(sorted({*entries, *persons})),
        tuple(sorted(removed)),
        rule,
        kind,
        declaration=declaration,
        token_run_excluded=_token_run_excluded(ev, t, rule, kept),
        excluded_reads=_excluded_reads(ev, t, rule, kept),
    )


def _persons(ev: Evidence, gathered: set[str], rule: WriterRule, family: str) -> set[str]:
    """The person entries of a bot's write: one per single-person audience its reads or
    the write were made for, naming the bot's family (none for a declared-complete write),
    the plain form for a run a companion writer cites, and those the gathered entries
    carry. A person's write carries none: the person may share what is theirs, and a
    person entry a person declares is refused before the rules run."""
    if rule != "bot":
        return set()
    persons: set[str] = set()
    if not ev.complete:
        audiences = {ev.request_audience, *ev.run_audiences}
        persons |= {person_entry(a, family) for a in audiences if is_person_entry(a)}
        persons |= {_plain(a) for a in ev.cited_audiences if is_person_entry(a)}
    persons |= {_normal(e, family) for e in gathered if is_person_entry(e)}
    return persons


def _token_run_excluded(
    ev: Evidence, t: TargetFacts, rule: WriterRule, kept: set[str]
) -> tuple[str, ...]:
    """The namespaces a bot's token run read that its label leaves out because its run
    recorded reads, but for those every reader of the target reaches anyway: audited,
    never added."""
    if rule != "bot" or not ev.run_recorded or ev.complete:
        return ()
    return _dropped(ev.token_run, t, rule, kept)


def _excluded_reads(
    ev: Evidence, t: TargetFacts, rule: WriterRule, kept: set[str]
) -> tuple[str, ...]:
    """What a declared-complete write's runs read that its label leaves out, but for what
    every reader of the target reaches anyway: audited, never added."""
    if not ev.complete:
        return ()
    return _dropped((*ev.run, *ev.token_run, *ev.cited_run), t, rule, kept)


def _dropped(
    read: Iterable[str], t: TargetFacts, rule: WriterRule, kept: set[str]
) -> tuple[str, ...]:
    """The namespaces of the read entries `read` that the label leaves out (not in `kept`),
    sorted, but for those every reader of the target reaches anyway."""
    names = {entry_namespace(e) for e in read if not is_person_entry(e)}
    return tuple(sorted(n for n in names - kept if _removal(n, t, rule) is None))


def _removal(namespace: str, t: TargetFacts, rule: WriterRule) -> str | None:
    """Why every reader of the target reaches `namespace` anyway: '' for the target itself
    and a person's own personal collection, which leave no entry; the removal rule
    otherwise; None when a reader must hold it."""
    if namespace == t.namespace or (rule == "person" and namespace == t.personal_collection):
        return ""
    if namespace in t.default_label:
        return "default_label"
    if namespace in t.granted_public:
        return "public"
    if not t.public_reachable and namespace in t.granted_everyone:
        return t.granted_everyone[namespace]
    return None


def _removals(
    gathered: set[str], t: TargetFacts, rule: WriterRule, unread: frozenset[str]
) -> tuple[list[str], list[str]]:
    """The entries a reader must hold, and the removal entries of those every reader of the
    target reaches anyway: the target itself, a person's own personal collection, the
    target's default label, what the public reaches, and what everyone in the org reaches
    when the public does not reach the target. An `unread` entry stays whatever these
    rules would say of it, so neither the label nor a refusal says what the grants of a
    namespace the writer does not read hold."""
    entries: list[str] = []
    removed: list[str] = []
    for e in sorted(gathered):
        why = _removal(entry_namespace(e), t, rule)
        if why == "":
            continue  # the target itself, or a person's own personal collection
        if why is None or e in unread:
            entries.append(e)
        else:
            removed.append(f"{e}:{why}")
    return entries, removed


def widened(
    entries: Sequence[str], over: Iterable[RowLabel], max_namespaces: int
) -> Refusal | None:
    """The `label_too_wide` refusal of a label of `entries` built over the stored labels
    `over` (none for a computed label, the replaced version's for a union, the merged
    rows' for a summary) when it names more than `max_namespaces` namespaces and more
    than each of them: the limit binds where a write widens a label, so a write that adds
    no namespace to a row stored under a higher limit keeps that row's label."""
    widest = max((len(_names(held)) for held, _removed in over), default=0)
    names = _names(entries)
    if len(names) <= max(max_namespaces, widest):
        return None
    return Refusal("label_too_wide", tuple(names), cause="width")


def _names(entries: Iterable[str]) -> list[str]:
    """The namespaces `entries` name, sorted, each once (a person entry whole)."""
    return sorted({entry_namespace(e) for e in entries})


# --- One current version per key --------------------------------------------------------

# A stored row's label: its entries (`input_namespaces`) and its removals (`reach_removed`).
RowLabel = tuple[tuple[str, ...], tuple[str, ...]]
# The label of a target row that names and drops no namespace.
UNLABELLED: Final[RowLabel] = ((), ())


def _column(row: Any, name: str, default: Any = None) -> Any:
    return row.get(name, default) if isinstance(row, Mapping) else getattr(row, name, default)


def row_label(row: Any) -> RowLabel:
    """The label a stored row carries (a mapping or an object with the columns as
    attributes): `((), ())` for a row of a target that dropped no namespace."""
    return (
        tuple(sorted({str(e) for e in _column(row, "input_namespaces") or ()})),
        tuple(sorted({str(e) for e in _column(row, "reach_removed") or ()})),
    )


def joined(*labels: RowLabel) -> RowLabel:
    """The label of a row built from every row of `labels`: each entry and each removal
    any of them carries, sorted."""
    entries = {e for label, _ in labels for e in label}
    removed = {r for _, rs in labels for r in rs}
    return tuple(sorted(entries)), tuple(sorted(removed))


@dataclass(frozen=True, slots=True)
class Pair[R]:
    """A key's live versions under a target and its shadow, as one request sees them.
    `served` is the newest version the request's label scope admits, under either name
    (after a rollback both names may hold a live version), or None; `hidden` the versions
    it does not admit; `live` every live version. A write compares against `served`
    alone, and a hidden version is never compared, inherited, counted or named."""

    served: R | None
    hidden: tuple[R, ...]
    live: tuple[R, ...]

    def others(self, namespace: str) -> tuple[R, ...]:
        """Every live version under another name than `namespace`, the name a keyed write
        stored its row under or a delete removed its served version from: what goes with
        that row (a version under the same name is the one the row replaces)."""
        return tuple(r for r in self.live if _column(r, "namespace") != namespace)

    def admitted(self, rows: Sequence[R]) -> tuple[R, ...]:
        """The versions of `rows`, the pair's own, that the request's label scope admits:
        a write judges each it would remove as it judges the version it is served."""
        return tuple(r for r in rows if not any(r is h for h in self.hidden))


def pair_of[R](
    rows: Sequence[R], scope: LabelScope, *, own_actor: str = "", table: str = ""
) -> Pair[R]:
    """Split a key's live versions by `label_scope.admits`: the served one is the admitted
    version with the highest `version`. `own_actor` and `table` admit the writer's own
    versions on a table whose rows carry their writer (`label_scope.OWN_ACTOR_COLUMNS`),
    for a write that revises or deletes them."""
    admitted: list[R] = []
    hidden: list[R] = []
    for row in rows:
        ok = label_scope.admits(row, scope, own_actor=own_actor, table=table)
        (admitted if ok else hidden).append(row)
    served = max(admitted, key=lambda r: int(_column(r, "version", 0) or 0), default=None)
    return Pair(served=served, hidden=tuple(hidden), live=tuple(rows))


def labelled(label: RowLabel) -> bool:
    """Whether a row of `label` carries a label entry or a removal."""
    return bool(label[0] or label[1])


def union(replaced: RowLabel, new: LabelSet) -> LabelSet:
    """`new` with the entries and removals of the version it replaces added: a revision
    keeps every namespace the replaced text came from, lapsed removals included. The
    writer's fields are `new`'s. The caller holds it to the width limit (`widened`)."""
    entries, removed = joined(replaced, (new.entries, new.reach_removed))
    if (entries, removed) == (new.entries, new.reach_removed):
        return new
    return dataclasses.replace(new, entries=entries, reach_removed=removed)


def stored_label(replaced: RowLabel, computed: LabelSet | None) -> LabelSet | None:
    """The label a keyed write stores over a served version of `replaced`: its computed
    label with `replaced` added (`union`). A write that computed none (a server-internal
    write) stores `replaced` itself when it names or drops a namespace, so a value built
    over labelled text reaches no reader the text did not. Only its entries and removals
    are stored: the write's audit row records the computed label alone."""
    if computed is not None:
        return union(replaced, computed)
    if not labelled(replaced):
        return None
    entries, removed = replaced
    return LabelSet(
        entries=entries,
        reach_removed=removed,
        writer_rule=NOT_COMPUTED,
        writer_kind=NOT_COMPUTED,
        checked=False,
    )


def refuse_labelled_copy(row: object, op: str, *, into: str | None) -> None:
    """Refuse `op`'s copy of `row` into `into` when the copy would be served wider than
    `row` is, or carry a removal out of its namespace (`label_scope.copy_widens`): the
    copy is stored in the destination itself, whose reads check no label set, and whose
    removal summary lists none of the row's removals, so a removal would never lapse
    there. `into` None: a store with no label columns, `memory.promote`'s. `derived_from_run`
    alone is no label: no read checks it."""
    if label_scope.copy_widens(row, into):
        raise LabelledCopyRefusedError(
            f"{op} refuses a memory written from reads of other namespaces or carrying a "
            "removal: it is served only to readers those namespaces allow, and a copy "
            "elsewhere carries no such check."
        )


# --- Derived rows --------------------------------------------------------------------


def derivable[R: Mapping[str, Any]](rows: Sequence[R], *, gated: bool) -> tuple[list[R], int]:
    """The rows a derivation may read, and how many it left out. A shadow row, or any row
    carrying a label set, never feeds a derivation: the derived row would serve its content
    under no label. Before every live build carries a derived row's removals (`gated`,
    `label_scope.DERIVED_LABEL_MIGRATION`), neither does a row carrying removals, which an
    older build's rewrite of the derived row would drop. Each row holds `namespace`,
    `label_set_id` and `reach_removed`: a read that left one out raises KeyError, never
    feeds a row of unknown label to a model."""
    kept = [
        r
        for r in rows
        if not naming.is_shadow(str(r["namespace"]))
        and int(r["label_set_id"]) == 0
        and (gated or not r["reach_removed"])
    ]
    return kept, len(rows) - len(kept)


def removals_of(rows: Iterable[Mapping[str, Any]]) -> tuple[str, ...]:
    """The removals a row derived from `rows` carries: every `reach_removed` entry of any
    of them, sorted. Each row holds the column, as `derivable` reads it."""
    return tuple(sorted({str(e) for r in rows for e in r["reach_removed"] or ()}))


def stale_entry(entries: Iterable[str], incarnations: Mapping[str, int]) -> str:
    """The first of a row's label or removal `entries` that names a namespace at another
    incarnation than `incarnations` holds for it (one erased since, or one `incarnations`
    does not name), '' for none. No reader holds such an entry, so its row is read by no
    one (`label_scope.lapsed`). A person entry names no namespace."""
    for entry in entries:
        if is_person_entry(entry):
            continue
        namespace, incarnation, _ = label_scope.removal_parts(entry)
        if incarnations.get(namespace) != incarnation:
            return entry
    return ""


def remap_entries(entries: Iterable[str], holders: Mapping[str, str]) -> tuple[str, ...]:
    """Label or removal entries moved to another deployment's names: an entry whose holder
    (`<ns>#<incarnation>`, with or without its `:<rule>`) is a key of `holders` names the
    holder it maps to there, with its rule kept; any other entry, a person entry included,
    is kept as it is. Sorted, each once."""
    out: set[str] = set()
    for entry in entries:
        if is_person_entry(entry):
            out.add(entry)
            continue
        namespace, incarnation, rule = label_scope.removal_parts(entry)
        moved = holders.get(f"{namespace}#{incarnation}")
        out.add(f"{moved}:{rule}" if moved and rule else moved or entry)
    return tuple(sorted(out))


# The kinds of row a declassification rewrites, one per labelled table it holds a writer
# for: a memory row, a working-memory block and a document.
ItemKind = Literal["memory", "working_memory", "document"]
# The longest title a declassification's or a labelled list's answer carries.
TITLE_MAX: Final = 200  # not a setting: the answer's bound, which the statements cut titles to


def declassified(entries: Sequence[str], removed: Sequence[str], drop: Collection[str]) -> RowLabel:
    """A row's label with the namespaces of `drop` (`<namespace>#<incarnation>` entries)
    taken out: each label entry `drop` holds, and each removal whose holder
    (`<namespace>#<incarnation>` of `<namespace>#<incarnation>:<rule>`) it holds. A person
    entry is never dropped, and an entry of another incarnation stays."""
    kept = {e for e in entries if is_person_entry(e) or e not in drop}
    left = {r for r in removed if r.rpartition(":")[0] not in drop}
    return tuple(sorted(kept)), tuple(sorted(left))
