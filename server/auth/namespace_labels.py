"""Every read of a namespace's label state: its label settings and its incarnation
(docs/architecture/labels.md).

One value per org holds every `loom.namespace_label_settings` row, kept as the grant cache
keeps an org's groups (`grant_cache.org_value` under the kind `labels`): until a change in
the org moves the watermark of that kind, or `grant_cache_ttl_seconds` passes. Settings
change rarely, and a namespace with no row answers the defaults. The gate reads only that
value. An erasure adds a `loom.namespace_incarnations` row for good, so those rows grow with
every namespace name an org ever erased: `facts` reads the incarnations of the names it is
asked, by key. A read that fails, or an org holding more settings rows than one read takes,
raises `LabelStateUnavailable`: a request is refused, never served as if no namespace had a
setting.

A namespace whose settings carry a default label is served only to a request that reads
every namespace the label names: the gate answers it to any other as a name that does not
exist (`filter_reach`), on every request form, and org-wide scopes leave it out
(`hidden_names`). A caller who reads them all while its audience does not is refused as
withheld for the label (`LabelWithheld`). Nothing is forked or moved out of such a
namespace into another one (`refuse_labelled_source`); a copy computes its own label from
its source. With auth off every caller reads every namespace. Only a build that applies
the label writes one (`label_scope.LABEL_READER_MIGRATION`).

The read condition of a labelled table comes from `request_scope`, the loader boot installs
behind `label_scope.scope` (`install`): per request and per set of targets, the removal
entries whose rule lapsed and which the caller does not hold, from one cached read per org of
`loom.label_removals`, and the label sets of each target's shadow every entry of which the
request's reach holds now (`shadow_sets`). A label set that carries items is readable only
once its whole item set loads (`item_sets`) and every item's current list admits the request
(`items_admitted`). A read of the removals that fails, or an org that holds more than
`label_removals_max` entries, hides every row that carries a removal; a failed read is tried
again a watermark poll interval later, not on every request. A read of the label sets that
fails serves no shadow row, and an item set or a check that fails serves no row whose label
carries items. Whether an entry's rule still holds is
decided from the org's grants to everyone and to the public, its collection tree, its
org-readable code and the label state (`primitives`), each read as its own cache keeps it,
so a revoke, a move or a setting change hides the rows in place within a grant poll.

A change that would lapse removals is previewed before it is made (`lapse_preview`,
`newly_lapsing`): the entries whose rule holds now and would not after it, with their
estimated rows, per target the caller reads; the hash its confirm checks covers those
entries, with the ones a count cleared, which still lapse (`lapse_entries`).

A labelled write waits for every live build to serve a labelled row only through the label
predicate (`label_writes_ready`), and a write whose label drops a namespace for every reader
of its target waits for every build to apply removals (`removals_ready`). The write-labels
capability waits for every live build to store labelled writes (`capability`).
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, replace
from itertools import batched
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple

from server.auth import fail_closed, reach
from server.auth.directory import code_entries_once
from server.core import ch, ch_params, grant_cache, label_scope, naming, pg, request_work, set_ids
from server.core.background import gather_or_cancel
from server.core.error_summary import error_summary
from server.core.errors import BackendUnavailableError, ValidationError
from server.core.label_scope import (
    AdmitContext,
    GrantChange,
    ItemRef,
    LabelScope,
    LapseReason,
    Primitives,
    Removal,
    SummaryEntry,
    TargetGrants,
    Withheld,
)
from server.core.listed_names import quoted_scope
from server.core.logging_config import log_value
from server.core.per_item_scope import Rows
from server.core.principals import EVERYONE, PUBLIC
from server.core.ttl_cache import TtlCache
from server.observability import metrics
from server.settings import settings

if TYPE_CHECKING:
    from server.auth.jwt import AuthInfo, AuthorizationClaims
    from server.operations.base import Role

log = logging.getLogger(__name__)

# The grant cache watermark kind a change of label state moves.
KIND: Final = "labels"
# The grant cache watermark kind a new removal entry moves.
REMOVALS: Final = "label_removals"
# The grant cache watermark kind a new label set moves.
SETS: Final = "label_sets"
# The settings rows one org's read takes; an org holding more fails closed.
# not a setting: a bound on the value each process keeps per org, not a policy
ROWS_MAX: Final = 10_000
# The names an org-level check passes: the org's own rows and every namespace.
_ORG_LEVEL: Final = frozenset({"-", "*"})


@dataclass(frozen=True, slots=True)
class NamespaceLabelFacts:
    """One namespace's label state: its incarnation (0 for a namespace never erased) and
    its label settings. `default_label` names the namespaces every row of it is labelled
    with; `working_for` the bots a working namespace works for; `declassify_role` who may
    declassify ('admin', or 'group:<id>' on a collection)."""

    incarnation: int = 0
    default_label: tuple[str, ...] = ()
    working_for: tuple[str, ...] = ()
    declassify_role: str = "admin"
    label_person_writes: bool = False
    declassify_review: bool = False


# The settings `put_settings` writes: every field but the incarnation.
SETTINGS_FIELDS: Final = tuple(
    f.name for f in fields(NamespaceLabelFacts) if f.name != "incarnation"
)
_DEFAULT: Final = NamespaceLabelFacts()


class LabelStateUnavailable(BackendUnavailableError):
    """503: the org's namespace label state could not be read, or holds more settings rows
    than one read takes; nothing was decided. Resend after `retry_after_s`."""

    def __init__(self, message: str = "") -> None:
        super().__init__(
            message or "The namespace label state could not be read; nothing was changed.",
            retry_after_s=5,
            reason="label_state_unavailable",
        )


class LabelWithheld(reach.AudienceWithheld):
    """The caller reads every namespace of a namespace's default label and the request's
    audience does not read one: refused as an audience cut, the namespace counted as
    withheld for its label (`labelled_namespace`)."""

    reason = "labelled_namespace"


@dataclass(frozen=True, slots=True)
class _OrgState:
    # Each namespace's stored settings, at incarnation 0.
    settings: Mapping[str, NamespaceLabelFacts]
    labelled: frozenset[str]  # the namespaces whose settings carry a default label
    # What the lapse rule reads of them (`label_scope.Primitives`): the default labels and
    # the working namespaces.
    default_labels: Mapping[str, tuple[str, ...]] = MappingProxyType({})
    working: frozenset[str] = frozenset()


async def facts(org: str, names: Iterable[str]) -> Mapping[str, NamespaceLabelFacts]:
    """Each of `names` answered: its stored settings and incarnation, or the defaults for a
    namespace with no row. Raises `LabelStateUnavailable` when the org's state cannot be
    read."""
    asked = list(dict.fromkeys(names))
    # `gather_or_cancel` takes awaitables of one type: the results are typed apart instead,
    # here and in this module's other gathers of mixed reads.
    reads: tuple[Coroutine[Any, Any, Any], ...] = (_state(org), _incarnations(org, asked))
    state: _OrgState
    incarnations: dict[str, int]
    state, incarnations = await gather_or_cancel(*reads)
    out: dict[str, NamespaceLabelFacts] = {}
    for name in asked:
        stored = state.settings.get(name, _DEFAULT)
        incarnation = incarnations.get(name, 0)
        out[name] = replace(stored, incarnation=incarnation) if incarnation else stored
    return out


async def settings_of(org: str, names: Iterable[str]) -> dict[str, NamespaceLabelFacts]:
    """Each of `names`' stored settings, the defaults for a namespace with no row, from the
    org's cached settings: no incarnation is read. Raises `LabelStateUnavailable` when
    unread."""
    settings = (await _state(org)).settings
    return {name: settings.get(name, _DEFAULT) for name in dict.fromkeys(names)}


async def working_for_bot(org: str, bot: str) -> list[str]:
    """The namespaces whose stored settings carry a default label and name `bot` in
    `working_for`, sorted, from the org's cached settings. Raises `LabelStateUnavailable`
    when unread."""
    state = await _state(org)
    return sorted(name for name in state.labelled if bot in state.settings[name].working_for)


async def hidden_names(
    auth: AuthorizationClaims | None, org: str, among: Iterable[str] | None = None
) -> list[str]:
    """The org's namespaces with a default label that `auth`'s request does not hold,
    sorted: the gate reads each as missing to it (`filter_reach`), one whose label it could
    not verify too. With `among`, only those of it are judged. Empty with auth off. Raises
    `LabelStateUnavailable` when unread."""
    holdings = await _holdings(auth, org, among)
    return [name for name, holding in holdings.items() if holding != "yes"]


# Which checks a True verdict of `admits` keeps for the call's stored answer.
LabelKeep = Literal["labels", "namespace", "labels_or_namespace"]


async def admits(
    auth: AuthorizationClaims | None, org: str, namespace: str, *, keep: LabelKeep
) -> bool | None:
    """Whether the label step admits `namespace` to `auth`'s request, judged as
    `hidden_names` judges each name: True for a namespace with no default label and with
    auth off, None where the caller's reach of a namespace the label names could not be
    verified and none is refused for sure, else False. A True verdict for the request's
    principal on a namespace with a default label keeps checks at viewer
    (`authz.note_admitted`), so the stored answer of a call it let through is served to a
    repeat of its key only while those checks admit the caller
    (`gates.idempotency_check`). With `keep="labels"` they are on each namespace the label
    names; a check there also takes that namespace's own default label, which this step
    leaves out. With `keep="namespace"` it is the one check on `namespace` itself, for a
    caller whose check there takes this label step again; with
    `keep="labels_or_namespace"`, that one where the label names a namespace with a
    default label of its own, else those of `keep="labels"`. Raises
    `LabelStateUnavailable` when unread."""
    from server.auth import authz
    from server.auth.jwt import AuthInfo
    from server.operations.base import Role

    if auth is None:
        return True
    state = await _state(org)
    labels = state.settings.get(namespace, _DEFAULT).default_label
    if not labels:
        return True
    holding = await _judged(auth, org, namespace, labels)
    if holding == "yes" and isinstance(auth, AuthInfo):
        own = keep == "namespace" or (
            keep == "labels_or_namespace" and not state.labelled.isdisjoint(labels)
        )
        for kept in (namespace,) if own else labels:
            authz.note_admitted(auth, org, kept, Role.VIEWER)
    return None if holding == "unverified" else holding == "yes"


async def _holdings(
    auth: AuthorizationClaims | None, org: str, among: Iterable[str] | None
) -> dict[str, Holding]:
    """Each namespace of the org with a default label (of `among` when given), in name
    order, with whether `auth`'s request holds it (`_judged`). Empty with auth off."""
    if auth is None:
        return {}
    state = await _state(org)
    labelled = state.labelled if among is None else state.labelled.intersection(among)
    return {
        name: await _judged(auth, org, name, state.settings[name].default_label)
        for name in sorted(labelled)
    }


async def _judged(
    auth: AuthorizationClaims, org: str, namespace: str, labels: Iterable[str]
) -> Holding:
    """Whether `auth`'s request holds `labels`, the default label of `namespace`; where the
    gate would refuse `namespace` at the label step alone, as `LabelWithheld`, it is noted
    as withheld for the label, as the gate notes it."""
    holding = await _holding(auth, org, labels)
    if holding == "audience" and await _passes_before_labels(auth, org, namespace):
        reach.note_withheld(namespace, LabelWithheld.reason)
    return holding


async def _passes_before_labels(auth: AuthorizationClaims, org: str, namespace: str) -> bool:
    """Whether the gate's steps before the label step admit `namespace`: its caller reads
    it by its own check and the request's audience reads it too."""
    from server.auth import authz

    return bool(await _caller_reads(auth, org, namespace)) and not (
        await authz.audience_withholds(org, namespace)
    )


async def holds(auth: AuthorizationClaims, org: str, labels: Iterable[str]) -> bool:
    """Whether the request holds every namespace of `labels` as the gate judges it
    (`filter_reach`): its caller reads each and its audience does too."""
    return await _holding(auth, org, labels) == "yes"


# Whether a request holds a namespace a default label names:
# - `yes`: its caller reads it and the request's audience does too;
# - `audience`: its caller reads it and the request's audience does not;
# - `no`: its caller does not read it;
# - `unverified`: its caller's reach of it could not be verified.
Holding = Literal["yes", "audience", "no", "unverified"]
# The holdings that refuse, in the order one decides a label's: a namespace refused for
# sure, then one unverified, then an audience cut.
_REFUSALS: Final[tuple[Holding, ...]] = ("no", "unverified", "audience")


class _Read(NamedTuple):
    """A shared check's answer (None: unverified), and whether a read it needed failed."""

    reads: bool | None
    unreadable: bool


# The current request's caller's own check of each (org, namespace) a default label names,
# in flight or done (`_caller_reads`), kept with the principal it was read for: binding a
# principal binds a new, empty one (`context.set_current_auth`), which every task the
# request spawns shares, and a principal bound another way starts its own. The audience is
# asked at each check, since the gate binds it after a first check may run.
reads_memo: ContextVar[
    tuple[AuthorizationClaims, dict[tuple[str, str], asyncio.Future[_Read]]] | None
] = ContextVar("loom_label_reads", default=None)


async def default_label(org: str, namespace: str) -> frozenset[str]:
    """The namespaces `namespace`'s default label names, from the org's cached settings
    alone: no incarnation is read. Raises `LabelStateUnavailable` when unread."""
    return frozenset((await _state(org)).settings.get(namespace, _DEFAULT).default_label)


async def labelled_names(org: str) -> frozenset[str]:
    """The org's namespaces whose settings carry a default label, from the org's cached
    settings alone: no incarnation is read. Raises `LabelStateUnavailable` when unread."""
    return (await _state(org)).labelled


async def label_person_writes(org: str, namespace: str) -> bool:
    """Whether `namespace`'s settings label people's writes from their runs, from the org's
    cached settings alone: no incarnation is read. Raises `LabelStateUnavailable` when
    unread."""
    return (await _state(org)).settings.get(namespace, _DEFAULT).label_person_writes


async def configured_names(org: str) -> list[str]:
    """The org's namespaces whose stored settings differ from the defaults, sorted. Raises
    `LabelStateUnavailable` when unread."""
    return sorted(name for name, f in (await _state(org)).settings.items() if f != _DEFAULT)


async def filter_reach(
    auth: AuthorizationClaims | None, org: str | None, namespace: str | None, required_role: Role
) -> None:
    """The label step of the gate (the last of `authz._check_authorized_claims`): admit a
    namespace whose settings carry a default label only when the request holds every
    namespace the label names. One its caller does not read refuses it in the words of a
    namespace that does not exist; one its caller reads and its audience does not refuses
    it as `LabelWithheld`, noted as withheld. Every role's check takes it, since a write
    shows peers. Auth off admits every namespace. One cached value per org, and one check
    of each label namespace per request. An org-level check (`-`, `*`) names no namespace
    that holds a setting, so it reads nothing."""
    if auth is None or not org or not namespace or namespace in _ORG_LEVEL:
        return
    labels = (await _state(org)).settings.get(namespace, _DEFAULT).default_label
    if not labels:
        return
    holding = await _holding(auth, org, labels)
    if holding == "yes":
        return
    from server.auth import authz  # authz calls this function

    words = authz._missing_words(auth, required_role, org, namespace)
    if holding != "audience":
        raise PermissionError(words)
    reach.note_withheld(namespace, LabelWithheld.reason)
    raise LabelWithheld(words)


async def _holding(auth: AuthorizationClaims, org: str, labels: Iterable[str]) -> Holding:
    """`no` when the caller does not read one of `labels`, else `unverified` when its reach
    of one could not be verified, which marks the request's answer unverified, else
    `audience` when the request's audience does not read one, else `yes`. A name refused
    for sure is refused whatever else could not be verified."""
    verdicts = {await _held(auth, org, k) for k in labels}
    for holding in _REFUSALS:
        if holding in verdicts:
            return holding
    return "yes"


async def _held(auth: AuthorizationClaims, org: str, namespace: str) -> Holding:
    """Whether the request holds `namespace`: its caller's own check at viewer, kept for
    the rest of the request when `auth` is its principal, then the audience bound now.
    The namespace's own default label is never applied."""
    from server.auth import authz
    from server.auth.fail_closed import note_answered_unverified

    reads = await _caller_reads(auth, org, namespace)
    if reads is None:
        # A namespace hidden because its grant could not be read is the server's answer.
        note_answered_unverified()
        return "unverified"
    if not reads:
        return "no"
    return "audience" if await authz.audience_withholds(org, namespace) else "yes"


async def _caller_reads(auth: AuthorizationClaims, org: str, namespace: str) -> bool | None:
    """Whether the caller reads `namespace` by its own check (None: unverified), which
    takes no label step (`authz.claims_reach`): a label namespace's own default label is
    not applied, so a cycle refuses no one. The request's principal checks each namespace
    once: checks that overlap await the one in flight, and each notes a read it needed
    that failed, as its own check would. An unverified answer is not kept: it is asked
    again, so each check it refuses is marked."""
    from server.auth import authz
    from server.auth.context import current_auth

    if auth is not current_auth():
        return await authz.claims_reach(auth, org, namespace)
    kept = reads_memo.get()
    if kept is None or kept[0] is not auth:
        kept = (auth, {})
        reads_memo.set(kept)
    memo, key = kept[1], (org, namespace)
    if (read := memo.get(key)) is None:
        read = memo[key] = asyncio.ensure_future(_shared_read(auth, org, namespace))
        read.add_done_callback(lambda done: _keep_verified(memo, key, done))
    # Shielded: a sibling check may still await the read when this one is cancelled.
    shared = await asyncio.shield(read)
    if shared.unreadable:
        fail_closed.note_unreadable()
    return shared.reads


async def _shared_read(auth: AuthorizationClaims, org: str, namespace: str) -> _Read:
    """`authz.claims_reach` in a task of its own, whose copy of the context starts with no
    failed read noted, so it reports only its own."""
    from server.auth import authz

    fail_closed.reset()
    return _Read(await authz.claims_reach(auth, org, namespace), fail_closed.unreadable())


def _keep_verified(
    memo: dict[tuple[str, str], asyncio.Future[_Read]],
    key: tuple[str, str],
    done: asyncio.Future[_Read],
) -> None:
    """Forget a read that raised or answered unverified, so the next check asks again. Its
    failure is retrieved here, so the loop never logs it unretrieved."""
    if done.cancelled() or done.exception() is not None or done.result().reads is None:
        memo.pop(key, None)


async def refuse_labelled_source(
    org: str, source: str, destination: str, *, destination_org: str | None = None
) -> None:
    """Refuse a fork or a move of rows out of `source` into another namespace (of
    `destination_org`, `org` when None) while its settings carry a default label: 422
    `source_labelled`. Every reader of `destination` is served what lands there, and the
    rows carry no entry for `source` or its label, so they would reach readers who do not
    hold it. One that stays in `source` stays behind its label. With auth off every caller
    reads every namespace, so nothing is refused and no label state is read. Raises
    `LabelStateUnavailable` (503) when that state is unread."""
    stays = (destination_org or org, destination) == (org, source)
    if stays or not settings.auth_actually_required():
        return
    if await default_label(org, source):
        raise ValidationError(
            f"{quoted_scope(org, source)} has a default label, which a fork or a moved "
            "document does not carry: nothing is forked or moved out of it",
            reason="source_labelled",
        )


async def label_writes_ready() -> bool:
    """Whether this build may store a labelled write: every live build serves a labelled
    row only through the label predicate, since each runs the label-write migration
    (`label_scope.LABEL_MIGRATION`). The build before this one runs it too, and stores
    such a write unlabelled in its target while it serves."""
    from server.core import instances

    return await instances.fleet_at_cached(label_scope.LABEL_MIGRATION)


async def removals_ready() -> bool:
    """Whether every live build applies a row's removals: each runs the migration that adds
    the label columns (`label_scope.LABEL_READER_MIGRATION`)."""
    from server.core import instances

    return await instances.fleet_at_cached(label_scope.LABEL_READER_MIGRATION)


async def capability() -> Literal["pending", "enforced"]:
    """Whether this deployment labels a write from what its caller read: `enforced` once
    every live build labels each write that computes a label, the working-memory writes
    included, since each runs `label_scope.LABELLED_BLOCKS_MIGRATION`, and `pending` before.
    A build before `label_scope.WRITE_LABELS_MIGRATION` stores every such write unlabelled,
    and one before the working-memory gate a working-memory write, though this one stores
    them labelled while it serves. A build at that gate that computes no label for a bulk
    write's entries answers `enforced` too, and stores them unlabelled."""
    from server.core import instances

    ready = await instances.fleet_at_cached(label_scope.LABELLED_BLOCKS_MIGRATION)
    return "enforced" if ready else "pending"


async def bump_incarnation(org: str, namespace: str | Sequence[str], incarnation: int) -> None:
    """Record `incarnation` as each namespace's, as an erasure of it does: a label entry
    written under an earlier one is held by no reader. The incarnation is the row's
    version, so a rerun writes the same row and a replay of an older erasure never takes a
    newer one back. No cache holds it: `facts` reads it by key."""
    names = [namespace] if isinstance(namespace, str) else list(namespace)
    if not names:
        return
    rows = [
        {"org": org, "namespace": n, "incarnation": incarnation, "version": incarnation}
        for n in names
    ]
    # A quorum insert, as a removal's: a quorum the replicas cannot form is retried with the
    # active ones, and concurrent erasures never refuse each other's.
    with ch.quorum_writes():
        await ch.get_client().insert("loom.namespace_incarnations", rows)


def with_settings(stored: NamespaceLabelFacts, **changes: Any) -> NamespaceLabelFacts:
    """`stored` with `changes` over it, each as stored (a list de-duplicated and sorted).
    Raises `ValueError` for a field `NamespaceLabelFacts` does not hold, and for the
    incarnation, which only an erasure writes."""
    unknown = sorted(set(changes) - set(SETTINGS_FIELDS))
    if unknown:
        raise ValueError(f"not a label setting: {', '.join(unknown)}")
    return replace(stored, **_coerced(changes))


async def put_settings(
    org: str, namespace: str, new: NamespaceLabelFacts, *, set_by: str = ""
) -> None:
    """Write `new` as the namespace's label settings, one full row (its incarnation is an
    erasure's, never written here), then move the org's watermark."""
    row = {
        "org": org,
        "namespace": namespace,
        "default_label": list(new.default_label),
        "working_for": list(new.working_for),
        "declassify_role": new.declassify_role,
        "label_person_writes": int(new.label_person_writes),
        "declassify_review": int(new.declassify_review),
        "set_by": set_by,
        "version": time.time_ns(),
    }
    with ch.quorum_writes():
        await ch.get_client().insert("loom.namespace_label_settings", [row])
    await grant_cache.changed(org, kind=KIND)


async def stored_settings(org: str, namespace: str) -> NamespaceLabelFacts:
    """The namespace's label settings as stored now, read past this process's copy with
    sequential consistency (`grant_cache.stored_reads`, whose enclosing block's read it
    shares): what a change of them compares with. Raises `LabelStateUnavailable` when
    unread."""
    with grant_cache.stored_reads():
        return (await _state(org)).settings.get(namespace, _DEFAULT)


# A lapsed removal entry by (target, entry): its removal and why it lapsed.
Lapsed = dict[tuple[str, str], tuple[Removal, LapseReason]]


async def lapsed_of(org: str, removals: Iterable[Removal]) -> Lapsed:
    """The entries of `removals` not cleared that no longer hold (`label_scope.lapsed`),
    each under its own target's facts, with its removal and why it lapsed
    (`label_scope.lapse_reason`): one entry can lapse in one target, where a default label
    was narrowed, and hold in another. Raises `LabelStateUnavailable` when the label state
    cannot be read."""
    by_target: dict[str, list[Removal]] = {}
    for r in removals:
        if not r.cleared:
            by_target.setdefault(r.target, []).append(r)
    if not by_target:
        return {}
    names = {*by_target, *(r.namespace for rs in by_target.values() for r in rs)}
    p = await primitives(org, names)
    out: Lapsed = {}
    for target, rs in by_target.items():
        facts = label_scope.grant_facts(target, {r.namespace for r in rs}, p)
        gone = label_scope.lapsed(rs, facts)
        for r in rs:
            if r.entry in gone:
                out[(target, r.entry)] = (r, label_scope.lapse_reason(r, facts, p))
    return out


async def _whole_summary(org: str) -> tuple[Removal, ...]:
    """The org's removal summary as this process holds it (`_summary`), cleared entries
    included. Raises `LabelStateUnavailable` when it cannot be read or is past
    `label_removals_max`."""
    removals = await _summary(org)
    if removals is None:
        raise LabelStateUnavailable()
    return removals


async def lapsed_targets(org: str) -> frozenset[str]:
    """The targets whose removal summary, as this process holds it, holds an entry that
    no longer holds (`lapsed_of`). Raises `LabelStateUnavailable` when the summary is not
    held (its read failed, or the org has more entries than `label_removals_max`) or the
    label state cannot be read."""
    return frozenset(t for t, _ in await lapsed_of(org, await _whole_summary(org)))


async def lapses(org: str, target: str) -> dict[str, tuple[Removal, LapseReason]]:
    """The removal entries of `target` that no longer hold, by entry, each with its removal
    and why it lapsed (`lapsed_of`), from the summary this process holds. Raises
    `LabelStateUnavailable` when the summary is not held (its read failed, or the org has
    more entries than `label_removals_max`) or the label state cannot be read."""
    held = [r for r in await _whole_summary(org) if r.target == target]
    return {entry: lapse for (_, entry), lapse in (await lapsed_of(org, held)).items()}


def _coerced(changes: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, value in changes.items():
        if name in ("default_label", "working_for"):
            out[name] = tuple(sorted({str(v) for v in value or ()}))
        elif name in ("label_person_writes", "declassify_review"):
            out[name] = bool(value)
        else:
            out[name] = str(value)
    return out


async def _state(org: str) -> _OrgState:
    state: _OrgState = await grant_cache.org_value(KIND, org, _load)
    return state


_SETTINGS_SQL: Final = """
SELECT namespace, default_label, working_for, declassify_role, label_person_writes,
       declassify_review
FROM loom.namespace_label_settings FINAL
WHERE org = {org:String}
ORDER BY namespace
LIMIT {lim:UInt64}
"""
_INCARNATIONS_SQL: Final = """
SELECT namespace, incarnation
FROM loom.namespace_incarnations FINAL
WHERE org = {org:String} AND namespace IN {names:Array(String)}
LIMIT {lim:UInt64}
"""


async def _load(org: str) -> _OrgState:
    """The org's label settings as stored now: one more row than `ROWS_MAX` is read, so an
    org holding exactly that many is served."""
    rows = await _read(_SETTINGS_SQL, {"org": org, "lim": ROWS_MAX + 1})
    if len(rows) > ROWS_MAX:
        log.info(
            "label state: org %s holds more than %d namespace_label_settings rows; refused",
            log_value(org),
            ROWS_MAX,
        )
        raise LabelStateUnavailable()
    return _state_of(rows)


async def _incarnations(org: str, names: Sequence[str]) -> dict[str, int]:
    """The stored incarnation of each of `names` that an erasure gave one."""
    if not names:
        return {}
    rows = await _read(_INCARNATIONS_SQL, {"org": org, "names": names, "lim": len(names)})
    return {str(r["namespace"]): int(r.get("incarnation") or 0) for r in rows}


async def _read(sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    """A read that decides access: every write acknowledged before it is seen, the query
    condition cache is off, and any failure refuses the request."""
    try:
        with ch.sequential_reads(), ch.decision_reads():
            return await ch.get_client().query_all(sql, params)
    except Exception as e:  # any failed read refuses the request (503), never serves it
        raise LabelStateUnavailable() from e


def _state_of(settings_rows: Sequence[Mapping[str, Any]]) -> _OrgState:
    out: dict[str, NamespaceLabelFacts] = {}
    for r in settings_rows:
        out[str(r["namespace"])] = NamespaceLabelFacts(
            default_label=tuple(str(n) for n in r.get("default_label") or ()),
            working_for=tuple(str(n) for n in r.get("working_for") or ()),
            declassify_role=str(r.get("declassify_role") or "admin"),
            label_person_writes=bool(r.get("label_person_writes")),
            declassify_review=bool(r.get("declassify_review")),
        )
    return _OrgState(
        settings=MappingProxyType(out),
        labelled=frozenset(name for name, f in out.items() if f.default_label),
        default_labels=MappingProxyType(
            {n: f.default_label for n, f in out.items() if f.default_label}
        ),
        working=frozenset(name for name, f in out.items() if f.working_for),
    )


# --- The read condition of a labelled table ---------------------------------------------

# The scopes the current request built, by (org, targets, whether its reads may let in a
# row whose label carries items), beside the principal they were built for: its reads of
# one set of targets share one. Binding a principal binds a new, empty one
# (`context.set_current_auth`), which every task the request spawns shares; a principal
# bound another way starts its own on first use.
scope_memo: ContextVar[
    tuple[object, dict[tuple[str, tuple[str, ...] | None, bool], LabelScope]] | None
] = ContextVar("loom_label_scopes", default=None)
# The gate's answer for each label namespace the current request's scopes asked about, by
# (org, namespace, the request's reach): its scopes over other targets ask it no second
# time (`_admission`). Bound and started again with `scope_memo`.
reach_memo: ContextVar[dict[tuple[str, str, Any], bool | None] | None] = ContextVar(
    "loom_label_reach", default=None
)


# The login handle each address a request reads as stands for, by (org, address): the
# directory is read once per request (`_reader_handle`). Binding a principal gives the
# request a fresh one, which the tasks it starts share (`context.set_current_auth`).
reader_memo: ContextVar[dict[tuple[str, str], str] | None] = ContextVar(
    "loom_label_readers", default=None
)


def _no_bot(auth: AuthInfo) -> str:
    return ""


# The run family of a request that follows the bot rules, '' for a person's: the bot a
# person entry's bot form admits (`label_scope.entry_admitted`). The memory plane's writer
# rule, installed at boot; until then no request reads as a bot.
_bot_of: Callable[[AuthInfo], str] = _no_bot


def install(bot_of: Callable[[AuthInfo], str]) -> None:
    """Make `request_scope` the loader of `label_scope.scope` in this process, reading a
    request's bot family with `bot_of`."""
    global _bot_of
    _bot_of = bot_of
    label_scope.install(request_scope)


async def request_scope(org: str, targets: tuple[str, ...] | None) -> LabelScope:
    """The current request's scope over `targets` (sorted; None for every namespace of
    `org`): the entries of each target whose removal lapsed and which the caller does not
    hold, and the label sets of each target's shadow the request may read
    (`_with_shadows`). A request with no caller (a worker, auth off) has no reader to hide
    a row from and reads the plain filter. A read of the removals that fails hides every
    row that carries one (`_removals`); a grant that cannot be read raises, and the request
    fails. Each read that takes the scope notes the shadows it lets in on the running read
    (`request_work.note_admitted`), whose reply names their targets, and marks the open
    count partial when the audience cut labelled rows of it (`_note_taken`)."""
    from server.auth import context

    auth = context.current_auth()
    if auth is None:
        return LabelScope(targets=targets)
    bound = scope_memo.get()
    if bound is None or bound[0] is not auth:
        bound = (auth, {})
        scope_memo.set(bound)
        reach_memo.set({})
    memo = bound[1]
    key = (org, targets, label_scope.lets_in_per_item())
    found = memo.get(key)
    if found is not None:
        _note_taken(found)
        return found
    # Each gate check below reads the configured code entries: derive them once per scope.
    with code_entries_once():
        found = await _scope(auth, org, targets, await _removals(org))
        if targets is not None:
            found = await _with_shadows(org, found)
    memo[key] = found
    _note_taken(found)
    log.debug(
        "label scope: org %s, %s targets, %d with unheld entries, %d readable shadows, "
        "summary unread %s",
        log_value(org),
        "all" if targets is None else len(targets),
        len(found.unheld),
        len(found.shadows),
        found.summary_unread,
    )
    return found


def _note_taken(scope: LabelScope) -> None:
    """Note what `scope` lets in on the running read (`request_work.note_admitted`) and,
    when the request's audience cut labelled rows of it, on the count open around the read
    (`reach.note_uncounted`): each read that takes the scope, a repeat that the request's
    memo answers too."""
    request_work.note_admitted(scope.shadows, label_scope.sql_admitted(scope))
    if scope.uncounted:
        reach.note_uncounted()


# The orgs whose removals this process last failed to read, each with when (monotonic).
_unread_at: dict[str, float] = {}


def removals_unread(org: str) -> bool:
    """Whether this process's last read of the org's removals failed, so a scope reads
    them as unread (`summary_unread`) for that and not because the org holds more than
    `label_removals_max`."""
    return org in _unread_at


async def _removals(org: str) -> tuple[Removal, ...] | None:
    """The org's removal entries, kept as `grant_cache.org_value` keeps a value; None,
    which hides every row that carries one, past `label_removals_max` or when the read
    fails. A failed read is warned of once until a read succeeds, and is tried again once
    a watermark poll interval has passed, not on every request: each request until then
    hides every row that carries an entry, with no read."""
    failed = _unread_at.get(org)
    if failed is not None and time.monotonic() - failed < settings.acl_watermark_poll_seconds:
        return None
    try:
        removals = await grant_cache.org_value(REMOVALS, org, _load_removals)
    except Exception as e:  # noqa: BLE001 — an unread summary hides every row that carries a removal
        if failed is None:
            log.warning(
                "label removals of org %s unread: every row carrying one is hidden; document"
                " search reads each graph under that condition and scans a namespace whose"
                " page it leaves short, and every clustered one: %s",
                log_value(org),
                error_summary(e),
            )
        _unread_at[org] = time.monotonic()
        return None
    if _unread_at.pop(org, None) is not None:
        log.info("label removals of org %s read again", log_value(org))
    return removals


async def _scope(
    auth: AuthInfo,
    org: str,
    targets: tuple[str, ...] | None,
    removals: tuple[Removal, ...] | None,
) -> LabelScope:
    """The scope over `targets` under the org's `removals` (None: they could not be read,
    or the org holds more than `label_removals_max`). An entry whose rule lapsed is held
    only by a caller the gate admits to its namespace now (`_gate_reads`), at the
    incarnation the entry names; an answer the gate could not verify holds nothing."""
    from server.auth.fail_closed import note_answered_unverified

    if removals is None:
        return LabelScope(targets=targets, summary_unread=True)
    wanted = None if targets is None else frozenset(targets)
    of_target: dict[str, list[Removal]] = {}
    for r in removals:
        if wanted is None or r.target in wanted:
            of_target.setdefault(r.target, []).append(r)
    if not of_target:
        return LabelScope(targets=targets)
    p = await primitives(org, {*of_target, *(r.namespace for e in of_target.values() for r in e)})
    readable: dict[str, bool] = {}
    unheld: dict[str, tuple[str, ...]] = {}
    for target, entries in of_target.items():
        facts = label_scope.grant_facts(target, {r.namespace for r in entries}, p)
        gone = label_scope.lapsed(entries, facts)
        left_out = set()
        for r in entries:
            if r.entry not in gone:
                continue
            if r.incarnation == facts.incarnations.get(r.namespace, 0):
                if r.namespace not in readable:
                    verdict = await _gate_reads(auth, org, r.namespace)
                    if verdict is None:
                        # A row hidden because the grant could not be read is the server's.
                        note_answered_unverified()
                    readable[r.namespace] = verdict is True
                if readable[r.namespace]:
                    continue
            left_out.add(r.entry)
        if left_out:
            unheld[target] = tuple(sorted(left_out))
    return LabelScope(targets=targets, unheld=unheld)


async def _gate_reads(auth: AuthInfo, org: str, namespace: str) -> bool | None:
    """Whether the gate admits `auth`, the request's principal, to `namespace` at viewer,
    as `authz.row_reach` admits without the working rule: its caller's own check, the
    request's audience, then the namespace's default label. None where the caller's own
    check refused unverified, or the caller's reach of a label namespace could not be
    verified and its own check refused none; False for any other refusal. Nothing is noted
    withheld: a namespace a read only holds an entry for is no namespace the read left
    out."""
    from server.auth import authz
    from server.operations.base import Role

    reads = await _caller_reads(auth, org, namespace)
    if not reads:
        return reads
    if await authz.audience_withholds(org, namespace):
        return False
    labels = (await _state(org)).settings.get(namespace, _DEFAULT).default_label
    holding = await _holding(auth, org, labels) if labels else "yes"
    if holding != "yes":
        return None if holding == "unverified" else False
    authz.note_admitted(auth, org, namespace, Role.VIEWER)
    return True


async def removal_holders(org: str, targets: Iterable[str]) -> set[tuple[str, int]]:
    """`(namespace, incarnation)` of every removal entry of `targets` in the org's summary,
    cleared ones included: what a row of them could carry. LabelStateUnavailable when the
    summary cannot be read or is past `label_removals_max`."""
    removals = await _summary(org)
    if removals is None:
        raise LabelStateUnavailable()
    wanted = set(targets)
    return {(r.namespace, r.incarnation) for r in removals if r.target in wanted}


async def live_removals(org: str, target: str) -> frozenset[tuple[str, int, str]] | None:
    """`(namespace, incarnation, rule)` of each removal entry of `target` the org's summary
    holds and no count cleared, as this process holds the summary; None past
    `label_removals_max`. LabelStateUnavailable when the summary cannot be read."""
    removals = await _summary(org)
    if removals is None:
        return None
    return frozenset(
        (r.namespace, r.incarnation, r.rule)
        for r in removals
        if r.target == target and not r.cleared
    )


async def _summary(org: str) -> tuple[Removal, ...] | None:
    """The org's removal entries as this process holds them (`_load_removals`)."""
    try:
        return await grant_cache.org_value(REMOVALS, org, _load_removals)
    except Exception as e:  # an unread summary is never taken as empty: each caller fails closed
        raise LabelStateUnavailable() from e


async def may_hold_labelled_rows(org: str) -> bool:
    """Whether a row of `org` may be one that not every reader of its namespace reads: the
    org holds a removal entry or a label set under a shadow, live or removed, or a set
    stored in it moved its watermark. Each is stored before the first row that carries it
    (`labels.record_write`, or in that row's own transaction under Postgres), and an org
    whose label settings were removed after labelled writes still holds their sets. An
    erasure of a namespace takes its label state with its rows; a user erasure takes the
    sets that hold the user's person entry in every shadow of the org and leaves the rows
    that carry them, so the org's watermark of label sets, which no erasure takes, still
    answers. The removals are the org's summary as reads keep it (`_removals`), and the
    sets are kept as `grant_cache.org_value` keeps a value, until a set stored in the org
    moves its watermark (`_any_set`). True when either cannot be read, or the summary
    holds more entries than it keeps."""
    removals = await _removals(org)
    return removals is None or bool(removals) or await _any_set(org)


# The orgs whose label sets this process last failed to read, each with when (monotonic).
_sets_unread_at: dict[str, float] = {}


async def _any_set(org: str) -> bool:
    """Whether `org` holds a label set (`_load_any_set`), kept per org; True when it cannot
    be read. A failed read is warned of once until a read succeeds, and is tried again
    once a watermark poll interval has passed, as `_removals` tries its own."""
    failed = _sets_unread_at.get(org)
    if failed is not None and time.monotonic() - failed < settings.acl_watermark_poll_seconds:
        return True
    try:
        held = await grant_cache.org_value(SETS, org, _load_any_set)
    except Exception as e:  # noqa: BLE001 — label sets that cannot be read count as held
        if failed is None:
            log.warning(
                "label sets of org %s unread: a keyed call's refusal row keeps no argument"
                " until they are read: %s",
                log_value(org),
                error_summary(e),
            )
        _sets_unread_at[org] = time.monotonic()
        return True
    if _sets_unread_at.pop(org, None) is not None:
        log.info("label sets of org %s read again", log_value(org))
    return bool(held)


_ANY_SET_SQL: Final = """
(SELECT 1 AS held FROM loom.label_sets WHERE org = {org:String} LIMIT 1)
UNION ALL
(SELECT 1 AS held FROM loom.acl_versions
 WHERE org = {org:String} AND kind = {kind:String} LIMIT 1)
"""
_ANY_SET_PG: Final = (
    "SELECT EXISTS (SELECT 1 FROM loom.label_sets WHERE org = $1)"
    " OR EXISTS (SELECT 1 FROM loom.cache_generations WHERE org = $1 AND kind = $2)"
)


async def _load_any_set(org: str) -> bool:
    """Whether `org` holds a label set under any shadow, removed ones included, as stored
    now, or a set stored in it moved the org's watermark of `SETS` (`grant_cache.changed`),
    which outlives a user erasure that takes the org's last sets (from Postgres under its
    authority)."""
    if pg.enabled():
        return bool(await pg.fetchval(_ANY_SET_PG, org, SETS))
    with ch.query_tag("labels.any_set"), ch.sequential_reads(), ch.decision_reads():
        rows = await ch.get_client().query_all(_ANY_SET_SQL, {"org": org, "kind": SETS})
    return bool(rows)


# --- The label sets a shadow holds ------------------------------------------------------


class ShadowSet(NamedTuple):
    """One label set of a shadow: its id, its entries, and the item set it carries (0 for
    none) and how many items that set holds."""

    label_set_id: int
    entries: tuple[str, ...]
    item_set_id: int = 0
    item_count: int = 0


@dataclass(frozen=True, slots=True)
class ShadowSets:
    """One shadow's live label sets in id order, as a read loaded them; `capped` when the
    read stopped at `SETS_READ_MAX` before it had them all, so a statement reads the rest in
    SQL (`label_scope.LabelScope.capped`)."""

    sets: tuple[ShadowSet, ...] = ()
    capped: bool = False


# Each shadow's label sets as `shadow_sets` read them, keyed by the org's mark of `SETS`:
# kept as grants are, until the write that adds a set moves that watermark (and drops this
# process's copy at once, `drop_shadow_sets`) or the TTL passes.
_shadow_sets: TtlCache[tuple[str, str, int], ShadowSets] = TtlCache(
    lambda: settings.grant_cache_ttl_seconds, name="auth.label_sets", maxsize=20_000
)
# not a setting: the label sets one read loads; past it a shadow is capped
SETS_READ_MAX: Final = 50_000
# not a setting: how often the line saying a read stopped short is logged again
_SETS_LOG_EVERY_S: Final = 60.0
_sets_logged = 0.0
_SETS_SQL: Final = """
SELECT namespace, label_set_id, input_namespaces, item_set_id, item_count
FROM loom.label_sets FINAL
WHERE org = {org:String} AND namespace IN {shadows:Array(String)} AND removed = 0
ORDER BY namespace, label_set_id
LIMIT {cap:UInt64}
"""
_SETS_PG: Final = """
SELECT namespace, label_set_id, input_namespaces, item_set_id, item_count
FROM loom.label_sets
WHERE org = $1 AND namespace = ANY($2::text[]) AND NOT removed
ORDER BY namespace, label_set_id
LIMIT $3
"""


# The cache kind of `review_names`: no write moves its watermark, so a label set written
# since is seen once the grant cache's TTL passes.
REVIEW: Final = "label_review"
# not a setting: the (shadow, entry) pairs one read of the org's label sets takes
REVIEW_NAMES_MAX: Final = 1_000
# Ordered, so a read past the bound keeps the same pairs on every replica. A shadow's person
# entries are one pair, the prefix alone: they name no label namespace, so however many
# people the sets name they take no other pair's place, and a shadow whose sets hold only
# them still names its target.
_PERSON: Final = label_scope.PERSON_ENTRY_PREFIX
_NAMES_SQL: Final = f"""
SELECT DISTINCT namespace,
       arrayJoin(arrayMap(e -> if(startsWith(e, '{_PERSON}'), '{_PERSON}', e), input_namespaces))
           AS entry
FROM loom.label_sets FINAL
WHERE org = {{org:String}} AND removed = 0
ORDER BY namespace, entry
LIMIT {REVIEW_NAMES_MAX + 1}
"""
_NAMES_PG: Final = f"""
SELECT DISTINCT namespace,
       CASE WHEN starts_with(e.name, '{_PERSON}') THEN '{_PERSON}' ELSE e.name END AS entry
FROM loom.label_sets, unnest(input_namespaces) AS e(name)
WHERE org = $1 AND NOT removed
ORDER BY namespace, entry
LIMIT {REVIEW_NAMES_MAX + 1}
"""


@dataclass(frozen=True, slots=True)
class ReviewNames:
    """Who may have labelled outputs to review in one org: the label namespaces its live
    label sets name (person entries left out), the targets with a shadow that holds a live
    set, and the namespaces whose settings ask for review (`declassify_review`), working
    namespaces left out. `cut`: the read of the sets stopped at its bound, so a label
    namespace or a shadowed target past it is missing."""

    label_namespaces: frozenset[str] = frozenset()
    shadowed: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()
    cut: bool = False

    @property
    def targets(self) -> frozenset[str]:
        return self.shadowed | self.review


async def review_names(org: str) -> ReviewNames:
    """The org's `ReviewNames`, kept per org until the grant cache's TTL passes. Of sets
    holding more (shadow, entry) pairs than one read takes, the first by name are kept,
    and the cut is logged and answered (`cut`). Raises `LabelStateUnavailable` when the
    label state or the sets cannot be read."""
    return await grant_cache.org_value(REVIEW, org, _load_review)


async def _load_review(org: str) -> ReviewNames:
    state = await _state(org)
    try:
        if pg.enabled():
            rows = list(await pg.fetch_rows(_NAMES_PG, org))
        else:
            with ch.query_tag("labels.review_names"), ch.sequential_reads():
                rows = await ch.get_client().query_all(
                    _NAMES_SQL, {"org": org}, settings=ch.decision_settings()
                )
    except Exception as e:  # unread review targets refuse (503), never read as none
        raise LabelStateUnavailable() from e
    kept = rows[:REVIEW_NAMES_MAX]
    cut = len(rows) > REVIEW_NAMES_MAX
    if cut:
        log.warning(
            "label review names of %s: more than %d label set entries; the first kept",
            log_value(org),
            REVIEW_NAMES_MAX,
        )
    names = {
        label_scope.entry_namespace(str(r["entry"]))
        for r in kept
        if not label_scope.is_person_entry(str(r["entry"]))
    }
    return ReviewNames(
        label_namespaces=frozenset(names),
        shadowed=frozenset(naming.target_of(str(r["namespace"])) for r in kept),
        review=frozenset(
            n for n, f in state.settings.items() if f.declassify_review and not f.working_for
        ),
        cut=cut,
    )


# How a caller reaches a namespace at a role: `authz.row_reach` inside a request,
# `authz.claims_reach` over a token's claims outside one (`whoami`).
ReachAt = Callable[[str, "Role"], Awaitable[bool | None]]


async def holds_declassify_role(
    org: str, namespace: str, role: str, *, subject: str, reach: ReachAt
) -> bool:
    """Whether a caller holds `namespace`'s declassify role `role`: its admin role
    (`admin`), or membership of the group `role` names (`group:<id>`)."""
    from server.auth import authz, sharing

    if role == "admin":
        return await reach(namespace, authz.Role.ADMIN) is True
    return bool(subject) and role in await sharing.groups_of(org, subject)


async def declassifies_namespace(org: str, namespace: str, *, subject: str, reach: ReachAt) -> bool:
    """Whether a caller reads `namespace` and holds its declassify role, with no refusal:
    the one check `whoami`, the labelled lists and `governance.declassify` make. Raises
    `LabelStateUnavailable` when the org's settings cannot be read."""
    from server.auth import authz

    if await reach(namespace, authz.Role.VIEWER) is not True:
        return False
    role = (await facts(org, [namespace]))[namespace].declassify_role
    return await holds_declassify_role(org, namespace, role, subject=subject, reach=reach)


async def declassifies(auth: AuthInfo) -> bool:
    """Whether `auth` has labelled outputs to review in its org, as `whoami` answers it:
    a person who reads a label namespace a live label set names and holds its declassify
    role, or who administers, or holds the declassify role of, a target with a shadow or
    with `declassify_review`. False under the bot rules, in an org with neither, and while
    a read it needs fails (the label state, the caller's grants or groups), which is
    logged. Stops at the first hit."""
    from server.auth import authz

    org, subject = str(auth.org or ""), str(auth.subject or "")
    if not org or _bot_of(auth):
        return False

    async def reach(namespace: str, role: Role) -> bool | None:
        return await authz.claims_reach(auth, org, namespace, role)

    try:
        names = await review_names(org)
        for name in sorted(names.label_namespaces):
            if await declassifies_namespace(org, name, subject=subject, reach=reach):
                return True
        for target in sorted(names.targets):
            if await reach(target, authz.Role.ADMIN) is True:
                return True
            if await declassifies_namespace(org, target, subject=subject, reach=reach):
                return True
    except Exception as e:  # noqa: BLE001 — whoami's labelled-outputs hint never fails the call
        log.warning("whoami declassifies of %s read as false: %s", log_value(org), error_summary(e))
        return False
    return False


def drop_shadow_sets(org: str, shadow: str) -> None:
    """Forget what this process read of `shadow`'s label sets: a write just added one."""
    _shadow_sets.pop((org, shadow, grant_cache.mark(org, SETS)))


async def shadow_sets(org: str, shadows: Iterable[str]) -> dict[str, ShadowSets]:
    """Each of `shadows` with its live label sets, from this process's copy or one read of
    the shadows it lacks (sequentially consistent, or from Postgres under its authority).
    A read past `SETS_READ_MAX` rows keeps the first: the shadow it stopped in is capped
    with the sets it read and kept so, and the shadows after it are capped with none and
    not kept, so the next read loads them. Raises what the read raises."""
    out: dict[str, ShadowSets] = {}
    missing = []
    mark = grant_cache.mark(org, SETS)
    for shadow in dict.fromkeys(shadows):
        held = _shadow_sets.get((org, shadow, mark))
        if held is None:
            missing.append(shadow)
        else:
            out[shadow] = held
    if not missing:
        return out
    generation = _shadow_sets.generation
    rows = await _read_sets(org, sorted(missing))
    loaded: dict[str, list[ShadowSet]] = {s: [] for s in missing}
    for r in rows[:SETS_READ_MAX]:
        loaded[str(r["namespace"])].append(
            ShadowSet(
                set_ids.u64(int(r["label_set_id"])),
                tuple(str(e) for e in r["input_namespaces"] or ()),
                set_ids.u64(int(r["item_set_id"] or 0)),
                int(r["item_count"] or 0),
            )
        )
    # The shadow the read stopped in, and every one sorting after it, holds more sets.
    cut = str(rows[SETS_READ_MAX]["namespace"]) if len(rows) > SETS_READ_MAX else None
    if cut is not None:
        _log_sets_cut(org)
    for shadow, sets in loaded.items():
        capped = cut is not None and shadow >= cut
        out[shadow] = ShadowSets(tuple(sets), capped=capped)
        if not capped or shadow == cut:
            _shadow_sets.put((org, shadow, mark), out[shadow], generation=generation)
    return out


async def _read_sets(org: str, shadows: list[str]) -> list[Any]:
    if pg.enabled():
        return list(await pg.fetch_rows(_SETS_PG, org, shadows, SETS_READ_MAX + 1))
    with ch.query_tag("labels.sets"), ch.sequential_reads():
        return await ch.get_client().query_all(
            _SETS_SQL,
            {"org": org, "shadows": shadows, "cap": SETS_READ_MAX + 1},
            settings=ch.decision_settings(),
        )


def _log_sets_cut(org: str) -> None:
    global _sets_logged
    now = time.monotonic()
    if now - _sets_logged >= _SETS_LOG_EVERY_S:
        _sets_logged = now
        log.info(
            "label sets: org %s holds more than %d in one read; statements read the rest",
            log_value(org),
            SETS_READ_MAX,
        )


async def _with_shadows(org: str, scope: LabelScope) -> LabelScope:
    """`scope` with each target's shadow label sets the request may read (`shadows`): a
    set is readable when the request's reach holds every entry of it at the namespace's
    current incarnation (`label_scope.set_admitted`) and, for a set that carries items,
    when `_per_item_sets` reads it; such a set is also noted in `per_item`. Under a `none`
    ceiling no item is checked and no such set is read. A shadow whose sets one read could
    not load whole is `capped`, and a statement judges its sets in SQL by what the request
    holds of the namespaces the loaded sets name (`admit`); under the Postgres authority
    no statement can read the sets, so a scope holds no `admit` and a term binds the
    readable ids it holds. A person entry is held by whom the request reads as. A set that
    names a namespace the caller reads and the audience does not (`_admission`), or a
    person entry the caller holds and the audience hides, costs rows no read counts
    (`uncounted`). Label state that cannot be read serves no shadow row, and a namespace a
    set names whose grant the gate could not verify holds no set naming it; either way the
    scope says so (`shadows_unread`), and the removal part of `scope` is kept."""
    targets = [t for t in scope.targets or () if not naming.is_reserved_name(t)]
    if not targets:
        return scope
    try:
        sets = await shadow_sets(org, [naming.shadow_of(t) for t in targets])
        if not any(held.sets for held in sets.values()):
            return scope
        entries = {e for held in sets.values() for s in held.sets for e in s.entries}
        named = {
            label_scope.entry_namespace(e) for e in entries if not label_scope.is_person_entry(e)
        }
        # A capped shadow's statement judges sets the loader did not read, which may name
        # a person too.
        needs_persons = any(held.capped for held in sets.values()) or any(
            label_scope.is_person_entry(e) for e in entries
        )
        # Sets of items alone name nothing the gate decides: their items are checked below.
        admit, unverified = (
            await _admission(org, named, needs_persons=needs_persons)
            if named or needs_persons
            else (AdmitContext(), False)
        )
    except Exception as e:  # noqa: BLE001 — unreadable label state serves no shadow row
        log.warning("label sets of org %s unread: %s", log_value(org), error_summary(e))
        return replace(scope, shadows_unread=True)
    entered = {
        shadow: [s for s in held.sets if label_scope.set_admitted(s.entries, admit)]
        for shadow, held in sets.items()
    }
    per_item = await _per_item_sets(org, entered) if label_scope.lets_in_per_item() else {}
    shadows: dict[str, tuple[int, ...]] = {}
    for shadow, held in entered.items():
        items = per_item.get(shadow, frozenset())
        if readable := tuple(
            s.label_set_id for s in held if not s.item_set_id or s.label_set_id in items
        ):
            shadows[shadow] = readable
    return replace(
        scope,
        shadows=shadows,
        capped=frozenset(s for s, held in sets.items() if held.capped),
        allowed=scope.allowed | admit.allowed,
        org=org,
        admit=None if pg.enabled() else admit,
        shadows_unread=unverified,
        per_item=per_item,
        uncounted=not named.isdisjoint(reach.withheld_namespaces())
        or _audience_hides_a_person(entries, admit),
    )


async def _per_item_sets(
    org: str, entered: Mapping[str, Sequence[ShadowSet]]
) -> dict[str, frozenset[int]]:
    """Each shadow's label sets of `entered` that carry items and that the request reads:
    of the first `SHADOW_IDS_BOUND_MAX` of a shadow's, in id order, those whose item set
    `_readable_item_sets` reads. A shadow's read binds these ids even past that bound,
    where its subquery cannot run an item's check, so the rest are refused unchecked and
    counted."""
    bound = label_scope.SHADOW_IDS_BOUND_MAX
    carried = {shadow: [s for s in held if s.item_set_id] for shadow, held in entered.items()}
    if over := sum(max(len(sets) - bound, 0) for sets in carried.values()):
        metrics.count_label_per_item_check_capped(over)
    kept = {shadow: sets[:bound] for shadow, sets in carried.items()}
    checked = await _readable_item_sets(org, [s for sets in kept.values() for s in sets])
    return {
        shadow: items
        for shadow, sets in kept.items()
        if (items := frozenset(s.label_set_id for s in sets if s.item_set_id in checked))
    }


# --- The items a label set carries ---------------------------------------------------


@dataclass(slots=True)
class ItemMemo:
    """What the current request loaded of item sets, by (org, item set id), and learned of
    items, by org: whether each item's list admits it. `loaded` counts the item rows the
    request charged to `LABEL_ITEM_ROWS_LOADED_MAX`. `lock` is held across one scope's
    bound, load and check, so tasks of the request that build scopes at once load and check
    each item once, within one bound."""

    sets: dict[tuple[str, int], tuple[ItemRef, ...]] = field(default_factory=dict)
    items: dict[str, dict[ItemRef, bool]] = field(default_factory=dict)
    loaded: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


# The memo beside the principal it was built for. Binding a principal binds a new one
# (`context.set_current_auth`), before any task of the request starts, so the tasks a read
# fans out to share it.
items_memo: ContextVar[tuple[object, ItemMemo] | None] = ContextVar(
    "loom_label_items", default=None
)
_ITEM_SETS_SQL: Final = """
SELECT item_set_id, groupUniqArray((mirror, source_uri)) AS items
FROM loom.label_item_sets
WHERE org = {org:String} AND item_set_id IN {ids:Array(UInt64)}
GROUP BY item_set_id
"""
_ITEM_SETS_PG: Final = """
SELECT item_set_id, mirror, source_uri
FROM loom.label_item_sets
WHERE org = $1 AND item_set_id = ANY($2::bigint[])
"""


def _memo() -> ItemMemo:
    # A principal bound without `set_current_auth` (a probe that runs as a viewer) has no
    # memo of its own: each call gets a new one, kept nowhere, so nothing outlives the call.
    from server.auth import context

    bound = items_memo.get()
    if bound is None or bound[0] is not context.current_auth():
        return ItemMemo()
    return bound[1]


async def _readable_item_sets(org: str, sets: Sequence[ShadowSet]) -> frozenset[int]:
    """The item sets of `sets` the request reads: one that loads whole within the
    request's bound (`_load_item_sets`) and whose every item's list admits the request;
    only the items of whole sets are checked."""
    if not any(s.item_count > 0 for s in sets):
        return frozenset()
    memo = _memo()
    async with memo.lock:
        loaded = await _load_item_sets(org, memo, sets)
        whole = {i: items for i, items in loaded.items() if label_scope.RETIRED_ITEM not in items}
        admitted = await items_admitted(org, {i for items in whole.values() for i in items})
        return frozenset(i for i, items in whole.items() if admitted.issuperset(items))


async def load_item_sets(org: str, sets: Sequence[ShadowSet]) -> dict[int, tuple[ItemRef, ...]]:
    """The item sets of `sets` the request loads within its bound, each with its items,
    as a read loads them (`_load_item_sets`), for a caller that runs the check itself."""
    if not any(s.item_count > 0 for s in sets):
        return {}
    memo = _memo()
    async with memo.lock:
        return await _load_item_sets(org, memo, sets)


async def _load_item_sets(
    org: str, memo: ItemMemo, sets: Sequence[ShadowSet]
) -> dict[int, tuple[ItemRef, ...]]:
    """Each item set of `sets` the request loads, with its items, under `memo`'s lock. In
    the order given, a set the request has not loaded is taken when its `item_count` fits
    the item rows the request has left of `LABEL_ITEM_ROWS_LOADED_MAX`, which a load
    charges once it succeeds, and one it loaded costs nothing more. A set that does not
    fit is not loaded and its label sets are counted, and no reply says so. A set that
    loads fewer items than its label set counts carries the retired marker too, so no list
    admits it. An item set that cannot be read loads none."""
    taken: dict[int, int] = {}
    refused: set[int] = set()
    charge = 0
    for set_id, count in {s.item_set_id: s.item_count for s in sets if s.item_count > 0}.items():
        if (org, set_id) in memo.sets:
            taken[set_id] = count
        elif memo.loaded + charge + count <= label_scope.LABEL_ITEM_ROWS_LOADED_MAX:
            charge += count
            taken[set_id] = count
        else:
            refused.add(set_id)
    if refused:
        metrics.count_label_per_item_check_capped(sum(s.item_set_id in refused for s in sets))
    if not taken:
        return {}
    try:
        loaded = await item_sets(org, taken)
    except Exception as e:  # noqa: BLE001 — an unread item set serves no row that carries it
        log.warning("item sets of org %s unread: %s", log_value(org), error_summary(e))
        return {}
    memo.loaded += charge
    # A set that loads short lost an item to an erasure of its mirror; one holding the
    # retired marker lost one to a whole purge of its document, and is never read again.
    return {
        i: loaded[i] if len(loaded[i]) == count else (*loaded[i], label_scope.RETIRED_ITEM)
        for i, count in taken.items()
    }


async def item_sets(org: str, ids: Iterable[int]) -> Mapping[int, tuple[ItemRef, ...]]:
    """Each of `ids` with the items its set holds, sorted: from what the request already
    loaded, else from the store that keeps the label sets: one sequentially consistent
    statement per part of the ids that fits a form field, or one Postgres statement under
    its authority. An id no row holds answers none. Raises what the read raises."""
    memo = _memo().sets
    wanted = sorted({i for i in ids if i})
    if missing := [i for i in wanted if (org, i) not in memo]:
        loaded: dict[int, list[ItemRef]] = {i: [] for i in missing}
        for set_id, mirror, source_uri in await _read_item_sets(org, missing):
            loaded[set_id].append(ItemRef(mirror, source_uri))
        memo.update(((org, i), tuple(sorted(items))) for i, items in loaded.items())
    return {i: memo[(org, i)] for i in wanted}


async def _read_item_sets(org: str, ids: list[int]) -> list[tuple[int, str, str]]:
    if pg.enabled():
        rows = await pg.fetch_rows(_ITEM_SETS_PG, org, [set_ids.pg_int64(i) for i in ids])
        return [
            (set_ids.u64(int(r["item_set_id"])), str(r["mirror"]), str(r["source_uri"]))
            for r in rows
        ]
    grouped: list[dict[str, Any]] = []
    with ch.query_tag("labels.item_sets"), ch.sequential_reads():
        for part in ch_params.chunks(ids):
            grouped += await ch.get_client().query_all(
                _ITEM_SETS_SQL, {"org": org, "ids": part}, settings=ch.decision_settings()
            )
    return [
        (int(r["item_set_id"]), str(mirror), str(source_uri))
        for r in grouped
        for mirror, source_uri in r["items"]
    ]


async def items_admitted(org: str, items: Iterable[ItemRef]) -> frozenset[ItemRef]:
    """The items of `items` whose current list admits the current request. The check the
    knowledge plane installs (`label_scope.install_item_check`) runs once for the items
    the request has not checked yet, and its answer holds for the rest of the request. No
    installed check, a check that could not verify and one that fails admit none."""
    from server.auth.fail_closed import note_answered_unverified

    wanted = set(items)
    known = _memo().items.setdefault(org, {})
    if new := sorted(wanted - known.keys()):
        found = None
        if (check := label_scope.item_check()) is not None:
            try:
                # No read the check makes loads items again: it would wait on the lock
                # `_readable_item_sets` holds around this call.
                with label_scope.per_item_ceiling(Rows.NONE):
                    found = await check(org, new)
            except Exception as e:  # noqa: BLE001 — an item no check verified is read by no one
                log.warning("item check of org %s failed: %s", log_value(org), error_summary(e))
        admitted = found if found is not None else frozenset()
        known.update((i, i in admitted) for i in new)
        if found is None:
            # A row hidden because its items could not be checked is the server's answer.
            note_answered_unverified()
            metrics.count_label_per_item_checks("unverified", len(new))
        else:
            metrics.count_label_per_item_checks("admitted", sum(i in admitted for i in new))
            metrics.count_label_per_item_checks("refused", sum(i not in admitted for i in new))
    return frozenset(i for i in wanted if known.get(i))


def _audience_hides_a_person(entries: Iterable[str], admit: AdmitContext) -> bool:
    """Whether the request's audience hides a person entry its caller holds without one:
    a person reading for a group leaves out their own rows, which no read counts, as a
    namespace the audience cuts does (`_admission`)."""
    if not admit.audience:
        return False
    caller = AdmitContext(reader=admit.reader, bot=admit.bot)
    return any(
        label_scope.is_person_entry(e)
        and label_scope.entry_admitted(e, caller)
        and not label_scope.entry_admitted(e, admit)
        for e in entries
    )


# The namespaces one admission, or one dry run's targets, asks the gate about at once.
# not a setting: one request's fan-out; the client pools bound the total
_GATE_CHECKS_AT_ONCE: Final = 16


async def _admission(
    org: str, names: set[str], *, needs_persons: bool = False
) -> tuple[AdmitContext, bool]:
    """What the request holds of `names` (the namespaces label sets name), each at its
    current incarnation: those the gate admits the request to now (`authz.row_reach`, its
    caller's own reach, its audience and the label settings, as for a namespace it names).
    A namespace the gate answers as missing, a reach it could not verify (counted as such)
    and an erased namespace's old incarnation are held by no request; one the caller reads
    and the audience does not is noted as the audience's cut (`reach.withheld_namespaces`).
    No read counts the labelled rows such a cut costs, so the leg whose read takes the
    scope reads partial for the audience, even one that counts what else the audience
    withheld from it (`LabelScope.uncounted`). The checks decide which rows a read may
    show, not a namespace the call acts on, so none is kept for a repeat of the call
    (`request_work.handler_checks_unnoted`). Within a request the gate is asked once per
    namespace (`reach_memo`), whatever scope asks. With `needs_persons` (a set may name a
    person), the context also says whom the request reads as, its bot and its audience
    (`_person_context`). Beside it, whether the gate could not verify one of `names`, in
    this call or earlier in the request."""
    from server.auth import authz
    from server.auth.context import current_auth
    from server.auth.fail_closed import note_answered_unverified
    from server.core.background import bounded_gather

    memo = reach_memo.get()
    bound = reach.current()
    known = {} if memo is None else memo
    asked = sorted(n for n in names if (org, n, bound) not in known)
    with request_work.handler_checks_unnoted():
        verdicts = await bounded_gather(
            _GATE_CHECKS_AT_ONCE, (authz.row_reach(org, n) for n in asked)
        )
    for name, verdict in zip(asked, verdicts, strict=True):
        if verdict is None:
            note_answered_unverified()
        known[(org, name, bound)] = verdict
    held = [n for n in sorted(names) if known[(org, n, bound)]]
    incarnations = await facts(org, held)
    auth = current_auth()
    reader, bot, audience = (
        await _person_context(org, auth, bound)
        if needs_persons and auth is not None
        else ("", "", "")
    )
    admit = AdmitContext(
        frozenset(f"{n}#{incarnations[n].incarnation}" for n in held),
        reader=reader,
        bot=bot,
        audience=audience,
    )
    return admit, any(known[(org, n, bound)] is None for n in names)


async def _person_context(
    org: str, auth: AuthInfo, bound: reach.Reach | None
) -> tuple[str, str, str]:
    """Whom a request reads as for a person entry (its person's login handle,
    lower-cased: a person's own or personal token, a delegation's person, the person a
    strict caller acts for; '' for a bot's own token and an attribution caller), its run
    family when it follows the bot rules (`_bot_of`), and its audience, lower-cased."""
    from server.auth.own_namespace import person_behind

    if auth.impersonated_by:
        reader = auth.subject if auth.bot_flags.acting_for == "strict" else ""
    else:
        reader = person_behind(auth)
    if "@" in reader:
        reader = await _reader_handle(org, reader)
    audience = bound.audience.wire() if bound is not None else ""
    return reader.lower(), _bot_of(auth), audience.lower()


async def _reader_handle(org: str, address: str) -> str:
    """The login handle the address a request reads as stands for
    (`aliases.canonical_subject`, uncached as it is on the audience path), read once per
    request; a failed read raises and is kept by no request."""
    from server.auth import aliases

    memo = reader_memo.get()
    if memo is None:  # no principal bound: nothing to share the read with
        return await aliases.canonical_subject(org, address)
    key = (org, address)
    if key not in memo:
        memo[key] = await aliases.canonical_subject(org, address)
    return memo[key]


async def target_grants(org: str, target: str, names: Iterable[str]) -> TargetGrants:
    """What the grants and label settings hold now for `target` over `names`
    (`label_scope.target_grants`), which a write's label removes under `public`,
    `everyone` and `org_readable`. No incarnation is read: a write's label takes them from
    its evidence. Raises `LabelStateUnavailable` when the label state, the collection tree
    or a grant cannot be read."""
    wanted = set(names)
    try:
        p = await _grant_primitives(org, {target, *wanted})
    except LabelStateUnavailable:
        raise
    except Exception as e:  # an unread grant refuses the write (503), never decides a removal
        raise LabelStateUnavailable(
            "A grant of a namespace the write read could not be read."
        ) from e
    return label_scope.target_grants(target, wanted, p)


async def primitives(org: str, names: Iterable[str]) -> Primitives:
    """The org facts the lapse rule reads for `names`: what the grants and label settings
    hold (`_grant_primitives`), and the incarnation of each of `names`, read by key beside
    them. Raises as `_grant_primitives` does, and `LabelStateUnavailable` when the
    incarnations cannot be read."""
    wanted = sorted(set(names))
    reads: tuple[Coroutine[Any, Any, Any], ...] = (
        _grant_primitives(org, wanted),
        _incarnations(org, wanted),
    )
    p: Primitives
    incarnations: dict[str, int]
    p, incarnations = await gather_or_cancel(*reads)
    return replace(p, incarnations=MappingProxyType(incarnations))


async def _grant_primitives(org: str, names: Iterable[str]) -> Primitives:
    """The org facts a removal rule reads for `names` but the incarnations, from values
    cached until a change moves their watermark: the label state (default labels, working
    namespaces), the collection tree, the grants to everyone and to the public and, when
    a name is code, the repositories' audience grants. A collection's grant counts once it
    is in the tree. Raises `LabelStateUnavailable` when the label state or the audience
    grants cannot be read, and the grant cache's error when a grant cannot."""
    from server.auth import authz, sharing
    from server.auth.directory import directory

    reads: tuple[Coroutine[Any, Any, Any], ...] = (
        _state(org),
        sharing.tree(org),
        grant_cache.grant_map(org, EVERYONE),
        grant_cache.grant_map(org, PUBLIC),
    )
    state: _OrgState
    tree: sharing.Tree
    everyone: grant_cache.GrantMap
    public: grant_cache.GrantMap
    state, tree, everyone, public = await gather_or_cancel(*reads)
    wanted = set(names)
    # The public reaches a working namespace through its default label's namespaces.
    wanted.update(n for w in wanted & state.working for n in state.default_labels.get(w, ()))
    code = frozenset(n for n in wanted if directory().code_entry(org, n) is not None)
    return Primitives(
        everyone_direct=_granted(everyone, tree.parent),
        public_direct=_granted(public, tree.parent),
        parent=MappingProxyType(tree.parent),
        code=code,
        org_readable=frozenset(
            [n for n in code if await authz.is_org_readable_code_namespace(org, n)]
        ),
        audience_public=code & await _public_repositories(org) if code else frozenset(),
        default_label=state.default_labels,
        working_for=state.working,
    )


def _granted(grants: grant_cache.GrantMap, collections: Mapping[str, str]) -> frozenset[str]:
    """The collections of the tree `grants` holds a live grant on."""
    return frozenset(ns for ns, rank in grants.ranks.items() if rank and ns in collections)


async def _public_repositories(org: str) -> frozenset[str]:
    """The repository namespaces the public reads by their audience grants, with every
    branch that takes the readers of one of them, as an audience read reaches them. Raises
    `LabelStateUnavailable` when the grants cannot be read: unread grants decide no
    removal."""
    from server.auth.directory import ClassificationUnavailable, directory

    try:
        granted = await directory().audience_granted(org, [PUBLIC])
    except ClassificationUnavailable as e:
        raise LabelStateUnavailable("The repositories' audience grants could not be read.") from e
    return granted.union(*directory().inheriting_branches(org, granted).values())


# The least bound of one read of `entries_of` or `entries_naming`, which reads one entry
# past `label_removals_max` when that is higher; a read that meets its bound refuses
# rather than count too few.
# not a setting: a statement bound, far above the default `label_removals_max`
ENTRIES_READ_MAX: Final = 100_000
# The statements that read the entries, every column, whose target or whose removed
# namespace is one of the names asked.
_ENTRY_COLUMNS: Final = ", ".join(label_scope.SUMMARY_COLUMNS)
_ENTRIES_SQL: Final = {
    column: f"""
SELECT {_ENTRY_COLUMNS}
FROM loom.label_removals FINAL
WHERE org = {{org:String}} AND {column} IN {{names:Array(String)}}
LIMIT {{cap:UInt32}}
"""
    for column in ("namespace", "removed_namespace")
}
_ENTRIES_PG: Final = {
    column: f"""
SELECT {_ENTRY_COLUMNS}
FROM loom.label_removals
WHERE org = $1 AND {column} = ANY($2::text[])
LIMIT $3
"""
    for column in ("namespace", "removed_namespace")
}


async def entries_of(org: str, targets: Iterable[str]) -> tuple[SummaryEntry, ...]:
    """The removal entries of `targets`, every column, read past this process's copy:
    what a dry run counts, and what the label upkeep worker recounts and writes back
    whole."""
    return await _entries(org, "namespace", targets)


async def entries_naming(org: str, names: Iterable[str]) -> tuple[SummaryEntry, ...]:
    """The removal entries, of any target, that drop one of `names`, read past this
    process's copy."""
    return await _entries(org, "removed_namespace", names)


async def _entries(
    org: str, column: Literal["namespace", "removed_namespace"], names: Iterable[str]
) -> tuple[SummaryEntry, ...]:
    """Raises `LabelStateUnavailable` when the read fails or meets its bound: one entry
    past what `label_removals_max` lets the org hold, `ENTRIES_READ_MAX` at least, so a
    read refuses only where the request scope already hides every row of the org that
    carries an entry."""
    wanted = sorted(set(names))
    if not wanted:
        return ()
    cap = max(ENTRIES_READ_MAX, settings.label_removals_max + 1)
    try:
        if pg.enabled():
            rows = await pg.fetch_rows(_ENTRIES_PG[column], org, wanted, cap)
        else:
            with ch.query_tag("labels.entries"), ch.sequential_reads(), ch.decision_reads():
                rows = await ch.get_client().query_all(
                    _ENTRIES_SQL[column], {"org": org, "names": wanted, "cap": cap}
                )
    except Exception as e:  # an unread summary is never taken as empty: the caller refuses
        raise LabelStateUnavailable() from e
    if len(rows) >= cap:
        log.warning(
            "label removals: a read of org %s's summary met its bound of %d entries; refused",
            log_value(org),
            cap,
        )
        raise LabelStateUnavailable()
    return tuple(label_scope.summary_entry(r) for r in rows)


async def newly_lapsing(org: str, change: GrantChange) -> dict[str, list[Removal]]:
    """The removal entries `change` would lapse, by target, cleared ones included: those
    that drop a namespace the change reaches (with every collection below it for a change
    of `everyone` or a move, and every branch that takes a repository's readers for a
    change of its audience grants), and those of a target the change lets the public reach
    or whose default label it sets. Raises `LabelStateUnavailable` when the label state
    cannot be read."""
    from server.auth import sharing
    from server.auth.directory import directory

    n = change.namespace
    spans = {n}
    if change.kind == "audience":
        spans.update(*directory().inheriting_branches(org, [n]).values())
    names: set[str] = set()
    targets: set[str] = set()
    if change.kind == "default_label":
        targets = {n}
    elif (change.kind, change.subject) == ("grant", PUBLIC) or (
        change.kind == "audience" and change.audience_public
    ):
        # The public reaching a namespace reaches each working namespace labelled with it.
        state = await _state(org)
        labelled = (
            w for w in state.working if not spans.isdisjoint(state.default_labels.get(w, ()))
        )
        targets = {*spans, *labelled}
    if change.kind == "move" or (change.kind, change.subject) == ("revoke", EVERYONE):
        names = (await sharing.tree(org)).with_descendants({n})
    elif change.kind in ("revoke", "audience", "org_readable"):
        names = spans
    found = {*(await entries_naming(org, names)), *(await entries_of(org, targets))}
    if not found:
        return {}
    # A new default label's namespaces decide whether the public reaches a working target.
    asked = {*(r.namespace for r in found), *(r.target for r in found), *change.default_label}
    before = await primitives(org, asked)
    after = before
    for span in sorted(spans):
        after = label_scope.with_change(after, replace(change, namespace=span))
    return label_scope.newly_lapsed(found, before, after)


# The targets one dry run lists, at most.
# not a setting: a reply page bound
LAPSE_PREVIEW_TARGETS_MAX: Final = 200


async def lapse_preview(org: str, change: GrantChange) -> tuple[list[Withheld], bool]:
    """The rows `change` would hide, estimated per target from the summary, sorted by
    target, and whether the list was cut at `LAPSE_PREVIEW_TARGETS_MAX`. A target is
    listed only when it holds rows, or entries no count has estimated yet, and the caller
    reads it: one the gate refuses or cannot verify leaves no trace, its name, its count
    or its absence, and one it cannot verify marks the request the server's."""
    return _withheld(
        await _readable_lapsing(org, change, cleared=False, limit=LAPSE_PREVIEW_TARGETS_MAX + 1)
    )


async def lapse_entries(org: str, change: GrantChange) -> list[tuple[str, str]]:
    """Every entry `change` would lapse in a target the caller reads, uncut and cleared
    ones included, as (`<target>:<namespace>#<incarnation>`, rule): what the hash of a
    confirmed change covers, so an entry that starts to lapse between a dry run and its
    confirm refuses the confirm, and a count that clears an entry, or a write that
    stores it again, does not."""
    return _hashed_entries(await _readable_lapsing(org, change, cleared=True))


async def lapse_decision(
    org: str, change: GrantChange
) -> tuple[list[tuple[str, str]], tuple[list[Withheld], bool]]:
    """`lapse_entries` and `lapse_preview` of `change` from one read of what it lapses: a
    dry run's hash and the places it lists rest on the same entries."""
    lapsing = await _readable_lapsing(org, change, cleared=True)
    return _hashed_entries(lapsing), _withheld(lapsing)


def _hashed_entries(lapsing: list[tuple[str, list[Removal]]]) -> list[tuple[str, str]]:
    return [(f"{target}:{r.holder}", r.rule) for target, entries in lapsing for r in entries]


def _withheld(lapsing: list[tuple[str, list[Removal]]]) -> tuple[list[Withheld], bool]:
    """`lapse_preview` of `lapsing`: each target that holds an entry no count cleared,
    at most `LAPSE_PREVIEW_TARGETS_MAX`, and whether more did."""
    out = []
    for target, entries in lapsing:
        # A cleared entry lists no place: a count found it on no row.
        if live := [r for r in entries if not r.cleared]:
            rows = sum(r.est_rows for r in live)
            out.append(Withheld(target, rows, all(r.est_rows for r in live), _rows_by_rule(live)))
    return out[:LAPSE_PREVIEW_TARGETS_MAX], len(out) > LAPSE_PREVIEW_TARGETS_MAX


async def _readable_lapsing(
    org: str, change: GrantChange, *, cleared: bool, limit: int | None = None
) -> list[tuple[str, list[Removal]]]:
    """Each target whose removals `change` would lapse and the caller reads, sorted, with
    those entries (the ones a count cleared only with `cleared`), at most `limit`
    targets; a target left with no entry is not listed. The gate is asked about
    `_GATE_CHECKS_AT_ONCE` targets at a time, in order, until `limit` are listed, and
    keeps none of its checks for a repeat of the call: they decide what the reply lists,
    not a namespace the call acts on."""
    from server.auth import authz
    from server.auth.fail_closed import note_answered_unverified
    from server.operations.base import Role

    newly = await newly_lapsing(org, change)
    # A cleared entry still lapses, and a count found it on no row, an earlier version of a
    # head included.
    held = {t: rs if cleared else [r for r in rs if not r.cleared] for t, rs in newly.items()}
    targets = sorted(t for t, rs in held.items() if rs)
    out: list[tuple[str, list[Removal]]] = []
    with request_work.handler_checks_unnoted():
        for chunk in batched(targets, _GATE_CHECKS_AT_ONCE):
            verdicts = await gather_or_cancel(
                *(authz.row_reach(org, t, Role.VIEWER) for t in chunk)
            )
            if None in verdicts:
                # A target hidden because its grant could not be read is the server's answer.
                note_answered_unverified()
            out.extend(
                (t, held[t]) for t, verdict in zip(chunk, verdicts, strict=True) if verdict is True
            )
            if limit is not None and len(out) >= limit:
                break
    return out[:limit]


def _rows_by_rule(entries: Iterable[Removal]) -> dict[str, int]:
    by_rule: dict[str, int] = {}
    for r in entries:
        by_rule[r.rule] = by_rule.get(r.rule, 0) + r.est_rows
    return by_rule


_REMOVALS_SQL: Final = """
SELECT namespace, removed_namespace, incarnation, rule, est_rows, cleared
FROM loom.label_removals FINAL
WHERE org = {org:String}
ORDER BY namespace, removed_namespace, incarnation, rule
LIMIT {cap:UInt64}
"""
_REMOVALS_PG: Final = """
SELECT namespace, removed_namespace, incarnation, rule, est_rows, cleared
FROM loom.label_removals
WHERE org = $1
ORDER BY namespace, removed_namespace, incarnation, rule
LIMIT $2
"""


async def _load_removals(org: str) -> tuple[Removal, ...] | None:
    """The org's removal entries as stored now, cleared ones included (a cleared entry
    still names rows that carry it); None past `label_removals_max`, which hides every
    row that carries one."""
    cap = settings.label_removals_max + 1
    if pg.enabled():
        rows = await pg.fetch_rows(_REMOVALS_PG, org, cap)
    else:
        with ch.query_tag("labels.removals"), ch.sequential_reads(), ch.decision_reads():
            rows = await ch.get_client().query_all(_REMOVALS_SQL, {"org": org, "cap": cap})
    if len(rows) >= cap:
        log.info(
            "label removals: org %s holds more than %d; every row carrying one is hidden;"
            " document search reads each graph under that condition and scans a namespace"
            " whose page it leaves short, and every clustered one",
            log_value(org),
            settings.label_removals_max,
        )
        return None
    return tuple(label_scope.summary_entry(r) for r in rows)
