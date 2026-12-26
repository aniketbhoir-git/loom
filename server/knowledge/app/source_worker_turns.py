"""knowledge.source.worker.claim, .stored, .put, .commit and .renew: a worker subject
opens one turn of one document source assigned to it, reads what the source holds,
uploads its documents, renews its upstream share and closes the turn.

A worker has no listener, and the server holds no credential for it, so the worker asks
for work. `claim` answers the caller's source that has been due longest and takes the
source's turn lease, the one a native sync turn of the name would hold, for the turn's
whole bound; `commit` records progress and, with `done`, the outcome that schedules the
next turn (`domain.source_worker_schedule`). An agent's subject is offered the sources of
its own namespace and no other; a subject that is no agent's has no namespace of its
own and is offered the sources that name it across its org (`_offers_across`), in the
namespaces where its token holds the writer role (`_row_of`).

Inside the turn `stored` lists the source's copies (ids, revisions and hashes, never
text), all of them or those of the documents a call names, `put` writes one document
as the source's copy at the source's own address (`copy_uri`), and a commit's
`observations` retire the copies of documents the upstream no longer serves
(`domain.source_worker_observations`). Such a copy has no retirement queue entry, except
on a revoked last commit, whose entry covers every copy of the source, so any other
commit whose retirement legal holds keep back, unread or placed while it runs, is
refused (503 HOLDS_UNREADABLE) and stores no checkpoint. A copy is the sync's document:
its actor is `SYNC_WORKER_ACTOR`, set here from the proved turn, its metadata names the
calling subject, and it carries its card's tags beside the worker's own
(`card_tags.stamp`).

The source's exclusion list (`source_exclusions`) is read by two of them. `put` answers
`unchanged` for a listed document and stores nothing: a worker that does not know the
list takes that answer as any other. `claim` retires the copies the source still holds
of listed documents before it starts a turn, and answers the turn the upstream ids of
the list it read, which the worker drops from its listing. A list that cannot be read
starts no turn and ends the one an upload belongs to. `put` answers `unchanged` too for
a version a person erasure's keep-out holds, and retires the copy
(docs/architecture/speaker-erasure.md#upstream-ids-forms-and-change-history).

A source whose copies live in its namespace takes retention and a first-run backfill
window (docs/architecture/source-governance.md#assigned-sources). `claim` answers the
turn the earliest item time a new copy is stored at (`item_floor`), and the worker
fetches no listed document older than it that holds no copy; `put` answers `unchanged`
for an upload past retention, or before the window with no copy stored at its id or at
the listed id a moved document names (`moved_from`), and stores nothing. A commit
retires a reported copy already past retention that no legal hold keeps as retention
retires it, for good.

Every op requires the assignment: the caller is a service account calling as itself whose
subject is the row's `worker_subject`. Anyone else is answered as for a source that does
not exist: `none` by claim, CLAIM_LOST by the others. The others name their namespace,
so the transport requires the writer role there first. A claim skips the gate's
namespace check: across the org it starts a turn only where the caller holds that
role, so it hands out no turn its caller cannot commit.

A put a required regression suite refuses is recorded in the source's sync state
(`domain.source_worker_held`), so the source's status lists the address and the hash
results are recorded under; a later put of the document that is admitted removes the
entry (`_record`). The record is a report: the refusal never depends on it.

A turn paces its reader's steps to a share of its source's upstream budget
(`source_worker_budget`): a claim that asks for one reserves it under the turn lease, put,
stored and commit renew it, `knowledge.source.worker.renew` renews it between them, and
the turn's last commit releases it. Put, commit and renew teach the budget the
rate-limit answers the worker reports before the share is renewed, once the exchange's
own work is done, so a failed exchange teaches nothing its resend teaches again. An
exchange that sends no budget field reads nothing of the budget, but for the turn's last
commit, which releases the turn's share with one read of the budget whether or not the
worker paces: the claim may hold one the worker never renewed. Every claim answers the
protocol words this server serves (`server_features`), so a worker sends a field only to
a server that reads it; `upstream_disabled`, the commit's error code for an API the
upstream's admin turned off, only once every live process takes it, and `originals`, a
put of a file uploaded under the turn's claim or of a transcript
(`app.worker_originals`), likewise.

The copies of a source assigned with `access: mirrored` live in its namespace's mirror,
the turn's `home` (`mirrors.assigned_home`), each with the access list its upload
carried: a put without one stores nothing and answers `access_missing`, and the first
put with one makes the mirror. A reader of the namespace reads such a copy only while
its list admits the reader and is younger than the source's bound
(docs/architecture/access-lists.md). Such a source is offered, and the claim answers
`access_lists` among its `server_features`, only once every live process stores lists,
and `discoverability`, a list's class, once every live process reads that too.

A claim is `w1.<row version>.<32 random bytes>`, or `i1.` for an identity turn, which
reads a source's users and groups (`identity_stream`) and ends with the last page of
`knowledge.source.worker.put_identities` in place of a commit. Both kinds hold the same
turn lease, so a source runs one turn at a time. Only a claim's SHA-256 is kept, as the
holder of the lease row and, beside the row version, as the state's `turn`. A turn ends
by its last commit or page, by its age (the lease's TTL, never renewed), and by any
rewrite of the registry row, which changes the version the claim names.

A claim from a worker that holds a revision of the source's spec a namespace admin asked
to qualify, and lists `qualify_revision`, may be a turn bound to that revision
(`conformance.revision_due`): its `profile_digest` is the revision's, and it qualifies
that spec and lists nothing. The claim is the revision's try
(`conformance.revision_claimed`): a turn that never ends waits as long as one that ends
with no report. Its last commit records the report, the declared contract and the link
pattern the revision sent beside the assigned spec's, and ends the turn leaving every
other key of the sync state as the claim found it, so the source's next turn runs under
the assigned spec at once.
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import functools
import hashlib
import json
import logging
import math
import re
import secrets
import time
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Iterator,
    Mapping,
    Sequence,
)
from datetime import datetime, timedelta
from itertools import islice
from typing import Any, Final, Literal, NamedTuple

from server.auth import agents, authz, machines
from server.auth.context import current_auth, current_caller
from server.core import instances, leases, naming, request_work, source_context
from server.core.ch import decision_reads, own_write_reads, sequential_reads
from server.core.datetimes import iso_utc_ms, utc_now
from server.core.errors import (
    ChecksRequiredError,
    ClaimLostError,
    DerivedFromMirrorError,
    HoldsUnreadableError,
    LabelTooWideError,
    ModelCallDeferred,
    ModelCallRefused,
    ModelEndpointInsecure,
    PreconditionFailedError,
    SecretRefusedError,
    SourceAddressTakenError,
    ValidationError,
)
from server.core.hashing import sha256_document_text, sha256_text
from server.core.logging_config import log_value
from server.core.pg_lease import PublicationPending
from server.core.ratelimit import Slot, admit_route, caller_slot, org_charged
from server.core.shielded import finish_cleanup, shielded
from server.core.ttl_cache import MISS, TtlCache
from server.knowledge.api.models_knowledge import KnowledgeUpsertInput
from server.knowledge.api.models_source_worker import (
    READER_OPTIONS_MAX_BYTES,
    KnowledgeSourceWorkerAttention,
    KnowledgeSourceWorkerBudget,
    KnowledgeSourceWorkerClaimInput,
    KnowledgeSourceWorkerClaimOutput,
    KnowledgeSourceWorkerCommitInput,
    KnowledgeSourceWorkerCommitOutput,
    KnowledgeSourceWorkerDocument,
    KnowledgeSourceWorkerItem,
    KnowledgeSourceWorkerMailbox,
    KnowledgeSourceWorkerPutInput,
    KnowledgeSourceWorkerPutOutput,
    KnowledgeSourceWorkerQualify,
    KnowledgeSourceWorkerRateLimitAnswer,
    KnowledgeSourceWorkerRenewInput,
    KnowledgeSourceWorkerRenewOutput,
    KnowledgeSourceWorkerStoredInput,
    KnowledgeSourceWorkerStoredItem,
    KnowledgeSourceWorkerStoredOutput,
    KnowledgeSourceWorkerTurn,
    TurnKind,
)
from server.knowledge.app import (
    assigned_sources,
    catalog_probe,
    catalog_tags,
    conformance,
    copy_freshness,
    coverage_sources,
    document_effects,
    document_gate,
    document_removals,
    document_state,
    ingest_jobs,
    item_links_write,
    leak_probe,
    legal_holds,
    mail_guard,
    mirrors,
    private_sync,
    removal_audit,
    revocation_purge,
    screening,
    source_claims,
    source_controls,
    source_exclusions,
    source_passes,
    source_profile,
    source_push_turns,
    source_retirements,
    source_tiers,
    source_unread,
    suppression,
    writes,
)
from server.knowledge.app import sources as source_ops
from server.knowledge.app import unfurl as unfurl_app
from server.knowledge.app.document_effects import WriteContext
from server.knowledge.app.mcp_worker_read import MAX_LIVE_TEXT_BYTES
from server.knowledge.app.source_worker_budget import WORKER_FEATURES, TurnBudget
from server.knowledge.domain import access_list, card_tags, convert, entry_links, hidden_text, media
from server.knowledge.domain import source_exclusions as exclusions
from server.knowledge.domain import source_passes as passes
from server.knowledge.domain import source_worker_held as holds
from server.knowledge.domain import source_worker_observations as observations
from server.knowledge.domain import source_worker_schedule as schedule
from server.knowledge.domain import sources as domain
from server.knowledge.domain.assigned_source import (
    MAX_ITEM_ID_BYTES,
    PUSH_READER,
    AssignedItem,
    AssignedSourceConfig,
    AssignedSourceRefused,
    assigned_bound_s,
    assigned_config,
    assigned_prefix,
    assigned_uri,
    copy_end,
    copy_uri,
    decode_assigned_source,
)
from server.knowledge.domain.discussion import TurnMap
from server.knowledge.domain.document_gate import HeldDocument
from server.knowledge.domain.facets import UNDECLARED_COUNT
from server.knowledge.domain.item_links import HELD_BACK, WriteCounts
from server.knowledge.domain.legal_holds import source_names_of, unreadable_message
from server.knowledge.domain.mail_guard import (
    MAIL_SOURCES_MIGRATION,
    MAIL_UNREADABLE,
    MailUnreadable,
)
from server.knowledge.domain.source_contract import WORDS, WordResult, check_link_pattern
from server.knowledge.domain.source_controls import (
    HOLDS_UNREADABLE,
    RETENTION_UNREADABLE,
    TIER_MISMATCH,
    Controls,
    ControlsUnreadable,
    new_pass_id,
    window_anchor,
)
from server.knowledge.domain.source_fields import (
    BYTES_KEY,
    DATE_KEY,
    DOCUMENT_ID_KEY,
    stamped,
    stored_date,
    stored_link,
)
from server.knowledge.domain.source_unread import SUMMARY_KEY, Summary
from server.knowledge.domain.sources import (
    MIRRORED_ACCESS,
    NAMESPACE_ACCESS,
    SYNC_WORKER_ACTOR,
    AccessRefused,
    KnowledgeSource,
    stored_uri,
)
from server.knowledge.domain.unfurl import Sections, UnfurlConfig
from server.knowledge.domain.worker_originals import ORIGINALS, WORKER_ORIGINALS_MIGRATION
from server.knowledge.store import documents as documents_repo
from server.knowledge.store import source_retirements as retirement_queue
from server.knowledge.store import sources as store
from server.memory.app import labels as write_labels
from server.memory.app.provenance import writer_actor
from server.memory.domain import lineage
from server.memory.domain.labels import LabelSet
from server.observability import audit, metrics
from server.observability.budget_shape import note_budget_shape, note_costlier_budget_shape
from server.observability.traffic_class import current_traffic_class
from server.operations.base import Role
from server.settings import settings

log = logging.getLogger(__name__)

_CLAIM_FORM = "w1"
_IDENTITY_FORM = "i1"
DOCUMENTS: Final = "documents"
IDENTITIES: Final = "identities"
_FORMS: Final[dict[str, TurnKind]] = {_CLAIM_FORM: DOCUMENTS, _IDENTITY_FORM: IDENTITIES}
# The upstream budget's method class a turn of each kind draws on.
_METHOD_CLASS: Final[dict[str, str]] = {DOCUMENTS: "default", IDENTITIES: "identity"}
ATTENTION_MAX = 8  # not a setting: the claim op's wire contract
MIN_RETRY_SECONDS = 15  # not a setting: the claim op's wire contract
# What a commit that reports revoked access spends retiring copies before it answers;
# the retirement worker finishes from the queued entry.
REVOKED_RETIRE_SECONDS = 10.0  # not a setting: bounds the commit's answer
# How long a put waits for the namespace's sources lease to record what a suite holds;
# past it the record is left to the next put of the document.
RECORD_LEASE_WAIT_SECONDS = 1.0  # not a setting: bounds what a record adds to a put's answer
# What a copy's metadata records of how its text was read from a file, kept when its row
# alone is written for the same bytes (`keeps_chunks`).
READING_KEYS: Final = (media.TRANSCRIBED_BY_KEY, "extraction_coverage")
# The end of a copy's address, which a page of `stored` names as its cursor.
_ADDRESS_END = re.compile(r"[0-9a-f]{64}")
# The ops whose uploads are labelled (`upload_label`).
WORKER_PUT = "knowledge.source.worker.put"
WORKER_PUT_BATCH = "knowledge.source.worker.put_batch"
MIRROR_COPY_LABEL_TEXT = (
    "This source's copies are read through each document's own access list and carry no "
    "label: send labels: [] or none, and write content derived from Loom reads with "
    "knowledge.upsert."
)
SOURCE_COPY_LABEL_TEXT = (
    "A source's copy is stored in its namespace and carries no label that names another "
    "namespace: send labels: [] or none, and write content derived from Loom reads with "
    "knowledge.upsert."
)
# Why the audit row of a retirement a commit's observations asked for says it happened.
_REPORTED = retirement_queue.REPORTED
# The word a claim adds to `server_features` once every live process stores the access
# list a mirrored source's upload carries.
ACCESS_LISTS_FEATURE = "access_lists"
# The word a claim adds beside it once every live process reads a list's
# `discoverability`, which an older build's wire model refuses as an unknown key.
DISCOVERABILITY_FEATURE = "discoverability"
# The attention status of a mirrored source whose per-document permissions wait for a
# person: a worker that puts the access probe, or a fix after a probe that failed.
QUALIFICATION_REQUIRED = "qualification_required"
# The word a claim adds once every live process takes a commit's error code
# `upstream_disabled` and its `disabled_action`: an older build refuses the code.
UPSTREAM_DISABLED_FEATURE = domain.UPSTREAM_DISABLED

UNREAD_TEXT = (
    "Loom couldn't read this source's retention settings; nothing was stored. A namespace "
    "admin saves them again."
)


class TurnControls(NamedTuple):
    """What a turn's puts apply of their source's controls: the controls, their secret
    policy and their unfurl option (None for none)."""

    controls: Controls
    policy: screening.ScreenPolicy
    unfurl: UnfurlConfig | None


# A turn's controls, by source and holder: its puts read the source's controls and
# compile its allow patterns and unfurl option once, and screen, gate and unfurl under
# controls at most 30 s old.
_turn_controls: TtlCache[tuple[str, str, str, str, str], TurnControls] = TtlCache(
    30, name="knowledge.worker_turn_controls"
)
# A turn's profile reads, by source and holder (`turn_profiles`): its puts' derives read
# the source's stored profile once, and a profile change reaches them within 30 s.
_turn_profiles: TtlCache[tuple[str, str, str, str, str], source_profile.ProfileMemo] = TtlCache(
    30, name="knowledge.worker_profiles"
)


def _worker_subject(org: str) -> str:
    """The subject of a service account calling as itself in `org`; '' for a call with no
    auth context, a token acting for another subject or pinned to a reader, and any
    other caller."""
    auth = current_auth()
    if (
        auth is None
        or not auth.is_service_account
        or auth.impersonated_by
        or auth.read_user_id
        or auth.reads_as_creator
        or auth.org != org
    ):
        return ""
    return auth.subject or ""


def _holder(claim: str) -> str:
    """The turn lease's holder for `claim`: its digest, never the claim."""
    return "ws:" + hashlib.sha256(claim.encode("utf-8")).hexdigest()


def _new_claim(version: int, kind: TurnKind) -> str:
    nonce = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")
    form = _CLAIM_FORM if kind == DOCUMENTS else _IDENTITY_FORM
    return f"{form}.{version}.{nonce}"


def _claim_parts(claim: str) -> tuple[TurnKind, int] | None:
    """The turn kind and row version a claim names; None for text that is no claim."""
    form, _, rest = claim.partition(".")
    version, _, nonce = rest.partition(".")
    kind = _FORMS.get(form)
    if kind is None or not version.isdecimal() or not nonce:
        return None
    return kind, int(version)


def _turn_id(version: int, holder: str) -> str:
    """A turn as the sync state names it: the row version it runs on and its holder."""
    return f"{version}.{holder}"


def _same_registration(state: schedule.TurnState, version: int) -> bool:
    """Whether the stored cursor is the registration's at row version `version`: a turn
    of that version committed it. Another row version starts the listing over."""
    return state.turn.startswith(f"{version}.")


def _lost() -> ClaimLostError:
    return ClaimLostError("the claim is not current; claim the source's next turn")


class _Offer(NamedTuple):
    """One of the caller's sources as a poll weighs it: its key, the row version read,
    its registration, its turn state, who reads its copies (`access`), the sync detail
    the state was read from, which only a `none` answer reads further, and whether it
    runs identity turns and their state. It holds no item."""

    namespace: str
    name: str
    version: int
    config: AssignedSourceConfig
    state: schedule.TurnState
    access: str
    detail: Mapping[str, Any]
    identity: bool
    identities: schedule.IdentityState


class _Due(NamedTuple):
    src: KnowledgeSource
    config: AssignedSourceConfig
    items: tuple[AssignedItem, ...]
    state: schedule.TurnState
    detail: Mapping[str, Any]
    identities: schedule.IdentityState

    def offer(self) -> _Offer:
        src = self.src
        return _Offer(
            src.namespace,
            src.name,
            src.version,
            self.config,
            self.state,
            src.access,
            self.detail,
            src.identity_stream,
            self.identities,
        )


def _poll_slot() -> Slot:
    """Where the poll of a subject with no namespace of its own draws in a namespace
    bucket's place: a slot of the caller's own (its token's org and subject), so one
    worker's polls spend no other's and no namespace's name reaches it."""
    return caller_slot("source-worker-poll", current_auth())


async def _rows_at_home(org: str, home: str, subject: str) -> dict[tuple[str, str], _Due]:
    """The caller's sources in its own namespace, by key: one read of that namespace's
    key range and one of its sync states."""
    rows = await store.assigned_to(
        org, home, subject, limit=int(settings.knowledge_sources_max_per_namespace)
    )
    states = await store.read_states(org, home, {row.name: row.source_id for row in rows})
    found: dict[tuple[str, str], _Due] = {}
    for src in rows:
        try:
            config, items = decode_assigned_source(src)
        except AssignedSourceRefused:
            continue
        detail = domain.json_object((states.get(src.name) or {}).get("detail", ""))
        found[(src.namespace, src.name)] = _Due(
            src,
            config,
            items,
            schedule.turn_state(detail),
            detail,
            schedule.identity_state(detail),
        )
    return found


async def _offers_across(org: str, subject: str) -> list[_Offer]:
    """The sources that name `subject` as their worker, whichever namespace of the org
    holds them: one statement over the registry that answers only such rows, and one
    over their sync states, never a read per namespace. The rows come without their
    items; `_row_of` reads the one a turn is about to start on."""
    rows = await store.assigned_across(org, subject)
    states = await store.read_states_of(
        org, {(row.namespace, row.name): row.source_id for row in rows}
    )
    offers: list[_Offer] = []
    for row in rows:
        try:
            config = assigned_config(row.config_json)
        except AssignedSourceRefused:
            continue
        stored = states.get((row.namespace, row.name)) or {}
        detail = domain.json_object(stored.get("detail", ""))
        identity, _kind = domain.identity_options(domain.json_object(row.options_json))
        offers.append(
            _Offer(
                row.namespace,
                row.name,
                row.version,
                config,
                schedule.turn_state(detail),
                row.access,
                detail,
                identity,
                schedule.identity_state(detail),
            )
        )
    return offers


def _writer_gate(org: str) -> Callable[[str], Awaitable[bool]]:
    """Whether the calling token holds the writer role on a namespace of `org`, the role
    the transport requires of a turn's commit there. One gate answers for a claim
    (`authz.CachedGate`): it reads the caller's grants once, and each namespace is
    decided once, however many of the caller's sources it holds. A role the gate cannot
    confirm is not held, and grants that cannot be read refuse the claim (503)."""
    auth = current_auth()
    gate = authz.CachedGate(auth, org) if auth is not None else None
    verdicts: dict[str, bool] = {}

    async def may_write(namespace: str) -> bool:
        if namespace not in verdicts:
            verdicts[namespace] = gate is not None and await gate.admits(namespace, Role.WRITER)
        return verdicts[namespace]

    return may_write


async def _row_of(
    org: str, subject: str, offer: _Offer, may_write: Callable[[str], Awaitable[bool]]
) -> _Due | None:
    """The whole row of a due `offer`, read fresh; None where the caller could not
    commit the turn (`may_write`), so no claim starts one it cannot end, and when the
    row is no longer the assignment the poll read: rewritten, removed, or handed to
    another subject."""
    if not await may_write(offer.namespace):
        return None
    with sequential_reads():
        src = await store.get_source(org, offer.namespace, offer.name)
    if src is None or src.version != offer.version or src.worker_subject != subject:
        return None
    try:
        config, items = decode_assigned_source(src)
    except AssignedSourceRefused:
        return None
    return _Due(src, config, items, offer.state, offer.detail, offer.identities)


async def handle_knowledge_source_worker_claim(
    input: KnowledgeSourceWorkerClaimInput,
) -> KnowledgeSourceWorkerClaimOutput:
    # A build before the access lists migration would read a copy's list as unread and
    # drop it on its next rewrite.
    lists_stored = await assigned_sources.access_lists_stored()
    answer = await _claim(input, lists_stored=lists_stored)
    # Every answer, `none` included: the list is how a worker learns that lists are stored.
    features = [ACCESS_LISTS_FEATURE] if lists_stored else []
    if features and await instances.fleet_at_cached(access_list.DISCOVERABILITY_MIGRATION):
        features.append(DISCOVERABILITY_FEATURE)
    if await instances.fleet_at_cached(domain.UPSTREAM_DISABLED_MIGRATION):
        features.append(UPSTREAM_DISABLED_FEATURE)
    if await instances.fleet_at_cached(WORKER_ORIGINALS_MIGRATION):
        features.append(ORIGINALS)
    if await instances.fleet_at_cached(MAIL_SOURCES_MIGRATION):
        features.append(mail_guard.FEATURE)
    answer.server_features = [*WORKER_FEATURES, *features]
    return answer


async def _claim(
    input: KnowledgeSourceWorkerClaimInput, *, lists_stored: bool
) -> KnowledgeSourceWorkerClaimOutput:
    idle = int(settings.knowledge_source_sync_interval_seconds)
    subject = _worker_subject(input.org)
    if not subject:
        return KnowledgeSourceWorkerClaimOutput(status="none", retry_after_s=idle)
    # An agent's subject reads its own namespace and nothing else, whatever names it.
    home = agents.home_of(subject)
    # The claim op skips the transport's namespace authorization (`skip_namespace_authz`),
    # so the transport draws no namespace bucket for it: the poll's is drawn here, on the
    # caller's home or its own slot, before the first read, and `_row_of` checks the
    # caller's write role on each source it offers from elsewhere.
    # The org's bucket, and with it the share of the agent's trust domain, only when
    # the transport's early charge did not draw them.
    admit_route(
        "knowledge.source.worker.claim",
        home or _poll_slot(),
        org=input.org,
        actor=subject,
        traffic_class=current_traffic_class(),
        org_tier=not org_charged(),
        group=agents.trust_of(subject),
    )
    rows: dict[tuple[str, str], _Due] = {}
    with sequential_reads():  # a registration another replica just wrote is the current one
        if home:
            rows = await _rows_at_home(input.org, home, subject)
            offers = [found.offer() for found in rows.values()]
        else:
            offers = await _offers_across(input.org, subject)
    if input.name:
        # A claim that names a source weighs it alone, by the name `sync_now` reads, so an
        # owner's service claims the source it pushes and no other.
        named = (input.namespace, domain.normalize_name(input.name))
        offers = [offer for offer in offers if (offer.namespace, offer.name) == named]
    if not lists_stored:
        # Neither claimed nor counted as waiting: such a source waits for the rollout.
        offers = [offer for offer in offers if offer.access != MIRRORED_ACCESS]
    now = utc_now()
    waiting: list[KnowledgeSourceWorkerAttention] = []
    next_due: datetime | None = None

    def claimable(offer: _Offer) -> bool:
        """Whether `offer` may start a turn now; one that may not is counted among the
        sources that wait for a person, or towards the earliest due time."""
        nonlocal next_due
        if schedule.needs_person(offer.state, offer.version):
            waiting.append(
                KnowledgeSourceWorkerAttention(
                    namespace=offer.namespace,
                    name=offer.name,
                    status=offer.state.status,
                    reason=offer.state.reason,
                )
            )
            return False
        at = schedule.due_at(
            offer.state,
            version=offer.version,
            interval=source_ops.assigned_interval(offer.config, access=offer.access),
            now=now,
        )
        if at > now:
            next_due = at if next_due is None else min(next_due, at)
            return False
        return True

    def identity_claimable(offer: _Offer) -> bool:
        """Whether `offer` may start an identity turn now; one whose identities are not
        due yet counts towards the earliest due time."""
        nonlocal next_due
        if not offer.identity or schedule.needs_person(offer.state, offer.version):
            return False
        at = schedule.identities_due_at(
            offer.identities, bound_s=assigned_bound_s(offer.config), now=now
        )
        if at > now:
            next_due = at if next_due is None else min(next_due, at)
            return False
        return True

    runs = [
        offer
        for offer in offers
        if not offer.config.paused
        and offer.config.reader in input.readers
        and offer.config.profile_digest in input.profile_digests
    ]
    # Only a claim that paces its reads is offered an identity turn: every read of users
    # and groups draws on the source's budget.
    identity_due = (
        [offer for offer in runs if identity_claimable(offer)]
        if IDENTITIES in input.kinds and input.budget_want_rps is not None
        else []
    )
    due = [offer for offer in runs if DOCUMENTS in input.kinds and claimable(offer)]
    may_write = _writer_gate(input.org)
    features = frozenset(input.features)
    held = frozenset(input.profile_digests)
    # Identity turns first, the one read longest ago first: they are short, and a source
    # whose memberships pass its bound admits nobody by a group.
    answer = await _first_started(
        input.org,
        subject,
        sorted(identity_due, key=lambda o: o.identities.read_at),
        rows,
        may_write,
        functools.partial(
            _identity_under_lease,
            claimable=identity_claimable,
            want_rps=float(input.budget_want_rps or 0),
            now=now,
        ),
        tier_held=source_tiers.held,
        kind=IDENTITIES,
        now=now,
    )
    if answer is None:
        # The turn that ended longest ago first, so a busy source hides no other.
        answer = await _first_started(
            input.org,
            subject,
            sorted(due, key=lambda o: o.state.turn_ended_at),
            rows,
            may_write,
            functools.partial(
                _under_lease,
                claimable=claimable,
                waiting=waiting,
                want_rps=input.budget_want_rps,
                features=features,
                held=held,
            ),
            tier_held=functools.partial(_tier_held, waiting=waiting),
            kind=DOCUMENTS,
            now=now,
        )
    if answer is not None:
        return answer
    retry = idle
    if next_due is not None:
        retry = max(MIN_RETRY_SECONDS, min(idle, math.ceil((next_due - now).total_seconds())))
    attention = waiting[:ATTENTION_MAX]
    # Only the room left is judged: each judgement parses a stored report.
    attention += islice(_unqualified(runs, features), ATTENTION_MAX - len(attention))
    return KnowledgeSourceWorkerClaimOutput(status="none", retry_after_s=retry, attention=attention)


async def _first_started(
    org: str,
    subject: str,
    offers: list[_Offer],
    rows: dict[tuple[str, str], _Due],
    may_write: Callable[[str], Awaitable[bool]],
    start: Callable[[_Due, str], Awaitable[_Started | None]],
    *,
    tier_held: Callable[[KnowledgeSource], bool],
    kind: TurnKind,
    now: datetime,
) -> KnowledgeSourceWorkerClaimOutput | None:
    """The answer of the first of `offers`, in their order, that starts a turn of `kind`:
    its whole row (`_row_of`), which `tier_held` may hold before any lease, its turn lease
    (`_take`), then `start` with the state read under that lease. Another replica of the
    caller may have ended the source's turn between the poll's read and the lease, so
    that state decides whether a turn starts, and is the one the answer is built from.
    None when no offer starts one."""
    for offer in offers:
        key = (offer.namespace, offer.name)
        found = rows.get(key) or await _row_of(org, subject, offer, may_write)
        if found is None:
            continue
        src = found.src
        if tier_held(src):
            continue
        claim = await _take(src, kind)
        if not claim:
            continue
        started = await start(found, claim)
        if started is not None:
            source_context.note(src.source_id)
            return _claimed(claim, now, started, kind=kind)
        # No longer due, and nobody was told this claim: a request cancelled here still
        # gives the lease back.
        await shielded(
            _release(domain.turn_lease_name(src.org, src.namespace, src.name), _holder(claim)),
            name="knowledge.source.worker.claim.release",
        )
    return None


def _tier_held(src: KnowledgeSource, waiting: list[KnowledgeSourceWorkerAttention]) -> bool:
    """Whether `src` is held by its tier; a held one takes no lease and is counted among
    the sources that wait for a namespace admin."""
    if not source_tiers.held(src):
        return False
    waiting.append(_blocked(src, TIER_MISMATCH))
    return True


def _unqualified(
    offers: Sequence[_Offer], features: Collection[str]
) -> Iterator[KnowledgeSourceWorkerAttention]:
    """The mirrored sources among `offers` whose `document_permissions` a person must
    see to: unproven while the calling worker puts no access probe, or failed by the
    leak probe. Their turns go on; each copy is read through its own access list. A push
    source is never among them: its owner sends each list, and no probe reads one."""
    waits = {"probe_failed"}
    if conformance.QUALIFY_CANARY not in features:
        waits.add("unproven")  # no turn of this worker puts a probe that proves it
    return (
        KnowledgeSourceWorkerAttention(
            namespace=offer.namespace, name=offer.name, status=QUALIFICATION_REQUIRED
        )
        for offer in offers
        if offer.access == MIRRORED_ACCESS
        and offer.config.reader != PUSH_READER
        and not schedule.needs_person(offer.state, offer.version)
        and conformance.permissions_state(offer.detail, offer.config.profile_digest) in waits
    )


class _Started(NamedTuple):
    """What a claimed turn starts from: the source with the sync state read under its
    lease, how many copies it holds, the upstream ids of its exclusion list, the turn's
    upstream share (None for a claim that asked for none), and its `item_floor`."""

    found: _Due
    copies: int
    excluded: list[str]
    budget: KnowledgeSourceWorkerBudget | None
    # The qualification the turn runs, None for none.
    qualify: KnowledgeSourceWorkerQualify | None
    # The spec the turn binds: the assigned one, or the revision it qualifies.
    digest: str
    floor: str
    # Of a mail source, each mailbox with why the turn withholds it; None for another.
    mailboxes: list[KnowledgeSourceWorkerMailbox] | None = None


async def _under_lease(
    found: _Due,
    claim: str,
    claimable: Callable[[_Offer], bool],
    waiting: list[KnowledgeSourceWorkerAttention],
    want_rps: float | None,
    features: Collection[str],
    held: Collection[str],
) -> _Started | None:
    """What the turn `claim` just took the lease of starts from: `found` with the sync
    state read under that lease, how many copies the source holds once those of
    excluded documents are retired, the upstream ids of the exclusion list read here, a
    mail source's mailboxes, the share of `want_rps` reserved for the turn after every
    read that can fail, the turn's item floor, and the qualification it runs and the
    spec it binds, which the worker's `features` and the digests it `held` decide; None
    when that state is not `claimable`, for a source whose exclusion list, controls or
    mail fields cannot be read, or whose stale access probe unread legal holds or a hold
    placed since the read keep back, which joins `waiting`, and once the claim no longer
    holds the lease.
    The qualification is judged at the lease's taking, the instant the turn's last commit
    records as its claim, so a request made since waits for the next turn there too. A
    qualification with an access probe or bound to a revision is recorded in the sync
    state (`_qualify_noted`) before the count, which then holds no stale probe. Nobody
    was told the claim yet, so a read or a write that fails or is cancelled gives the
    lease back, to the end, before it raises."""
    src = found.src
    try:
        stored = await source_ops._read_state(src)
        detail = domain.json_object(stored.get("detail", ""))
        fresh = found._replace(
            state=schedule.turn_state(detail),
            detail=detail,
            identities=schedule.identity_state(detail),
        )
        if not claimable(fresh.offer()):
            return None
        try:
            # Before the count: a copy of an excluded document, written through a
            # replica that does not read the list or by an upload that passed its check
            # before the document was listed, takes none of the turn's room.
            listed = await source_exclusions.held(src)
            await source_exclusions.retire_held(src, listed)
        except exclusions.ExclusionsUnreadable:
            waiting.append(_blocked(src, exclusions.UNREADABLE))
            return None
        try:
            floor = await _item_floor(src)
        except ControlsUnreadable:
            log.warning("source %s: retention unread", src.source_id)
            waiting.append(_blocked(src, RETENTION_UNREADABLE))
            return None
        claimed_at = await _lease_taken_at(src, claim)
        if claimed_at is None:
            return None
        qualify, digest = _qualify_turn(src, found.config, detail, features, held, claimed_at)
        if _noted(qualify) or any(k in detail for k in _CLAIM_KEYS):
            stale = detail.get(conformance.TURN_KEY)
            try:
                await _qualify_noted(src, claim, stale, qualify, digest, claimed_at=claimed_at)
            except HoldsUnreadableError:
                # The stale probe stays named for a later claim; only the holds of this
                # source's home keep it back (unread, or one placed since the read), so
                # the other sources go on.
                log.warning(
                    "source %s: legal holds kept the stale access probe back", src.source_id
                )
                waiting.append(_blocked(src, HOLDS_UNREADABLE))
                return None
        with sequential_reads():  # a replica behind the last turn's uploads
            home = await mirrors.assigned_home(src)
            copies = await store.count_assigned_copies(src.org, home, src.source_id) if home else 0
        # Each pass decides a mail source's mailboxes again, on fresh facts: a person found
        # since the last pass withholds their mailbox from this one. Before the budget's
        # share, which a read that fails here would hold until its lease ends.
        try:
            mailboxes = await mail_guard.claim_mailboxes(src, detail)
        except MailUnreadable:
            waiting.append(_blocked(src, MAIL_UNREADABLE))
            return None
        if passes.running_turn(detail) is not None:
            await _fold_lapsed(fresh, home)
        budget = None
        if want_rps is not None:
            budget = await TurnBudget.of(src, _holder(claim), detail).lease(want_rps)
        excluded = exclusions.upstream_ids(src.source_id, listed)
        return _Started(fresh, copies, excluded, budget, qualify, digest, floor, mailboxes)
    except BaseException:
        await finish_cleanup(
            _release(domain.turn_lease_name(src.org, src.namespace, src.name), _holder(claim)),
            name="knowledge.source.worker.claim.release",
        )
        raise


async def _lease_taken_at(src: KnowledgeSource, claim: str) -> datetime | None:
    """When the turn lease `claim` holds was taken, on the lease store's clock, as
    `current` reads it for `Turn.claimed_at`; None once the claim no longer holds it."""
    row = await store.turn_holder(domain.turn_lease_name(src.org, src.namespace, src.name))
    return row.acquired_at if row is not None and row.holder == _holder(claim) else None


def _qualify_turn(
    src: KnowledgeSource,
    config: AssignedSourceConfig,
    detail: Mapping[str, Any],
    features: Collection[str],
    held: Collection[str],
    claimed_at: datetime,
) -> tuple[KnowledgeSourceWorkerQualify | None, str]:
    """The qualification a turn of `src` claimed at `claimed_at` runs, None for none, and
    the digest of the spec the turn binds: a revision of it the worker holds, unless a
    request for the assigned spec made since the revision's waits
    (`conformance.revision_due`), else the assigned spec's (`conformance.qualify_due`).
    An access probe goes with it for a mirrored source whose worker puts one, while its
    spec sends reports (`conformance.names_probe`)."""
    digest = config.profile_digest
    revision = conformance.revision_due(
        detail, digest, now=claimed_at, held=held, features=features
    )
    reason: conformance.Reason | None = (
        "request" if revision else conformance.qualify_due(detail, digest, now=claimed_at)
    )
    if reason is None:
        return None, digest
    digest = revision or digest
    probed = (
        src.access == MIRRORED_ACCESS
        and conformance.QUALIFY_CANARY in features
        and conformance.names_probe(detail, digest)
    )
    qualify = KnowledgeSourceWorkerQualify(
        reason=reason, canary=leak_probe.new_canary() if probed else None, revision=bool(revision)
    )
    return qualify, digest


# The sync-state keys a claim records its qualification in, which the next claim drops.
_CLAIM_KEYS: Final = (conformance.TURN_KEY, conformance.REVISION_TURN_KEY)


def _noted(qualify: KnowledgeSourceWorkerQualify | None) -> bool:
    """Whether the claim records the qualification `qualify` in the sync state: one with
    an access probe, or bound to a revision, whose last commit must know which."""
    return qualify is not None and (qualify.canary is not None or qualify.revision)


def _claimed_qualification(detail: Mapping[str, Any], holder: str) -> Mapping[str, Any]:
    """The qualification the claim of `holder` handed out, as its claim recorded it; empty
    for none and for another claim's."""
    held = detail.get(conformance.TURN_KEY)
    return held if isinstance(held, Mapping) and held.get("holder") == holder else {}


def _canary_id(entry: object) -> str:
    """The document id of the access probe a recorded qualification names; '' for none."""
    canary = entry.get("canary") if isinstance(entry, Mapping) else None
    document_id = canary.get("document_id") if isinstance(canary, Mapping) else None
    return document_id if isinstance(document_id, str) and document_id else ""


def probe_uri(turn: Turn) -> str:
    """The copy address of the access probe the turn's claim recorded; '' for none."""
    document_id = _canary_id(_claimed_qualification(turn.detail, turn.holder))
    return copy_uri(turn.src, document_id) if document_id else ""


async def _qualify_noted(
    src: KnowledgeSource,
    claim: str,
    stale: object,
    qualify: KnowledgeSourceWorkerQualify | None,
    digest: str,
    *,
    claimed_at: datetime,
) -> None:
    """Record in the sync state the qualification `qualify` the new turn `claim`, claimed
    at `claimed_at`, runs when it names an access probe (`TURN_KEY`) or binds the
    revision `digest` (`REVISION_TURN_KEY`, and the claim as the revision's try), in
    place of the records an earlier turn left, whose access probe (`stale`) is retired
    first: the copy a last commit keeps named, or the probe of a claim that was lost or a
    turn that timed out. A retirement that fails raises before the write, so the probe
    stays named for the next claim: HoldsUnreadableError when unread legal holds or a hold
    placed since the read keep it back, which skips the source (`_under_lease`). One
    write under the sources lease, on the state read again there, which a commit writes
    under the same lease, so neither loses the other's keys."""
    if stale_id := _canary_id(stale):
        turn = await current(src.org, src.namespace, src.name, claim)
        await _retire_uris(turn, [copy_uri(turn.src, stale_id)])
    async with source_ops.sources_lease(src.org, src.namespace):
        stored = await source_ops._read_state(src)
        after = domain.json_object(stored.get("detail", ""))
        for key in _CLAIM_KEYS:
            after.pop(key, None)
        if qualify is not None and qualify.canary is not None:
            after[conformance.TURN_KEY] = {
                "holder": _holder(claim),
                "reason": qualify.reason,
                "canary": qualify.canary.model_dump(),
            }
        if qualify is not None and qualify.revision:
            after[conformance.REVISION_TURN_KEY] = {"holder": _holder(claim), "digest": digest}
            after = conformance.revision_claimed(after, digest, claimed_at=claimed_at)
        await store.write_state(
            src.org,
            src.namespace,
            src.name,
            source_id=src.source_id,
            state_value=stored.get("state_value", ""),
            detail=after,
        )


async def _identity_under_lease(
    found: _Due,
    claim: str,
    claimable: Callable[[_Offer], bool],
    want_rps: float,
    now: datetime,
) -> _Started | None:
    """What the identity turn `claim` just took the lease of starts from: `found` with the
    sync state read under that lease and the share of `want_rps` reserved for it under
    the `identity` method class; None when that state is not `claimable`, and when the
    budget grants no share (paused, held by others, or not answering), which holds the
    source's identity turns until the share could start and leaves the claim to offer a
    document turn. A granted share records the claim in the state
    (`schedule.identities_claimed`), so a turn whose last page never lands waits as a
    failed one, and is counted failed here, at the next claim. A read or write that fails
    or is cancelled gives the lease and the share back before it raises."""
    src = found.src
    holder = _holder(claim)
    try:
        stored = await source_ops._read_state(src)
        detail = domain.json_object(stored.get("detail", ""))
        fresh = found._replace(
            state=schedule.turn_state(detail),
            detail=detail,
            identities=schedule.identity_state(detail),
        )
        if not claimable(fresh.offer()):
            return None
        budget = TurnBudget.of(src, holder, detail, method_class=_METHOD_CLASS[IDENTITIES])
        share = await budget.lease(want_rps)
        if share.rps <= 0:
            await budget.end()
            wait = max(MIN_RETRY_SECONDS, math.ceil(share.paused_for_s or share.ends_in_s))
            await _write_identities(
                src,
                functools.partial(schedule.identities_held, until=now + timedelta(seconds=wait)),
            )
            metrics.record_identity_turn(schedule.IDENTITY_RATE_LIMITED)
            return None
        try:
            await _write_identities(
                src,
                functools.partial(
                    schedule.identities_claimed,
                    turn=_turn_id(src.version, holder),
                    now=now,
                    lapse_s=int(settings.knowledge_source_sync_max_pass_seconds),
                    interval=source_ops.assigned_interval(found.config, access=src.access),
                    bound_s=assigned_bound_s(found.config),
                ),
            )
        except BaseException:
            await finish_cleanup(budget.end(), name="knowledge.source.worker.claim.budget")
            raise
        if fresh.identities.turn and not fresh.identities.done:
            # The last turn's lease lapsed before its last page landed.
            metrics.record_identity_turn(schedule.FAILED)
        return _Started(fresh, 0, [], share, None, found.config.profile_digest, "")
    except BaseException:
        await finish_cleanup(
            _release(domain.turn_lease_name(src.org, src.namespace, src.name), holder),
            name="knowledge.source.worker.claim.release",
        )
        raise


async def _write_identities(
    src: KnowledgeSource, change: Callable[[dict[str, Any]], dict[str, Any]]
) -> None:
    """Write `change` of `src`'s sync state's detail; the caller holds its turn lease, so
    no turn writes the state meanwhile."""
    async with source_ops.sources_lease(src.org, src.namespace):
        stored = await source_ops._read_state(src)
        detail = domain.json_object(stored.get("detail", ""))
        await store.write_state(
            src.org,
            src.namespace,
            src.name,
            source_id=src.source_id,
            state_value=stored.get("state_value", ""),
            detail=change(detail),
        )


def _blocked(src: KnowledgeSource, reason: str) -> KnowledgeSourceWorkerAttention:
    """A source this claim starts no turn on, named with `reason`: what could not be read
    (its exclusion list, its controls, its mail fields, or legal holds unread or a hold
    placed since the read) is read again at the next claim, and a tier hold lasts until a
    namespace admin sets the source's tier, or an override for that tier and this
    deployment's."""
    return KnowledgeSourceWorkerAttention(
        namespace=src.namespace, name=src.name, status=schedule.BLOCKED, reason=reason
    )


async def _item_floor(src: KnowledgeSource) -> str:
    """The earliest item time a new copy of `src` is stored at, as the turn answers it
    (`Controls.upload_floor`); '' for a source that takes no retention or none of it.
    ControlsUnreadable when the controls, or an acting change row, cannot be read, as the
    served gate and the source's listed state judge them (`controls_for_turn`)."""
    if not domain.retention_governed(src):
        return ""
    now = utc_now()
    controls = await source_controls.controls_for_turn(src)
    return iso_utc_ms(controls.upload_floor(window_anchor(src.created_at, now), now))


async def _fold_lapsed(found: _Due, home: str) -> None:
    """Fold the counts of the turn the source's sync state names, which ran past its bound
    without its last commit, into its listing, where one runs, and record its pass as
    failed; the state then names no turn its counts are (`COUNTS_TURN`), so they are
    folded once. The new turn holds the lease, so that turn commits nothing more. Under
    the sources lease, its state read again there. Never raises: a fold that fails is
    counted as an `unfolded` pass record. A fold whose write was not answered may have
    landed; otherwise the state still names the turn, which a later claim folds again,
    and once the new turn commits, the lapsed turn's counts are lost and the listing's
    documents and pages can fall."""
    src = found.src
    try:
        async with source_ops.sources_lease(src.org, src.namespace):
            stored = await source_ops._read_state(src)
            detail = domain.json_object(stored.get("detail", ""))
            now = utc_now()
            folded = passes.lapsed(detail, now=_second(now))
            if folded is None:
                return
            counted, listing = folded
            folded_in = {passes.LISTING: listing.stored()} if listing is not None else {}
            await source_ops._update_state(src, stored, folded_in, dropped=(passes.COUNTS_TURN,))
        state = schedule.turn_state(detail)
        claimed_at = schedule.parsed_time(counted.started_at) or now
        full = schedule.claimed_full(
            state,
            version=src.version,
            full_interval=source_ops.assigned_full_interval(src),
            claimed_at=claimed_at,
            periodic=source_push_turns.periodic(found.config),
        )
        recorded = _ended_pass(
            src,
            home,
            claimed_at,
            {**detail, **folded_in},
            state,
            full=full,
            status="failed",
            complete=False,
            trigger=None,
            now=now,
        )
    except Exception as e:  # noqa: BLE001 — a lapsed turn's progress must not fail the claim
        log.warning("source worker: folding a lapsed turn failed: %s", type(e).__name__)
        metrics.record_source_pass_records("unfolded", 1)
        return
    await source_passes.record(recorded)


async def _take(src: KnowledgeSource, kind: TurnKind) -> str:
    """A claim of a turn of `kind` on `src`, taken now, or '' while the source is being
    retired or another holder keeps its turn lease. The lease lives for the turn's whole
    bound and is never renewed."""
    with sequential_reads():
        # Queued before the row goes inactive: a removal in progress starts no turn.
        if await source_ops._retirement_pending(src):
            return ""
    claim = _new_claim(src.version, kind)
    # An attempt that failed or was cancelled may have landed: `take` deletes a key
    # nobody was told of.
    lease = await leases.take(
        domain.turn_lease_name(src.org, src.namespace, src.name),
        ttl_s=float(settings.knowledge_source_sync_max_pass_seconds),
        holder=_holder(claim),
    )
    return claim if lease is not None else ""


def _resumed_at(state: schedule.TurnState, version: int) -> str:
    """The checkpoint a turn on row version `version` claimed from `state` resumes at: the
    stored cursor when it is the registration's (`_same_registration`), else '' (from the
    start)."""
    return state.checkpoint if _same_registration(state, version) else ""


def _claimed(
    claim: str, now: datetime, started: _Started, *, kind: TurnKind
) -> KnowledgeSourceWorkerClaimOutput:
    found = started.found
    src, config, items, state = found.src, found.config, found.items, found.state
    copies = started.copies
    mirrored = src.access == MIRRORED_ACCESS
    if kind == IDENTITIES:
        # No document of the source is read: no item, cursor or exclusion list.
        return KnowledgeSourceWorkerClaimOutput(
            status="claimed",
            claim=claim,
            turn_ends_in_s=int(settings.knowledge_source_sync_max_pass_seconds),
            source=KnowledgeSourceWorkerTurn(
                namespace=src.namespace,
                name=src.name,
                source_id=src.source_id,
                reader=config.reader,
                ref=config.ref,
                generation=config.generation,
                profile_digest=config.profile_digest,
                selection=config.selection,
                changed_since=False,
                full=True,
                access="mirrored" if mirrored else "namespace",
                permission_lag_bound_s=assigned_bound_s(config) if mirrored else 0,
                qualify=None,
            ),
            budget=started.budget,
            turn_kind=IDENTITIES,
        )
    same = _same_registration(state, src.version)
    caps, _ = conformance.qualified(src, found.detail, digest=started.digest)
    return KnowledgeSourceWorkerClaimOutput(
        status="claimed",
        claim=claim,
        turn_ends_in_s=int(settings.knowledge_source_sync_max_pass_seconds),
        source=KnowledgeSourceWorkerTurn(
            namespace=src.namespace,
            name=src.name,
            source_id=src.source_id,
            reader=config.reader,
            ref=config.ref,
            generation=config.generation,
            profile_digest=started.digest,
            selection=config.selection,
            changed_since=config.changed_since,
            items=[KnowledgeSourceWorkerItem(id=item.id) for item in items],
            full=schedule.full(
                state,
                version=src.version,
                full_interval=source_ops.assigned_full_interval(src),
                now=now,
                periodic=source_push_turns.periodic(config),
            ),
            checkpoint=_resumed_at(state, src.version),
            remaining_documents=max(0, config.max_documents - copies),
            excluded=started.excluded,
            page_size_floor=settings.knowledge_page_size_floor,
            page_retries=settings.knowledge_page_retries,
            access="mirrored" if mirrored else "namespace",
            permission_lag_bound_s=assigned_bound_s(config) if mirrored else 0,
            qualify=started.qualify,
            proven=[word for word in WORDS if caps.proven(word)],
            cursor_hold_left=schedule.cursor_hold_left(found.detail)
            if same
            else schedule.CURSOR_HOLD_PASSES,
            item_floor=started.floor,
            mailboxes=started.mailboxes,
        ),
        budget=started.budget,
    )


class Turn(NamedTuple):
    """A proved turn: the registry row read fresh, its assignment, the turn's holder and
    when its lease was taken (None for a turn already recorded as ended), and its kind."""

    src: KnowledgeSource
    config: AssignedSourceConfig
    holder: str
    claimed_at: datetime | None
    # The stored sync state, read with the row.
    stored: dict[str, str]
    # Its detail, parsed.
    detail: dict[str, Any]
    # Where the copies live (`mirrors.assigned_home`): the namespace, or a mirrored
    # source's mirror, '' while its namespace has none and the source holds no copy.
    home: str
    # A mirrored source's bound on a copy's list, in seconds (`assigned_bound_s`).
    bound_s: int
    kind: TurnKind = DOCUMENTS

    def budget(self) -> TurnBudget:
        """The turn's hold on its source's upstream budget, under its kind's method class."""
        return TurnBudget.of(
            self.src, self.holder, self.detail, method_class=_METHOD_CLASS[self.kind]
        )

    @property
    def state_id(self) -> str:
        """The turn as the sync state names it."""
        return _turn_id(self.src.version, self.holder)

    @property
    def interval(self) -> int:
        """Seconds between the source's document turns (`assigned_interval`)."""
        return source_ops.assigned_interval(self.config, access=self.src.access)

    def documents_due_s(self, detail: dict[str, Any], now: datetime) -> int:
        """Seconds from `now` until the source's next document turn may start, by the
        sync state's `detail`."""
        return _next_due_s(detail, self.src.version, self.interval, now)

    async def still_current(self) -> None:
        """CLAIM_LOST unless the turn still holds its lease on the registry row's version
        (`_still_current`)."""
        await _still_current(self)

    async def release(self) -> None:
        """Give the turn's lease up; a failure leaves it to expire by its TTL."""
        src = self.src
        await _release(domain.turn_lease_name(src.org, src.namespace, src.name), self.holder)


async def _shared(
    turn: Turn,
    want_rps: float | None,
    answers: Sequence[KnowledgeSourceWorkerRateLimitAnswer] = (),
) -> KnowledgeSourceWorkerBudget | None:
    """Teach the turn's budget the rate-limit `answers` an exchange reported, then renew
    the turn's share with `want_rps`; None for an exchange that asked for none. One that
    sends neither field, as every exchange of a worker that does not pace, reads nothing
    of the budget."""
    if want_rps is None and not answers:
        return None
    budget = turn.budget()
    await budget.observe(answers)
    return None if want_rps is None else await budget.lease(want_rps)


async def current(
    org: str,
    namespace: str,
    name: str,
    claim: str,
    *,
    kind: TurnKind | None = DOCUMENTS,
    ended_ok: bool = False,
) -> Turn:
    """Prove `claim` is the current turn of the caller's source, in order: the caller
    rule; the claim is of `kind` (None: either); the row read fresh still names the
    caller and has the version inside the claim; one read of the lease row shows the
    claim's digest holds it and the hold has not lapsed. Any failure: CLAIM_LOST, and a
    row that is gone or has another version also releases the lease.
    `ended_ok`: a turn the state records as ended by this claim passes without its
    lease, which its last commit released; without it that turn is CLAIM_LOST, whether
    or not its lease row is still there. A commit holds `sources_lease`, so no rewrite
    of the row lands between this proof and its write of the state; an upload proves the
    turn again around its storage writes (`_still_current`)."""
    subject = _worker_subject(org)
    parts = _claim_parts(claim)
    if not subject or parts is None or (kind is not None and parts[0] != kind):
        raise _lost()
    claimed, version = parts
    holder = _holder(claim)
    lease_name = domain.turn_lease_name(org, namespace, name)
    with sequential_reads():
        src = await store.get_source(org, namespace, name)
        if src is None or src.version != version:
            # The row the claim names is gone or rewritten: its turn ended. The release
            # is keyed by the claim's digest, so it frees no lease another claim holds.
            await _release(lease_name, holder)
            raise _lost()
        if not domain.is_assigned(src) or src.worker_subject != subject:
            raise _lost()
        try:
            config, _items = decode_assigned_source(src)
        except AssignedSourceRefused:
            raise _lost() from None
        if source_tiers.held(src):
            # The deployment's tier changed since the claim (a change of the source's own
            # tier rewrites the row, ended above): the turn ends here, and the lease with it.
            await _release(lease_name, holder)
            raise source_tiers.claim_lost()
        stored = await source_ops._read_state(src)
        home = await mirrors.assigned_home(src)
    if src.access == MIRRORED_ACCESS and home:
        src = dataclasses.replace(src, mirror=home)  # `domain.home` reads it
    bound = assigned_bound_s(config) if src.access == MIRRORED_ACCESS else 0
    detail = domain.json_object(stored.get("detail", ""))
    if claimed == IDENTITIES:
        identities = schedule.identity_state(detail)
        ended = identities.turn == _turn_id(version, holder) and identities.done
    else:
        state = schedule.turn_state(detail)
        ended = state.turn == _turn_id(version, holder) and state.turn_done
    if ended:
        # The state decides, not the lease row: a release that failed leaves the row
        # until it lapses, and a turn that ended lists and uploads nothing.
        if ended_ok:
            source_context.note(src.source_id)
            return Turn(src, config, holder, None, stored, detail, home, bound, claimed)
        raise _lost()
    try:
        row = await store.turn_holder(lease_name)
    except Exception as e:  # noqa: BLE001 — an unreadable lease row proves no turn
        log.warning("knowledge.source.worker: the turn lease read failed: %s", type(e).__name__)
        raise _lost() from None
    if row is None or row.holder != holder or row.stale:
        raise _lost()
    # The call's ledger row books to the source whose turn it proved.
    source_context.note(src.source_id)
    return Turn(src, config, holder, row.acquired_at, stored, detail, home, bound, claimed)


async def _release(lease_name: str, holder: str) -> None:
    """Give the turn lease up; a failure leaves it to expire by its TTL."""
    try:
        await store.release_turn(lease_name, holder)
    except Exception as e:  # noqa: BLE001 — the lease expires by its TTL
        log.warning("knowledge.source.worker: the turn lease release failed: %s", type(e).__name__)


def _next_due_s(after: dict[str, Any], version: int, interval: int, now: datetime) -> int:
    state = schedule.turn_state(after)
    if schedule.needs_person(state, version):
        return int(settings.knowledge_source_sync_interval_seconds)
    wait = schedule.due_at(state, version=version, interval=interval, now=now) - now
    return max(0, math.ceil(wait.total_seconds()))


async def _turn_ended(
    turn: Turn,
    after: dict[str, Any],
    answer: KnowledgeSourceWorkerCommitOutput,
    *,
    interval: int,
    now: datetime,
    keep_lease: bool = False,
) -> None:
    """End the turn its last commit landed for: the answer names when the next turn is
    due by the sync state `after`, and the turn lease is given up unless `keep_lease`,
    as a turn that ended revoked keeps it for the commit that retires its copies."""
    src = turn.src
    answer.next_due_s = _next_due_s(after, src.version, interval, now)
    if not keep_lease:
        await _release(domain.turn_lease_name(src.org, src.namespace, src.name), turn.holder)


def _reader_report(input: KnowledgeSourceWorkerCommitInput) -> dict[str, Any]:
    """What the reader reports of itself, stored with the turn's end; a field a worker
    leaves out keeps what the last turn sent. Options over their bound refuse the commit
    before anything is written."""
    options = input.reader_options
    if options is not None and len(json.dumps(options).encode("utf-8")) > READER_OPTIONS_MAX_BYTES:
        raise ValidationError(f"reader_options: at most {READER_OPTIONS_MAX_BYTES:,} bytes")
    if not input.done:
        return {}
    report = {"reader_options": options, "reader_stats": input.reader_stats}
    return {key: value for key, value in report.items() if value is not None}


def _contract_report(
    input: KnowledgeSourceWorkerCommitInput, profile_digest: str, now: datetime
) -> dict[str, Any]:
    """The table contract a turn's last commit reports, stored with the profile it ran on
    and when, which the source shows while it stays assigned on that profile
    (`sources._table_contract`); {} keeps what the last turn sent."""
    if not input.done or input.table_contract is None:
        return {}
    reported = input.table_contract.model_dump()
    at = now.replace(microsecond=0).isoformat()
    return {"table_contract": {**reported, "profile_digest": profile_digest, "at": at}}


def _verified(src: KnowledgeSource) -> None:
    """A turn that ended without an error verified the source: this process reads the
    new stamp and state on its next request, serves the copies again and lists the
    source by its new state."""
    copy_freshness.forget(src.org, src.namespace)
    coverage_sources.forget(src.org, src.namespace)


async def handle_knowledge_source_worker_commit(
    input: KnowledgeSourceWorkerCommitInput,
) -> KnowledgeSourceWorkerCommitOutput:
    turn, answer = await _commit(input)
    # Outside the sources lease, which every write of the namespace's sources waits for.
    if input.done or turn.claimed_at is None:
        # The turn ended: the budget learns what it reported, then drops its share, even
        # for a worker that sent no budget field since its claim, which may hold one.
        budget = turn.budget()
        await budget.observe(input.rate_limit_answers)
        await budget.end()
    else:
        answer.budget = await _shared(turn, input.budget_want_rps, input.rate_limit_answers)
    return answer


def _check_commit(input: KnowledgeSourceWorkerCommitInput) -> None:
    """Refuse a commit whose error code, failure reason, dropped element kind, checkpoint
    or count of observations is out of bounds, or whose report names a reason only the
    server's leak probe gives, before any read."""
    if input.error and input.error not in schedule.ERROR_CODES:
        raise ValidationError(f"error: '' or one of {', '.join(schedule.ERROR_CODES)}")
    report = input.qualification
    if report is not None and any(
        r.reason.startswith(conformance.PROBE_REASON) for r in report.results
    ):
        # Read as no probe judging the word, it would owe nothing and keep the last proof.
        raise ValidationError(
            f"qualification: a reason starting '{conformance.PROBE_REASON}' is the server's"
        )
    if not input.failed_reasons.keys() <= set(schedule.FAILED_REASONS):
        raise ValidationError(f"failed_reasons: each one of {', '.join(schedule.FAILED_REASONS)}")
    if not input.dropped_elements.keys() <= schedule.DROPPED_KINDS:
        kinds = ", ".join(sorted(schedule.DROPPED_KINDS))
        raise ValidationError(f"dropped_elements: each key one of {kinds}")
    if len(input.checkpoint.encode("utf-8")) > schedule.MAX_CHECKPOINT_BYTES:
        raise ValidationError(f"checkpoint: at most {schedule.MAX_CHECKPOINT_BYTES} bytes")
    # The setting has no ceiling, and one bulk delete retires a commit's observations.
    most = min(
        int(settings.knowledge_source_retire_documents_per_pass), source_retirements.ASSIGNED_PAGE
    )
    if len(input.observations) > most:
        raise ValidationError(f"observations: at most {most} a commit")


async def _commit(
    input: KnowledgeSourceWorkerCommitInput,
) -> tuple[Turn, KnowledgeSourceWorkerCommitOutput]:
    """Record the commit `input`: the turn it proved and the answer."""
    _check_commit(input)
    report = _reader_report(input)
    revoked = input.done and input.error == "access_revoked"
    async with source_ops.sources_lease(input.org, input.namespace):
        turn = await current(
            input.org,
            input.namespace,
            domain.normalize_name(input.name),
            input.claim,
            ended_ok=True,
        )
        src = turn.src
        answer = KnowledgeSourceWorkerCommitOutput(status="ok", source_id=src.source_id)
        detail = turn.detail
        state = schedule.turn_state(detail)
        turn_id = _turn_id(src.version, turn.holder)
        now = utc_now()
        interval = source_ops.assigned_interval(turn.config, access=src.access)
        if turn.claimed_at is None:
            # The turn's last commit landed and this is its retry: the release is too,
            # and the answer names the next turn as the first one did. A turn that ended
            # revoked keeps its lease: the commit that ended it may still retire the
            # copies under it, and releases it when it is done.
            kept = state.status == schedule.REVOKED and state.decided_version == src.version
            await _turn_ended(turn, detail, answer, interval=interval, now=now, keep_lease=kept)
            return turn, answer
        if state.turn == turn_id and input.seq <= state.turn_seq:
            return turn, answer  # a replay: an older commit moves nothing back
        if state.status == schedule.REVOKED and state.decided_version == src.version:
            raise _lost()  # no commit clears `revoked`: only a new row version does
        if revision := _revision_digest(turn):
            await _revision_commit(turn, input, revision, answer, now=now, interval=interval)
            return turn, answer
        full_interval = source_ops.assigned_full_interval(src)
        full = schedule.claimed_full(
            state,
            version=src.version,
            full_interval=full_interval,
            claimed_at=turn.claimed_at,
            periodic=source_push_turns.periodic(turn.config),
        )
        same_turn = state.turn == turn_id
        _refuse_absence_cut(
            turn, input, full=full, absent_before=state.absent_seen if same_turn else 0
        )
        # Before anything is written: a card a later build wrote refuses the commit. A
        # revoked one stores no evidence, so no mail read keeps its copies served.
        mail_state = {} if revoked else await _mailboxes_reported(src, detail, input)
        whole = _whole_listing(turn, input, full=full)
        # Whether every copy the listing did not name was judged: a listing whose
        # absence check did not run, as one resumed from a checkpoint, judged none.
        checked = whole and input.absence_checked
        absent = await _absent_share(
            turn,
            input,
            before=state.absent_seen if same_turn else 0,
            measured=(state.absent_held, state.copies),
            accepted=schedule.accepts_absent(state, turn.claimed_at),
        )
        answer.absent_held = absent.held
        # Before the checkpoint: a commit never moves the cursor past a removal it did
        # not apply.
        observed, answer.retired = await _retire_observed(
            turn, input, absent_held=absent.held > 0, revoked=revoked
        )
        qualified, probe = await _canary_probed(turn, input, turn.config.profile_digest)
        # What the source's readers are shown as removed: the turn's total so far.
        retired = (state.retired if same_turn else 0) + answer.retired
        held = await _queue_revoked(turn) if revoked else 0
        # Only a turn's last commit says it kept its cursor, so a turn counts once.
        after = schedule.cursor_noted(
            _profile_read(detail, input, full=full, claimed_at=turn.claimed_at),
            kept=_same_registration(state, src.version) and input.checkpoint == state.checkpoint,
            held=input.done and input.held,
        )
        if input.done:
            after = schedule.ended(
                after,
                version=src.version,
                listing=input.listing,
                error=input.error,
                interval=interval,
                full_interval=full_interval,
                claimed_at=turn.claimed_at,
                now=now,
                absence_cut=input.absence_cut,
                # A `selected` source's listing names each document it holds.
                absence_checked=checked or turn.config.selection != "listed",
                absent_held=absent.held > 0,
                disabled_action=observations.clean_text(input.disabled_action)
                or domain.DISABLED_ACTION,
                periodic=source_push_turns.periodic(turn.config),
                held=input.held,
            )
        # A document reported gone, denied or absent is no longer one a suite holds.
        after = holds.observed(
            after, [copy_uri(src, seen.document_id) for seen in input.observations]
        )
        after.update(
            checkpoint=input.checkpoint,
            turn=turn_id,
            turn_seq=input.seq,
            turn_done=input.done,
            counts=input.counts.model_dump(),
            failed_reasons=input.failed_reasons,
            dropped_elements=input.dropped_elements,
            # With revoked access every copy the source holds goes: the entry is queued.
            retired=retired + held,
            # A listing whose absence check did not run to its end clears no held count,
            # unless its reader retires nothing by absence.
            **_absent_state(
                absent, turn_id, clears=input.done and (checked or not input.absence_retires)
            ),
            **report,
            **_contract_report(input, turn.config.profile_digest, now),
            **mail_state,
            **_unread(src, input, full=full, turn_id=turn_id),
        )
        recorded = _turn_progress(
            turn, after, state, input, full=full, same_turn=same_turn, held=absent.held, now=now
        )
        after, answer.qualification = _record_qualification(
            turn,
            input,
            after,
            now=now,
            claimed_at=turn.claimed_at,
            qualified=qualified,
            probe=probe,
        )
        after = _api_version_noted(after, input, turn.config.profile_digest, now)
        await store.write_state(
            src.org,
            src.namespace,
            src.name,
            source_id=src.source_id,
            state_value=turn.stored.get("state_value", ""),
            detail=after,
        )
        await _probe_retired(turn, qualified)
        _count_qualification(
            src, after, answer.qualification, before=detail, digest=turn.config.profile_digest
        )
        _counted(after, state.counts if same_turn else {}, turn_id=turn_id)
        if input.done:
            _verified(src)
            await _turn_ended(turn, after, answer, interval=interval, now=now, keep_lease=revoked)
    answer.retired += await _past_lease(
        turn, input, recorded, held=held, revoked=revoked, whole=whole, observed=observed
    )
    return turn, answer


def _revision_digest(turn: Turn) -> str:
    """The digest of the revision of the spec the turn's claim bound it to; '' for a turn
    of the assigned spec."""
    held = turn.detail.get(conformance.REVISION_TURN_KEY)
    if not isinstance(held, Mapping) or held.get("holder") != turn.holder:
        return ""
    digest = held.get("digest")
    return digest if isinstance(digest, str) else ""


def _sent_pattern(turn: Turn, input: KnowledgeSourceWorkerCommitInput) -> str | None:
    """The link pattern the commit sent, None for none; one that breaks a rule of the
    template is logged and taken as none, so it resolves no link."""
    pattern = input.link_pattern
    if pattern and (rule := check_link_pattern(pattern)) is not None:
        src = turn.src
        log.warning(
            "source link pattern refused org=%s namespace=%s source=%s rule=%s",
            log_value(src.org),
            log_value(src.namespace),
            log_value(src.name),
            rule,
        )
        return ""
    return pattern


async def _revision_commit(
    turn: Turn,
    input: KnowledgeSourceWorkerCommitInput,
    digest: str,
    answer: KnowledgeSourceWorkerCommitOutput,
    *,
    now: datetime,
    interval: int,
) -> None:
    """Record the commit `input` of a turn bound to the revision `digest`: the turn's
    progress, and on its last commit the report, the declared contract and the link
    pattern the revision sent (`conformance.revision_recorded`), the access probe judged
    and retired as on any qualification turn, and the turn ended. Nothing the revision's
    reader sent is the assigned spec's, so every other key of the sync state stays as
    the claim found it: the schedule, the cursor and the counts, which the source's next
    turn starts from under the assigned spec, due at once while the request it was asked
    with waits. The counts still name the turn that wrote them
    (`source_passes.COUNTS_TURN`), so the source's progress never takes them for this
    turn's, and the turn, which stores no document but its access probe, leaves no pass
    record."""
    assert turn.claimed_at is not None  # a turn already ended answered its retry
    qualified, probe = await _canary_probed(turn, input, digest)
    after: dict[str, Any] = {
        **turn.detail,
        "turn": _turn_id(turn.src.version, turn.holder),
        "turn_seq": input.seq,
        "turn_done": input.done,
    }
    if input.done:
        after, status = conformance.revision_recorded(
            after,
            input.qualification,
            digest=digest,
            contract=input.revision_contract,
            pattern=_sent_pattern(turn, input),
            check=input.link_pattern_check,
            now=now,
            claimed_at=turn.claimed_at,
            probe=probe,
        )
        after.pop(conformance.REVISION_TURN_KEY, None)
        after.pop(conformance.TURN_KEY, None)
        if _canary_id(qualified):
            after[conformance.TURN_KEY] = {"canary": qualified["canary"]}
        if status:
            answer.qualification = status
            log.info(
                "source qualification: source=%s/%s status=%s",
                turn.src.namespace,
                turn.src.name,
                status,
            )
    elif input.qualification is not None:
        answer.qualification = "not_last_commit"
    src = turn.src
    await store.write_state(
        src.org,
        src.namespace,
        src.name,
        source_id=src.source_id,
        state_value=turn.stored.get("state_value", ""),
        detail=after,
    )
    await _probe_retired(turn, qualified)
    if input.done:
        await _turn_ended(turn, after, answer, interval=interval, now=now)


async def _canary_probed(
    turn: Turn, input: KnowledgeSourceWorkerCommitInput, digest: str
) -> tuple[Mapping[str, Any], WordResult | None]:
    """The access probe the turn's claim recorded, read on its last commit (`{}` for any
    other commit, and for a turn whose claim recorded none), and the leak probe of it,
    run when the report that commit carries, of the `digest` the turn qualifies (the
    assigned one, or a revision's), passes `document_permissions`: failed `not_put` when
    the worker did not store it. No probe for a report that does not pass the word, nor
    for another digest's, which is not stored. The copy is retired once the commit's
    state write lands (`_probe_retired`).
    It runs under the commit's sources lease, which every source write of the namespace
    waits for: three read plans and their checks, once a day for each mirrored source,
    so the probe's outcome lands in the same state write as the report it judges."""
    qualified = _claimed_qualification(turn.detail, turn.holder) if input.done else {}
    document_id = _canary_id(qualified)
    report = input.qualification
    if (
        not document_id
        or report is None
        or report.spec_digest != digest
        or not conformance.proves_permissions(report)
    ):
        return qualified, None
    if not input.canary_put:
        return qualified, leak_probe.failed("not_put")
    uri = copy_uri(turn.src, document_id)
    return qualified, await leak_probe.probe(turn.src, uri, qualified["canary"])


async def _probe_retired(turn: Turn, qualified: Mapping[str, Any]) -> None:
    """Retire the access probe the turn's claim recorded (`qualified`) once the state
    write of the last commit that judged it landed, through the steps that retire an
    observed copy: a last commit that failed before that write is sent again, and its
    probe reads the same copy. That write keeps the copy named, so a retirement that
    fails, or that unread holds keep back, leaves it, whose list admits no reader, to the
    source's next claim."""
    document_id = _canary_id(qualified)
    if not document_id:
        return
    try:
        await _retire_uris(turn, [copy_uri(turn.src, document_id)])
    except Exception as e:  # noqa: BLE001 — the commit landed; a probe left behind admits no reader
        log.warning(
            "knowledge.source.worker: retiring the access probe failed: %s", type(e).__name__
        )


def _record_qualification(
    turn: Turn,
    input: KnowledgeSourceWorkerCommitInput,
    after: dict[str, Any],
    *,
    now: datetime,
    claimed_at: datetime,
    qualified: Mapping[str, Any],
    probe: WordResult | None,
) -> tuple[dict[str, Any], conformance.Status | Literal[""]]:
    """`after` with the qualification report and the declared contract the commit of the
    turn claimed at `claimed_at` carries recorded for the assigned digest, the report's
    `document_permissions` pass the leak `probe`'s outcome; and what became of the
    report ('' for none). The turn's last commit ends its record of the access probe
    (`qualified`), counted as a turn with no report when it carries none, and keeps the
    probe's copy named for the source's next claim to retire and drop: the retirement
    after this write may fail or never run."""
    digest = turn.config.profile_digest
    status: conformance.Status | Literal[""] = ""
    if input.qualification is not None:
        reason = _qualify_reason(turn.detail, digest, claimed_at, qualified) if input.done else ""
        after, status = conformance.recorded(
            after,
            input.qualification,
            profile_digest=digest,
            done=input.done,
            now=now,
            claimed_at=claimed_at,
            probe=probe,
            check=input.link_pattern_check,
            reason=reason,
            mirrored=turn.src.access == MIRRORED_ACCESS,
        )
    after = conformance.contract_recorded(
        after, input.contract, profile_digest=digest, done=input.done
    )
    after = conformance.pattern_recorded(
        after, _sent_pattern(turn, input), profile_digest=digest, done=input.done
    )
    if _canary_id(qualified):
        after[conformance.TURN_KEY] = {"canary": qualified["canary"]}
        if input.qualification is None:
            after = conformance.unreported(after, digest)
    return after, status


def _qualify_reason(
    detail: Mapping[str, Any], digest: str, claimed_at: datetime, qualified: Mapping[str, Any]
) -> str:
    """Why the turn claimed at `claimed_at` qualified: the reason its claim recorded with
    the access probe; otherwise `qualify_due` run again at the claim time on the current
    state, which only a last commit changes, except for a request. A request made during
    the turn replaces the one it ran, so such a turn may record another reason or none."""
    reason = qualified.get("reason")
    if isinstance(reason, str) and reason:
        return reason
    return conformance.qualify_due(detail, digest, now=claimed_at) or ""


def _api_version_noted(
    detail: dict[str, Any], input: KnowledgeSourceWorkerCommitInput, digest: str, now: datetime
) -> dict[str, Any]:
    """The sync state `detail` once the turn's last commit `input` noted the upstream API
    version the turn met: held against the version the stored report of the assigned
    `digest` names when the turn ended `api_version_changed`
    (`schedule.api_version_noted`), dropped otherwise. Any other commit leaves `detail`
    as it is."""
    if not input.done:
        return detail
    if input.error != "api_version_changed":
        return schedule.api_version_dropped(detail)
    return schedule.api_version_noted(
        detail,
        profile_digest=digest,
        approved=conformance.approved_api_version(detail, digest),
        reported=input.observed_api_version,
        now=now,
    )


async def _mailboxes_reported(
    src: KnowledgeSource, detail: Mapping[str, Any], input: KnowledgeSourceWorkerCommitInput
) -> dict[str, Any]:
    """The sync state's mailbox entries of a mail source, decided on the evidence a turn's
    last commit reports (`mail_guard.reported`); {} for another commit or source. A card
    a later build wrote answers 503 `rollout_incomplete`, so `_commit` reads it before
    any write: the refused commit leaves the turn, its lease and its copies as they
    were."""
    if not input.done or input.mailbox_evidence is None:
        return {}
    entries = await mail_guard.reported(src, detail, input.mailbox_evidence)
    return {} if entries is None else {mail_guard.STATE_KEY: entries}


def _unread(
    src: KnowledgeSource,
    input: KnowledgeSourceWorkerCommitInput,
    *,
    full: bool,
    turn_id: str,
) -> dict[str, Any]:
    """The sync state's record of what the turn `turn_id`'s listing did not read, from
    the counts its last commit carried, when that commit ends a complete full listing;
    else nothing, and the last record stays."""
    if not (input.done and full and input.listing == "complete" and not input.error):
        return {}
    counts = input.counts
    unread = {
        "too_large": counts.too_large,
        "over_cap": counts.over_cap,
        "over_budget": counts.over_budget,
        "acl_stale": counts.acl_stale,
    }
    return {SUMMARY_KEY: source_unread.counted(src, listing_id=turn_id, counts=unread).stored()}


def _counted(after: dict[str, Any], before: dict[str, int], *, turn_id: str) -> None:
    """Count what the commit of the turn `turn_id` wrote in its sync state `after`: what
    its field profile did since `before` (`_count_field_profile`), and the record of what
    its listing did not read when the commit made it, so a write that fails counts
    nothing."""
    _count_field_profile(after["counts"], before)
    summary = Summary.of(after.get(SUMMARY_KEY))
    if summary is not None and summary.listing_id == turn_id:
        source_unread.recorded(summary)


def _turn_progress(
    turn: Turn,
    after: dict[str, Any],
    state: schedule.TurnState,
    input: KnowledgeSourceWorkerCommitInput,
    *,
    full: bool,
    same_turn: bool,
    held: int,
    now: datetime,
) -> list[passes.PassRecord]:
    """What the commit `input` of `turn` adds at `now` to the progress the sync state
    `after` keeps: that its `counts` are the turn's, when the turn was claimed, the
    estimate its listing sent (kept within the turn), and with `done` the turn's counts
    folded into the source's listing (`source_passes.fold`). A turn whose claim handed out
    no checkpoint lists from the start, and so does a `full` one while no listing runs:
    its first commit begins the listing its counts go to, in place of the one the last
    turn left. Any other turn where no listing runs lists what changed since, which leaves
    the listing that ended as it is, and a source no listing was kept for without one.
    The records of the pass a last commit ended (`_ended_pass`), from the state `state`
    the commit read, `held` while the share guard holds copies; [] before the last
    commit."""
    after[passes.COUNTS_TURN] = after["turn"]
    after[passes.TURN_STARTED] = _second(turn.claimed_at or now)
    if not same_turn and (
        not _resumed_at(state, turn.src.version) or (full and not _listing_runs(after))
    ):
        after[passes.LISTING] = passes.ListingProgress(after[passes.TURN_STARTED]).stored()
    if input.total_estimate is not None:
        after[passes.TURN_ESTIMATE] = input.total_estimate
    elif not same_turn:
        after.pop(passes.TURN_ESTIMATE, None)
    if not input.done:
        return []
    complete = input.listing == "complete" and not input.error
    if (counted := passes.turn_counts(after)) is not None:
        listing = passes.fold(
            passes.ListingProgress.of(after), counted, now=_second(now), complete=complete
        )
        if listing is not None:
            after[passes.LISTING] = listing.stored()
    return _ended_pass(
        turn.src,
        turn.home,
        turn.claimed_at or now,
        after,
        state,
        full=full,
        status=passes.status_of_worker(input.error, input.listing, held),
        complete=complete,
        trigger="qualify" if input.qualification is not None else None,
        now=now,
    )


def _second(at: datetime) -> str:
    return at.replace(microsecond=0).isoformat()


def _listing_runs(detail: Mapping[str, Any]) -> bool:
    """Whether the sync state `detail` keeps a listing that has not ended."""
    listing = passes.ListingProgress.of(detail)
    return listing is not None and not listing.ended_at


def _ended_pass(
    src: KnowledgeSource,
    home: str,
    claimed_at: datetime,
    after: Mapping[str, Any],
    state: schedule.TurnState,
    *,
    full: bool,
    status: passes.Status,
    complete: bool,
    trigger: passes.Trigger | None,
    now: datetime,
) -> list[passes.PassRecord]:
    """The records of the pass of `src` claimed at `claimed_at` whose copies live at
    `home` (`Turn.home`), ended at `now` with the sync state `after`, its listing's
    estimate among it, from the state `state` it read: started by the request it claimed
    with, the full one when that asked for it, else by the schedule, unless `trigger`
    says. A mirrored source's records are placed as `source_passes.copy_records` says."""
    listing = passes.ListingProgress.of(after)
    if trigger is None:
        trigger = "schedule"
        if schedule.own_request(state, claimed_at):
            trigger = "full" if state.request_full else "request"
    counts = after.get("counts")
    retired = after.get("retired")
    record = passes.PassRecord(
        org=src.org,
        namespace=src.namespace,
        source_id=src.source_id,
        home_namespace=src.namespace,
        source_name=src.name,
        pass_id=str(after.get("turn") or ""),
        actor=writer_actor(domain.SYNC_WORKER_ACTOR),
        engine=passes.engine_of(src),
        trigger=trigger,
        full=full,
        complete=complete,
        status=status,
        started_at=claimed_at,
        ended_at=now,
        total_estimate=listing.total_estimate if listing is not None else None,
        **passes.worker_counts(
            counts if isinstance(counts, dict) else {},
            retired if isinstance(retired, int) else 0,
        ),
    )
    return passes.copy_records(record, mirrored=src.access == MIRRORED_ACCESS, mirror=home)


def _profile_read(
    detail: dict[str, Any],
    input: KnowledgeSourceWorkerCommitInput,
    *,
    full: bool,
    claimed_at: datetime,
) -> dict[str, Any]:
    """The sync state `detail` once the commit `input`, of a turn claimed at
    `claimed_at` and `full` when it lists everything, named its reader's field profile
    (`schedule.fields_read`) and carried the turn's counts so far
    (`schedule.profile_noted`)."""
    after = schedule.fields_read(detail, input.fields_digest, claimed_at=claimed_at)
    counts = input.counts.model_dump()
    return schedule.profile_noted(after, counts, full=full, claimed_at=claimed_at)


def _count_field_profile(counts: dict[str, int], before: dict[str, int]) -> None:
    """Count what the turn's field profile did since its last commit that landed, from
    the turn's totals so far `counts` and those it stored `before`."""

    def since(name: str) -> int:
        return max(0, counts[name] - before.get(name, 0))

    metrics.record_source_fields(
        dropped=since("fields_dropped"),
        redactions={form: since(f"redactions_{form}") for form in ("domain", "mask", "drop")},
        refused=since("profile_refused"),
    )


def _count_qualification(
    src: KnowledgeSource,
    after: Mapping[str, Any],
    status: conformance.Status | Literal[""],
    *,
    before: Mapping[str, Any],
    digest: str,
) -> None:
    """Count and log the results of the report `after` stores, a held
    `document_permissions` pass as failed, and a change of its `requalify` from `before`'s:
    words and codes, never a value. Nothing unless the commit's `status` says stored."""
    if status != "stored":
        return
    stored = after[conformance.REPORT_KEY]
    conformance.log_requalify(
        src,
        before=conformance.requalify_of(before, digest),
        after=conformance.requalify_of(after, digest),
    )
    outcomes = [result["outcome"] for result in stored["results"]]
    for result in stored["results"]:
        metrics.record_source_qualification(stored["stage"], result["word"], result["outcome"])
    proven, failed = outcomes.count("proven"), outcomes.count("failed")
    log.info(
        "source qualification: source=%s/%s status=stored proven=%d failed=%d",
        src.namespace,
        src.name,
        proven,
        failed,
    )


async def _past_lease(
    turn: Turn,
    input: KnowledgeSourceWorkerCommitInput,
    recorded: Sequence[passes.PassRecord],
    *,
    held: int,
    revoked: bool,
    whole: bool,
    observed: Sequence[str],
) -> int:
    """What a commit does outside the sources lease, which every write of the namespace's
    sources waits for: the records of the pass its last commit ended (`recorded`), first,
    so a retirement that fails loses none; a revoked turn's retirement, `observed` among
    it, whose entry is queued and state written, so the retirement worker finishes
    whatever this request's bound leaves; and after the last commit of a whole listing,
    the fields of the copies it left, read beside the request
    (`catalog_probe.record_fields`). The copies it retired."""
    await source_passes.record(recorded)
    retired = await _retire_revoked(turn, held, observed) if revoked else 0
    if input.done and whole:
        catalog_probe.record_fields(turn.src, read=input.counts.listed)
    return retired


def _retirement(turn: Turn, reason: str) -> retirement_queue.Retirement:
    """The retirement of the turn's copies at its home. A mirrored source whose namespace
    has no mirror holds no copy: its entry names the namespace, which holds none of its
    copies, and clears by age."""
    src = turn.src
    return retirement_queue.Retirement(
        src.org,
        src.namespace,
        src.name,
        src.source_id,
        src.kind,
        turn.home or src.namespace,
        reason=reason,
    )


def _whole_listing(turn: Turn, input: KnowledgeSourceWorkerCommitInput, *, full: bool) -> bool:
    """Whether the commit's listing is evidence about every copy of the source: a full,
    complete listing of a `listed` source, without an error, that names at least one
    document, and whose absence check the turn's time did not cut (`absence_cut`). A
    commit that carries an `absent` observation without such a listing is refused
    whole."""
    refusal = _listing_refusal(turn, input, full=full)
    if refusal and any(seen.kind == observations.ABSENT for seen in input.observations):
        raise ValidationError(refusal)
    return not refusal and not input.absence_cut


def _listing_refusal(turn: Turn, input: KnowledgeSourceWorkerCommitInput, *, full: bool) -> str:
    """Why the commit's listing can be no evidence that a copy is `absent`, '' when it
    can be."""
    return observations.absent_refusal(
        [observations.ABSENT],
        full=full,
        selection=turn.config.selection,
        listing=input.listing,
        error=input.error,
        listed=input.counts.listed,
    )


def _refuse_absence_cut(
    turn: Turn, input: KnowledgeSourceWorkerCommitInput, *, full: bool, absent_before: int
) -> None:
    """Refuse a commit whose `absence_cut` cannot hold, before anything is written. The
    flag says that the turn's time cut the absence check of a listing that can be
    evidence of absence (`_listing_refusal`), before the check reported any copy: so it
    comes only on such a listing's `done` commit, of a turn whose commits carried no
    `absent` observation (`absent_before` counts those of its earlier commits)."""
    if not input.absence_cut:
        return
    if not input.done or _listing_refusal(turn, input, full=full):
        raise ValidationError(
            "absence_cut: only with `done`, where an `absent` observation is accepted"
        )
    if absent_before or any(seen.kind == observations.ABSENT for seen in input.observations):
        raise ValidationError("absence_cut: not from a turn that reported a copy `absent`")


class _Absent(NamedTuple):
    """What the share guard makes of a commit's `absent` observations."""

    # `absent` observations the turn's commits carried so far, this commit's included.
    seen: int
    # The turn's absent total while its `absent` observations are held; 0 when they
    # are applied.
    held: int
    # The copies the share was measured against; None for a commit that carries no
    # `absent` observation, which measures nothing.
    copies: int | None


async def _absent_share(
    turn: Turn,
    input: KnowledgeSourceWorkerCommitInput,
    *,
    before: int,
    measured: tuple[int, int],
    accepted: bool,
) -> _Absent:
    """Whether the commit's `absent` observations are held. `before` is how many the
    turn's earlier commits carried, and `measured` what the last of those left: the
    held total and the copies it was measured against. The turn's absent total is what
    the engine declares (`counts.absent`), or the `absent` observations its commits
    carried so far when that is more: an engine that declares none is held from the
    commit that takes it over the share. The share is of the copies the source held
    before the turn's first `absent` observation, counted once a turn and without the
    turn's access probe, so every commit of a turn is measured against the same source.
    A turn that started with an acceptance (`accepted`) is never held. Nothing is
    written here."""
    carried = sum(seen.kind == observations.ABSENT for seen in input.observations)
    held_before, copies = measured
    if not carried:
        # A later commit of a turn that holds answers the held total again.
        return _Absent(before, held_before if before else 0, None)
    if not before:
        src = turn.src
        with sequential_reads():  # the turn's own uploads are counted
            copies = (
                await store.count_assigned_copies(
                    src.org, turn.home, src.source_id, besides=probe_uri(turn)
                )
                if turn.home
                else 0
            )
    seen = before + carried
    total = max(input.counts.absent, seen)
    held = not accepted and observations.absent_over_share(
        total, copies=copies, share_max=float(settings.knowledge_source_absent_share_max)
    )
    return _Absent(seen, total if held else 0, copies)


def _absent_state(absent: _Absent, turn_id: str, *, clears: bool) -> dict[str, Any]:
    """The state keys a commit of turn `turn_id` writes for the share guard. `clears`
    says the commit ends a turn whose listing is evidence about every copy
    (`_whole_listing`) and whose absence check ran to its end (`absence_checked`), or
    whose reader retires no copy by absence (`absence_retires`), as a table that marks
    each row it removes: no listing of that reader reports a held copy again. Any other
    listing, one that could not report a copy absent, an empty one or one resumed from
    a checkpoint included, clears no held count."""
    # The turn the count is of: a commit a build without the guard recorded leaves the
    # count of an earlier turn, which this turn does not read.
    keys: dict[str, Any] = {"absent_seen": absent.seen, "absent_turn": turn_id}
    if absent.copies is not None:
        keys.update(absent_held=absent.held, copies=absent.copies)
    elif clears and not absent.seen:
        # A turn that reported no copy absent and leaves nothing to hold.
        keys.update(absent_held=0, copies=0)
    return keys


async def _retire_observed(
    turn: Turn, input: KnowledgeSourceWorkerCommitInput, *, absent_held: bool, revoked: bool
) -> tuple[list[str], int]:
    """The addresses of the copies `input.observations` report the upstream no longer
    serves, less the `absent` ones with `absent_held` (over the share nothing a listing
    lacks is retired), and how many of them the commit retired before its checkpoint
    (`_retire_uris`): a retirement that fails, or that unread holds keep back, refuses
    the commit. A `revoked` last commit retires none here: they go past the lease with
    every other copy (`_retire_revoked`), so unread holds do not refuse it. Either way
    their open media jobs are asked to stop (`_cancel_media_jobs`)."""
    observed = [
        copy_uri(turn.src, seen.document_id)
        for seen in input.observations
        if not (absent_held and seen.kind == observations.ABSENT)
    ]
    retired = 0 if revoked else await _retire_uris(turn, observed)
    await _cancel_media_jobs(turn, observed)
    return observed, retired


async def _cancel_media_jobs(turn: Turn, uris: Sequence[str]) -> None:
    """Ask each open media job at the addresses `uris` to stop, as `knowledge.ingest.cancel`
    asks: the document is gone upstream, so its transcript is neither paid for nor
    written. One count when the source has no open media job; else one read of them all."""
    src = turn.src
    if not uris or not turn.home:
        return
    if not await ingest_jobs.open_media_items(src.org, turn.home, src.source_id):
        return
    job_uris = [media.job_uri(src.source_id, uri) for uri in uris]
    await cancel_jobs(src.org, turn.home, await ingest_jobs.open_at(src.org, turn.home, job_uris))


async def cancel_jobs(org: str, home: str, jobs: Sequence[Mapping[str, Any]]) -> None:
    """Ask each of the open media `jobs` in `home` to stop, as the sync worker."""
    author = writes.authorship_of(
        agent="", session_id="", source_class=None, actor=SYNC_WORKER_ACTOR
    )
    for job in jobs:
        await ingest_jobs.request_cancel(org, home, job["ingestion_id"], author)


async def _retire_uris(turn: Turn, uris: Sequence[str]) -> int:
    """Retire the turn's copies at the addresses `uris` under the turn's lease, proved
    again first: the copies past the source's retention that no hold keeps through the
    retention funnel (`_retire_past_retention`), the rest by one bulk delete, a held one
    kept with a deferral the release leg retires. An address the source holds no copy at
    is ignored. How many were retired. HoldsUnreadableError when the holds cannot be
    read, or a hold placed since the read refuses the delete, after any copy the
    retention funnel removed: such a copy has no queue entry, so the caller does not go
    past it, and the next call retires it or defers it under that hold."""
    if not uris or not turn.home:
        return 0
    src = turn.src
    item = _retirement(turn, _REPORTED)
    held = await source_retirements.copies_at(item, list(uris))
    if not held:
        return 0
    await _still_current(turn)
    if reported := await _retire_past_retention(turn, held):
        decided = source_retirements.decided_of(item, src)
        if not await source_retirements.retire_listed(
            item, reported, decided=decided, records=source_retirements.Deferrals.of(item, decided)
        ):
            raise HoldsUnreadableError(unreadable_message("retire"))
    return len(held)


async def _retire_past_retention(turn: Turn, uris: list[str]) -> list[str]:
    """Retire the copies at `uris` whose item time is past the source's retention, and
    that no legal hold keeps, through the retention funnel, for good, as the governance
    pass would; answer the others, left to the caller's retirement. A held copy is
    answered too, and that retirement keeps it until the hold is released, then retires
    it whatever the retention says then: the reported path's deferral, since the upstream
    reported it gone, or a revoked commit's queue entry. Every copy is answered when the
    source takes no retention, or its controls, the copies' heads or the holds cannot be
    read. The controls are read here, not from the turn's cache: a retention cleared or
    lengthened is in force at once."""
    src = turn.src
    if not domain.retention_governed(src):
        return uris
    try:
        controls = await source_controls.controls_of(src)
        if (cut := controls.cutoff(utc_now())) is None:
            return uris
        heads = await document_state.head_facts(src.org, turn.home, uris)
        expired = {
            uri: head
            for uri, head in heads.items()
            if not head.deleted
            and (at := lineage.item_time_of(head.metadata)) is not None
            and at < cut
            and controls.in_scope(src.kind, lineage.item_type_of(head.metadata))
        }
        if not expired:
            return uris
        hold_set = await legal_holds.held_set(src.org, turn.home)
        past = {
            uri
            for uri, head in expired.items()
            if not hold_set.covers(source_names_of(head.tags), uri)
        }
        if not past:
            return uris
    except Exception as e:  # noqa: BLE001 — an unread state leaves every copy to the caller's retirement
        log.warning(
            "source %s: retention unread, copies left to the caller's retirement: %s",
            src.source_id,
            e,
        )
        return uris
    out = await document_removals.privacy_remove(
        src.org,
        turn.home,
        sorted(past),
        cause="retention",
        source=src,
        pass_id=new_pass_id(),
        actor=SYNC_WORKER_ACTOR,
        held=hold_set,
        decided=document_removals.decided_for(src, "retention"),
    )
    metrics.record_governance_removals(
        kind=src.kind, cause="retention", removed=len(out.removed), deferred=len(out.deferred)
    )
    return [uri for uri in uris if uri not in past]


async def _queue_revoked(turn: Turn) -> int:
    """Queue the retirement of the copies of a source whose access was revoked, and for a
    rolling source their purge, and answer how many it holds. Queued before the state
    says `revoked` and before the copies go, so whatever the commit leaves, and an upload
    still in flight, is the retirement worker's. The turn is proved again first: a lost
    claim queues nothing.
    The caller holds the sources lease."""
    src = turn.src
    await _still_current(turn)
    await source_ops._queue_retirement(src, reason=retirement_queue.REVOKED)
    # A rolling source's copies are purged for good within the bound, the retirement
    # below hiding them first.
    await revocation_purge.queue(src, cause="access_revoked", learned_at=utc_now())
    if not turn.home:
        return 0
    return await source_retirements.copies_left(_retirement(turn, retirement_queue.REVOKED))


async def _retire_revoked(turn: Turn, before: int, observed: Sequence[str]) -> int:
    """Retire the source's copies, `before` of them when the entry was queued, for at
    most REVOKED_RETIRE_SECONDS under the turn's own lease, then give that lease back
    for the retirement worker, to the end even when the request is cancelled. How many
    went. First the copies at `observed`, which the commit reported gone, go through the
    retention funnel for good when they are past the source's retention and no hold
    keeps them (`_retire_past_retention`), as on any other commit, since the revocation
    retires a copy restorably; controls, heads or holds that cannot be read leave them
    to the revocation. A page or a count that fails is no error: the commit is recorded,
    the entry is queued and the retirement worker finishes."""
    src = turn.src
    note_budget_shape("revoked")  # the request retires copies before it answers
    item = _retirement(turn, retirement_queue.REVOKED)
    left = before
    deadline = time.monotonic() + REVOKED_RETIRE_SECONDS
    try:
        try:
            if observed and (copies := await source_retirements.copies_at(item, list(observed))):
                await _retire_past_retention(turn, copies)
            await source_retirements.retire_copies(
                item,
                lambda: time.monotonic() >= deadline,
                source_retirements.decided_of(item, src),
            )
        finally:
            left = await source_retirements.copies_left(item)
    except Exception as e:  # noqa: BLE001 — the entry is queued; the worker retires the rest
        log.warning(
            "knowledge.source.worker: retiring revoked copies of source %s stopped: %s",
            src.source_id,
            type(e).__name__,
        )
    finally:
        await shielded(
            _release(domain.turn_lease_name(src.org, src.namespace, src.name), turn.holder),
            name="knowledge.source.worker.commit.release",
        )
    return max(0, before - left)


async def _still_current(turn: Turn) -> None:
    """CLAIM_LOST unless the turn's claim still holds the source's turn lease and the
    registry row still has the version the claim names; a lease store that cannot answer
    refuses (LeaseUnavailable). A row that is gone or rewritten also releases the lease,
    as `current` does: whoever retired the source (a removal, an erasure) waits for it."""
    src = turn.src
    lease_name = domain.turn_lease_name(src.org, src.namespace, src.name)
    if not await leases.held_by(lease_name, turn.holder):
        raise _lost()
    with sequential_reads():
        row = await store.get_source(src.org, src.namespace, src.name)
    if row is None or row.version != src.version:
        await _release(lease_name, turn.holder)
        raise _lost()


@contextlib.asynccontextmanager
async def commit_guard(turn: Turn) -> AsyncIterator[None]:
    """A put's guard: the turn proved again immediately before the storage writes it
    wraps. A statement already sent can still land after the lease moves; the next
    turn's `stored` lists that copy and a pending retirement retires it."""
    await _still_current(turn)
    yield


async def handle_knowledge_source_worker_stored(
    input: KnowledgeSourceWorkerStoredInput,
) -> KnowledgeSourceWorkerStoredOutput:
    if input.after and not _ADDRESS_END.fullmatch(input.after):
        raise ValidationError("after: '' or the `next` of the page before")
    turn = await current(input.org, input.namespace, domain.normalize_name(input.name), input.claim)
    answer = await _stored(turn, input)
    answer.budget = await _shared(turn, input.budget_want_rps)
    return answer


async def _stored(
    turn: Turn, input: KnowledgeSourceWorkerStoredInput
) -> KnowledgeSourceWorkerStoredOutput:
    src = turn.src
    if not turn.home:
        return KnowledgeSourceWorkerStoredOutput()  # no mirror yet: the source holds no copy
    after = stored_uri(src, assigned_prefix(src.source_id) + input.after) if input.after else ""
    with sequential_reads():  # the turn's own uploads are listed
        if input.document_ids:
            # An address is built from the turn's own source id: an id names a copy of
            # this source or nothing.
            asked = {copy_uri(src, one) for one in input.document_ids}
            rows = await store.assigned_stored_at(
                src.org, turn.home, src.source_id, [uri for uri in asked if uri > after]
            )
        else:
            rows = await store.assigned_stored(
                src.org,
                turn.home,
                src.source_id,
                after,
                input.limit + 1,  # one more says whether a page follows
            )
    answer = KnowledgeSourceWorkerStoredOutput()
    size = 0
    for row in rows[: input.limit]:
        item = KnowledgeSourceWorkerStoredItem(
            document_id=row["document_id"],
            revision=row["source_revision"],
            content_sha256=row["content_sha256"],
            searchable=row["searchable"],
            access_checked_at=row["access_checked_at"],
        )
        size += len(json.dumps(item.model_dump()).encode("utf-8")) + 1
        if answer.items and size > observations.MAX_STORED_PAGE_BYTES:
            break
        answer.items.append(item)
        answer.next = copy_end(src, str(row["source_uri"]))
    if len(answer.items) == len(rows):
        answer.next = ""  # this page ends the source
    return answer


async def excluded(turn: Turn, uri: str) -> bool:
    """Whether the source's exclusion list keeps the document at `uri` out
    (`excluded_addresses`)."""
    return uri in await excluded_addresses(turn)


async def excluded_addresses(turn: Turn) -> frozenset[str]:
    """The addresses in the namespace of the documents the source's exclusion list keeps
    out. A list that cannot be read ends the turn (CLAIM_LOST, its lease given back): it
    is never read as empty, and the source starts no turn until the list is written
    again."""
    src = turn.src
    try:
        return frozenset(entry.source_uri for entry in await source_exclusions.held(src))
    except exclusions.ExclusionsUnreadable:
        await _release(domain.turn_lease_name(src.org, src.namespace, src.name), turn.holder)
        raise _lost() from None


class KeepOut(NamedTuple):
    """A person erasure's keep-out read for one version of a document (`keep_out`):
    whether it holds the version, which is then not written, and the entries of the
    namespace that erased the document whole, which the pages a write of a version it does
    not hold quotes are read against (`write_copy`)."""

    held: bool
    erased: suppression.Suppressor


async def keep_out(turn: Turn, address: str, uri: str, title: str, text: str) -> KeepOut:
    """A person erasure's keep-out applied to this version of the document at the
    namespace address `address`, from the entries of the turn's namespace that erased the
    document whole (`suppression.erased_whole_at`). One of them holds the version when its
    title or text writes one of the person's forms (`Suppressor.kept_out_by`): its copy at
    `uri`, in the turn's home, is then retired under the turn, as a reported one is, a
    legal hold keeping it with a deferral. The entries are the namespace's, which an
    erasure writes, under the address the document has in the namespace, as an exclusion
    names it: a mirrored source's copy is kept out where the same document of the
    namespace was erased. A keep-out list that cannot be read ends the turn (CLAIM_LOST,
    its lease given back), as an unreadable exclusion list does: nothing is stored that
    could bring the person's words back."""
    src = turn.src
    try:
        erased = await suppression.erased_whole_at(src.org, src.namespace, address)
    except suppression.SuppressionUnreadable:
        await _release(domain.turn_lease_name(src.org, src.namespace, src.name), turn.holder)
        raise _lost() from None
    held = await erased.kept_out_by(address, title, text) is not None
    if held:
        await _retire_kept_out(turn, [uri])
    return KeepOut(held, erased)


async def kept_out_among(
    turn: Turn, versions: Sequence[tuple[str, str, str, str]]
) -> tuple[set[str], suppression.Suppressor]:
    """`keep_out` for several uploads of one batch, each an (address, copy address,
    title, text): the copy addresses of those a person erasure's keep-out holds, their
    copies retired under the turn by one retirement, and the entries that erased one of
    the addresses whole, from one read (`suppression.erased_whole`), which the pages the
    batch quotes are then read against (`ingest_lane._unfurled`). A keep-out list that
    cannot be read ends the turn, as there."""
    src = turn.src
    try:
        erased = await suppression.erased_whole(
            src.org, src.namespace, [address for address, _, _, _ in versions]
        )
    except suppression.SuppressionUnreadable:
        await _release(domain.turn_lease_name(src.org, src.namespace, src.name), turn.holder)
        raise _lost() from None
    kept = [
        uri
        for address, uri, title, text in versions
        if await erased.kept_out_by(address, title, text) is not None
    ]
    if kept:
        await _retire_kept_out(turn, kept)
    return set(kept), erased


async def _retire_kept_out(turn: Turn, uris: list[str]) -> None:
    """Retire the source's copies at `uris`, in the turn's home, that a keep-out holds,
    under the turn, as a reported copy is, a legal hold keeping one with a deferral."""
    src = turn.src
    item = _retirement(turn, retirement_queue.KEPT_OUT)
    if held := await source_retirements.copies_at(item, uris):
        await _still_current(turn)
        decided = source_retirements.decided_of(item, src)
        await source_retirements.retire_listed(
            item, held, decided=decided, records=source_retirements.Deferrals.of(item, decided)
        )


class Upload(NamedTuple):
    """An upload's checked fields: the link and source date as its copy stores them
    ('' for none), its creation time and author as sent (`source_fields.stamped` keeps
    what of them a copy may store), its title as stored, and the declared links and facet
    values its copy keeps (`entry_links`), with how many of each it does not."""

    link: str
    date: str
    created: str
    author: str
    title: str
    links: list[entry_links.EntryLink]
    facets: dict[str, list[str]]
    links_invalid: int
    facets_invalid: int


def upload_counts(
    links_invalid: int, facets_invalid: int, derive_counts: WriteCounts | None
) -> dict[str, Any]:
    """What an answer counts of an upload: the declared links and facet values its copy
    does not keep (`Upload.links_invalid`, `.facets_invalid`), and with the counts of its
    copy's derive (`derive_counts`; None when no write derived it) what of its links and facet
    values that derive did not store: the links held back (`HELD_BACK`) or found invalid
    with `links_invalid`, those the relation registry refused, by reason, those past the
    item's cap, and the facet values its rules dropped or no rule's id names. The worker
    adds them to its turn's counts, which the source's sync block shows."""
    counts: dict[str, Any] = {"links_invalid": links_invalid, "facets_invalid": facets_invalid}
    if derive_counts is not None:
        reasons = derive_counts.reasons
        held = sum(reasons.get(reason, 0) for reason in HELD_BACK)
        counts["links_invalid"] += derive_counts.invalid + held
        counts["links_refused"] = dict(derive_counts.refused)
        counts["links_capped"] = derive_counts.capped
        counts["facets_dropped"] = derive_counts.facets_dropped + reasons.get(UNDECLARED_COUNT, 0)
    return counts


# The answers of a put, and the results of a put_batch entry, that count the declared links
# and facet values of their upload (`upload_counts`): what the copy's write answered
# (CopyStatus), or queued, for an audio or video original whose copy is derived when its
# transcript is written. `over_cap` and `over_budget` store no copy yet still count, and an
# original's `over_cap` is answered before extraction. Any other counts none: one that
# stores no copy for them, such as `too_large`, `no_extractor`, `extraction_failed` or
# `object_mismatch`; one answered before the upload is checked, such as `access_missing`;
# and one sent again, which counts them then: `failed`, `not_attempted`, `upload_required`
# and `extractor_unavailable`.
COUNTED_ANSWERS: Final = frozenset({"stored", "unchanged", "queued", "over_cap", "over_budget"})


@contextlib.contextmanager
def derive_counted(turn: Turn, derive_counts: dict[str, WriteCounts]) -> Iterator[None]:
    """Keep the counts of each copy the block's writes derive in `derive_counts`, by the
    copy's address (`item_links_write.counts_into`), and read the source's profile once for
    the turn's derives (`turn_profiles`)."""
    with (
        item_links_write.counts_into(derive_counts),
        source_profile.pass_profiles(turn_profiles(turn)),
    ):
        yield


def counted_answer(
    answer: KnowledgeSourceWorkerPutOutput,
    upload: Upload,
    derive_counts: Mapping[str, WriteCounts],
) -> KnowledgeSourceWorkerPutOutput:
    """`answer` with what it counts of the checked `upload` and of its copy's derive
    (`upload_counts`), for an answer of `COUNTED_ANSWERS` alone."""
    if answer.status not in COUNTED_ANSWERS:
        return answer
    counts = upload_counts(
        upload.links_invalid, upload.facets_invalid, derive_counts.get(answer.source_uri)
    )
    return answer.model_copy(update=counts)


def checked_upload(input: KnowledgeSourceWorkerDocument) -> Upload:
    """The checked fields of an upload, or invalid input. No message echoes a field."""
    for field in ("document_id", "revision"):
        if len(getattr(input, field).encode("utf-8", "replace")) > MAX_ITEM_ID_BYTES:
            raise ValidationError(f"{field}: at most {MAX_ITEM_ID_BYTES} bytes")
    link = ""
    if input.source_link:
        link = stored_link(input.source_link) or ""
        if not link:
            raise ValidationError("source_link: '' or an https link with a host and no user name")
    for field in ("modified_at", "created_at"):
        value = getattr(input, field)
        try:
            aware = not value or datetime.fromisoformat(value).tzinfo is not None
        except ValueError:
            aware = False
        if not aware:
            raise ValidationError(f"{field}: '' or an ISO 8601 time with an offset")
    # A time outside the range a document stores costs the copy its date, not the
    # document: the worker counts a refused put as a failed document.
    date = stored_date(input.modified_at) or ""
    if any(map(observations.reserved_tag, input.tags)):
        # The three tags that mark a copy are the server's to set.
        raise ValidationError("tags: no tag starts with `source:`, `source-id:` or `source-kind:`")
    title = observations.clean_title(input.title)
    links, links_invalid = entry_links.clean_links(input.links)
    facets, facets_invalid = entry_links.clean_facets(input.facets)
    return Upload(
        link=link,
        date=date,
        created=input.created_at,
        author=input.source_author,
        title=title,
        links=links,
        facets=facets,
        links_invalid=links_invalid,
        facets_invalid=facets_invalid,
    )


async def keeps_chunks(
    src: KnowledgeSource,
    home: str,
    guard: Callable[[], contextlib.AbstractAsyncContextManager[None]],
    uri: str,
    upload: tuple[str, str | None, list[str]],
    metadata: dict[str, Any],
    *,
    access: access_list.AccessList | None,
    item_sha256: str = "",
) -> bool:
    """Write the copy at `uri` in `home` as its document row alone when it holds the
    `upload`'s title, text and tags, character for character, and say whether it did. The
    copy's chunks hold what the upload would embed, so they stay, with their embeddings,
    and no version is retired; the row takes the upload's `metadata` and keeps the source
    date the copy holds, since its text did not change. A text that differs in spacing
    alone has the copy's hash and is not the copy's text: the upsert stores it as sent. A
    text of None stands for the copy's own, read from the same bytes as before: the row
    also keeps what its reading recorded (`READING_KEYS`). A copy that quotes pages after
    its text (`unfurl_json`) holds the upload's text before them, and the hash its
    sections record is `item_sha256`: it keeps its sections too.

    The row is written under the source's claim, over the version read there, and under
    `guard`, as the upsert's writes are. A copy another write changed since the put read
    it is left to the upsert, and so is one whose claim another write holds: the upsert
    waits for the claim. A mirrored source's row takes the upload's `access` list, which
    may differ from the copy's."""
    # not served: compares an upload with the stored text
    title, text, tags = upload
    async with source_claims.claim_source(src.org, home, uri, wait_s=0) as held:
        if not held:
            return False
        with own_write_reads():
            live = await documents_repo.get_one(src.org, home, uri)
        if live is None or live.actor != SYNC_WORKER_ACTOR or not _holds(live, upload, item_sha256):
            return False
        stored = domain.json_object(live.metadata)
        kept = {key: value for key, value in metadata.items() if key != DATE_KEY}
        if date := stored.get(DATE_KEY):
            kept[DATE_KEY] = date
        if text is None:
            kept |= {key: stored[key] for key in READING_KEYS if key in stored}
        listed: dict[str, Any] = (
            {} if access is None else {"access_json": access_list.to_json(access)}
        )
        row = documents_repo.build_document_row(
            live,
            version=documents_repo.version_past(live.version),
            metadata=json.dumps(kept, sort_keys=True),
            **listed,
        )
        # The row holds the copy's title and text, and so its hash: the read admits it.
        admission = await document_gate.admit(src.org, home, [(uri, live.content_sha256)])
        async with guard():
            try:
                await documents_repo.insert_one(row, admission=admission, over=live.version)
            except PublicationPending:  # committed; the worker publishes it
                return True
        await document_effects.after_publish(
            WriteContext.stored(
                row, route="knowledge.source.worker.put", actor=SYNC_WORKER_ACTOR, prior=live
            )
        )
    return True


def _holds(
    live: documents_repo.DocumentRow, upload: tuple[str, str | None, list[str]], item_sha256: str
) -> bool:
    """Whether the copy `live` holds the upload's title, tags and text: its whole text,
    or, for a copy that quotes pages after its text, the text before them, whose hash its
    sections record as `item_sha256`. A text of None stands for the copy's own."""
    title, text, tags = upload
    if (live.title, live.tags) != (title, tags):
        return False
    if text is None:
        return True
    sections = Sections.from_json(live.unfurl_json, live.content) if live.unfurl_json else None
    if sections is None or not item_sha256:
        return live.content == text
    return sections.item_sha256 == item_sha256 and sections.item_text(live.content) == text


async def handle_knowledge_source_worker_put(
    input: KnowledgeSourceWorkerPutInput,
) -> KnowledgeSourceWorkerPutOutput:
    turn = await current(input.org, input.namespace, domain.normalize_name(input.name), input.claim)
    answer = await _put(turn, input)
    answer.budget = await _shared(turn, input.budget_want_rps, input.rate_limit_answers)
    return answer


async def turn_controls(turn: Turn) -> TurnControls:
    """The controls of the turn's source, its secret policy and its unfurl option
    (`_turn_controls`, `unfurl_option`). PreconditionFailedError `retention_unreadable`
    when they cannot be read, which nothing caches: an upload then stores nothing."""
    src = turn.src
    key = (src.org, src.namespace, src.name, src.source_id, turn.holder)
    cached = _turn_controls.get(key, MISS)
    if cached is MISS:
        try:
            controls = await source_controls.controls_of(src)
        except ControlsUnreadable as e:
            raise PreconditionFailedError(UNREAD_TEXT, reason="retention_unreadable") from e
        cached = TurnControls(
            controls,
            screening.policy_for(controls, source_name=src.name),
            unfurl_option(src, controls),
        )
        _turn_controls.put(key, cached)
    return cached


def unfurl_option(src: KnowledgeSource, controls: Controls) -> UnfurlConfig | None:
    """What a write of `src`'s copy applies of the unfurl option its `controls` hold
    (`unfurl_app.config_for`); None for none: only a source that takes one unfurls
    (`domain.takes_unfurl`)."""
    if not (controls.unfurl_json and domain.takes_unfurl(src)):
        return None
    return unfurl_app.config_for(controls.unfurl_json, where=unfurl_app.source_key(src))


async def screen_policy(turn: Turn) -> screening.ScreenPolicy:
    """The secret policy of the turn's source (`turn_controls`)."""
    return (await turn_controls(turn)).policy


async def kept_by_controls(
    turn: Turn, date: str, *, copy_held: Callable[[], Awaitable[bool]]
) -> bool:
    """Whether the source's retention or first-run window keeps out an upload whose stored
    source date is `date` ('' for none): its item time is past retention, or before the
    window with no copy stored (`copy_held` answers false). `copy_held` is awaited only
    for an upload before the window and within retention, so a put inside the window
    reads no copy here. An upload with no item time, or one of a source that takes no
    retention (a mirrored one, whatever controls row it kept from before an access
    switch), is never kept out. PreconditionFailedError `retention_unreadable` when the
    controls cannot be read (`turn_controls`)."""
    if not domain.retention_governed(turn.src):
        return False
    controls = (await turn_controls(turn)).controls
    if (at := lineage.item_time_of({DATE_KEY: date})) is None:
        return False
    now = utc_now()
    if controls.past_retention(at, now):
        return True
    anchor = window_anchor(turn.src.created_at, now)
    return controls.before_window(at, anchor) and not await copy_held()


def turn_profiles(turn: Turn) -> source_profile.ProfileMemo:
    """The profile reads a write of the turn's copies binds (`source_profile.pass_profiles`),
    so each derive of them reads the source's stored profile once a turn
    (`_turn_profiles`)."""
    src = turn.src
    key = (src.org, src.namespace, src.name, src.source_id, turn.holder)
    memo = _turn_profiles.get(key, MISS)
    if memo is MISS:
        memo = {}
        _turn_profiles.put(key, memo)
    return memo


def refuse_revision_put(turn: Turn, document_id: str) -> None:
    """A turn bound to a revision of the source's spec puts its access probe alone, by
    put or in a batch: any other copy would be read through a spec no namespace admin
    approved."""
    if _revision_digest(turn) and document_id != _canary_id(
        _claimed_qualification(turn.detail, turn.holder)
    ):
        raise ValidationError(
            "document_id: a turn bound to a revision of the source's spec puts only its "
            "access probe",
            field="document_id",
            reason="revision_turn",
        )


async def _put(turn: Turn, input: KnowledgeSourceWorkerPutInput) -> KnowledgeSourceWorkerPutOutput:
    refuse_revision_put(turn, input.document_id)
    now = utc_now()
    # The card's flag decides only for an entry that declares nothing.
    derived = not write_labels.declares(input) and await source_push_turns.source_derived(
        turn.src, turn.config
    )
    declared = write_labels.source_entry_declaration(input, derived=derived)
    if input.payload_kind != "text":
        # An older build would store an original as text or fail the job it queues.
        await machines.require_fleet_cached(WORKER_ORIGINALS_MIGRATION)
        from server.knowledge.app import worker_originals  # it builds on this module

        return await worker_originals.put(turn, input, declared, now)
    homed = await put_home(turn, input, now)
    if isinstance(homed, KnowledgeSourceWorkerPutOutput):
        return homed
    turn, permissions, home = homed
    inflated = upload_text(input)
    if inflated is None:
        return KnowledgeSourceWorkerPutOutput(status="too_large")
    text, _size = inflated
    note_stale(turn, permissions, now)
    upload = checked_upload(input)
    derive_counts: dict[str, WriteCounts] = {}
    async with mirror_scope(turn.src, home):
        with derive_counted(turn, derive_counts):
            answer = await _store_upload(
                turn, input, upload, text, permissions, home, now, declared
            )
    # Each answer of the stored upload counts what of it its copy does not keep and its
    # copy's derive did not store; `access_missing` and `too_large`, answered before, count
    # none.
    return counted_answer(answer, upload, derive_counts)


async def put_home(
    turn: Turn, input: KnowledgeSourceWorkerPutInput, now: datetime
) -> tuple[Turn, access_list.AccessList | None, str] | KnowledgeSourceWorkerPutOutput:
    """`upload_home`, its refusal answered as a put answers it: a mirrored source's upload
    with no fit list is `access_missing` with the refusal's reason."""
    try:
        return await upload_home(turn, input, now)
    except AccessRefused as e:
        # Logged nowhere: the counter carries it, with no source or address.
        metrics.record_access_withheld(e.reason, 1)
        return KnowledgeSourceWorkerPutOutput(status="access_missing", reason=e.reason)


def note_stale(turn: Turn, permissions: access_list.AccessList | None, now: datetime) -> None:
    """Count a put whose list is already past the source's bound (`list_past_bound`).
    Counted with no source or address, and called before the write's private scope
    (`mirror_scope`), which drops every public metric of the request from then on."""
    if list_past_bound(turn, permissions, now):
        metrics.record_access_withheld("acl_stale", 1)


async def upload_label(
    org: str, home: str, declared: write_labels.Declared, *, op: str = WORKER_PUT
) -> LabelSet:
    """The label of an upload stored at `home` (`labels.label_for_write`), from the
    source's declaration for it (`labels.source_entry_declaration`). A source's copy holds
    the upstream's text, so its label is the upload's own, never unioned with the copy it
    replaces. A copy is stored, listed, counted and retired in its home alone, never in a
    derived shadow, so a label that names a namespace is refused: on a mirror, whose copies
    are read through their own access lists and drop no namespace either, 422
    `derived_from_mirror`; on a namespace source 422 `label_too_wide` with cause
    `source_copy` and limit 0. `op`: the op that uploads it."""
    ctx = write_labels.WriteContext.current(org, home, op)
    label = await write_labels.label_for_write(ctx, declared)
    if naming.is_mirror_name(home):
        if write_labels.carries_label(label):
            raise DerivedFromMirrorError(MIRROR_COPY_LABEL_TEXT, namespaces=())
    elif label.entries:
        raise LabelTooWideError(
            SOURCE_COPY_LABEL_TEXT, namespaces=label.names, limit=0, cause="source_copy"
        )
    return label


async def upload_home(
    turn: Turn, upload: KnowledgeSourceWorkerDocument, now: datetime, *, latched: bool = False
) -> tuple[Turn, access_list.AccessList | None, str]:
    """The turn an upload is stored under, the access list it stores (None for a
    namespace source's) and where its copy lands, before any payload is read. A list
    sent to a namespace source is invalid input. AccessRefused, whose reason the upload's
    `access_missing` answer names, for a mirrored source's upload whose list is absent,
    too long or read ahead of the server's clock. A mirrored source's first upload with a
    list makes its namespace's mirror, under the turn proved again, and a later one sets
    the mirror latch before it writes (`mirrors.latch_before_write`), unless the call
    already did (`latched`, a put_batch's later entries)."""
    try:
        permissions = await _upload_permissions(turn, upload, now)
        if permissions is not None:
            turn = await with_mirror(turn, latched=latched)
        home, _tag = domain.write_home(turn.src, permissions)
    except AccessRefused as e:
        if e.reason == "namespace_source":
            raise ValidationError(
                "access: this source is read by every reader of its namespace; send no access list",
                field="access",
                reason="namespace_source",
            ) from None
        raise
    return turn, permissions, home


def upload_text(upload: KnowledgeSourceWorkerDocument) -> tuple[str, int] | None:
    """The text of a text type's upload, inflated as sent, and its size in UTF-8 bytes:
    None past the bound a copy may have (`too_large`), invalid input for a payload that
    cannot be read or whose text is not the one `text_sha256` names. No message echoes
    the payload."""
    try:
        text, size = observations.inflate(
            upload.payload, upload.payload_encoding, limit=MAX_LIVE_TEXT_BYTES
        )
    except observations.PayloadTooLarge:
        return None
    except observations.PayloadRefused as e:
        raise ValidationError(e.rule) from None
    if sha256_text(text) != upload.text_sha256:
        raise ValidationError("text_sha256: not the SHA-256 of the payload's text")
    return text, size


def list_past_bound(turn: Turn, permissions: access_list.AccessList | None, now: datetime) -> bool:
    """Whether a whole upload's list is already past the source's bound: the worker reads
    lists too seldom, and a copy stored with it is shown to no reader. Counted
    `acl_stale`; the copy is still stored."""
    return permissions is not None and not access_list.fresh(
        permissions, bound_s=turn.bound_s, now=now
    )


async def _upload_permissions(
    turn: Turn, upload: KnowledgeSourceWorkerDocument, now: datetime
) -> access_list.AccessList | None:
    """The access list an upload stores, None for none: AccessRefused for a list sent to
    a namespace source, and for one too long or read ahead of the server's clock."""
    if upload.access is not None and turn.src.access == NAMESPACE_ACCESS:
        raise AccessRefused("namespace_source")
    if upload.access is None:
        return None
    permissions = upload.access.to_domain(
        max_entries=int(settings.knowledge_source_acl_max_entries), now=now
    )
    if permissions.discoverability and not await instances.fleet_at_cached(
        access_list.DISCOVERABILITY_MIGRATION
    ):
        # A live older build reads a list with a key it does not know as unread, so the
        # class is left out until every process reads it, and the list is derived from
        # its entries meanwhile. The first upload after that stores it.
        permissions = dataclasses.replace(permissions, discoverability="")
    return permissions


async def with_mirror(turn: Turn, *, latched: bool = False) -> Turn:
    """The turn a write into the source's home runs under: for a mirrored source with no
    mirror yet, its namespace's mirror made, under the turn proved again, and named the
    turn's home; for one whose mirror the turn already found, the mirror latch set before
    it is written (`mirrors.latch_before_write`), unless the call already set it
    (`latched`, a put_batch's later entries)."""
    src = turn.src
    if src.access != MIRRORED_ACCESS:
        return turn
    if turn.home:
        if not latched:
            await mirrors.latch_before_write()
        return turn
    mirror = await mirrors.ensure_mirror(src.org, src.namespace, still_current=turn.still_current)
    return turn._replace(src=dataclasses.replace(src, mirror=mirror), home=mirror)


@contextlib.asynccontextmanager
async def mirror_scope(src: KnowledgeSource, home: str) -> AsyncIterator[None]:
    """The private-work boundary a write into a mirror holds, as a mirrored source's sync
    turn does: the request is marked mirrored, so no diagnostic of it reaches a shared
    sink, and its spend is filed under the mirror. Nothing for a copy stored in the
    namespace."""
    if home == src.namespace:
        yield
        return
    request_work.mark_mirrored()
    with private_sync.scope():
        async with private_sync.mirror_costs(
            src.org, home, "source_worker", source_id=src.source_id
        ):
            yield


def _entries(access: access_list.AccessList) -> access_list.AccessList:
    """`access` without the time it was read, so two lists compare by who they admit and
    who finds the copy (`discoverability`)."""
    return dataclasses.replace(access, checked_at="")


def upload_fields(
    turn: Turn,
    upload: KnowledgeSourceWorkerDocument,
    checked: Upload,
    uri: str,
    wanted: card_tags.Wanted,
    *,
    ingested_format: str,
) -> tuple[list[str], dict[str, Any]]:
    """The tags and metadata the copy at `uri` of a checked upload stores: the three tags
    that mark it the source's, the upload's own, and those of the source's card the
    catalog wants (`wanted`, `catalog_tags.wanted_for`), which the upload's never lose;
    where it came from, its revision, its dates, and the links and facets it declares
    that the check kept."""
    src = turn.src
    tags = [
        "source-kind:design_doc",
        domain.source_tag(src.name),
        domain.source_id_tag(src.source_id),
        *upload.tags,
    ]
    metadata: dict[str, Any] = {
        "source_kind": src.kind,
        "source_reader": turn.config.reader,
        "source_name": src.name,
        "source_revision": upload.revision,
        DOCUMENT_ID_KEY: upload.document_id,
        "source_link": checked.link,
        "ingested_from": upload.document_id,
        "ingested_format": ingested_format,
    }
    if checked.date:
        metadata[DATE_KEY] = checked.date
    # When the upstream created the document and who did, apart from the source date.
    metadata.update(stamped(checked.created, checked.author))
    if checked.links:
        metadata[entry_links.ENTRY_LINKS_KEY] = [dataclasses.asdict(link) for link in checked.links]
    if checked.facets:
        metadata[entry_links.ENTRY_FACETS_KEY] = checked.facets
    return card_tags.stamp(wanted, tags, uri=uri, metadata=metadata)


def item_digest(seen: screening.Screened) -> str:
    """The hash of an upload's title and text as the screen left them: the copy's
    `content_sha256`, or, for a copy that quotes pages after its text, the hash its
    sections record (`Sections.item_sha256`)."""
    return sha256_document_text(f"{seen.title}\n{seen.content}")


def same_content(held: dict[str, Any], seen: screening.Screened) -> bool:
    """Whether the copy `held` (`store.document_at`) can be searched and holds the text
    the screen left of an upload (`seen`): the hash of its own text, which its quoted
    sections record when they are bound to the row (`Sections.item_for`), else its
    `content_sha256` column, is the upload's (`item_digest`). The one text comparison of
    the rule that leaves a copy as it is; the unfurl option is never compared, so a change
    to it applies to each copy at its next change."""
    own = Sections.item_for(held.get("unfurl_json") or "", held["content_sha256"])
    return bool(held["searchable"]) and (own or held["content_sha256"]) == item_digest(seen)


def secret_refusal(e: SecretRefusedError) -> ValidationError:
    """A secret policy's refusal as a worker's upload answers it: VALIDATION_FAILED,
    reason `secret_refused`, with the same `kinds`, a code every worker build counts
    against the one document and goes on past."""
    return ValidationError(e.message, reason="secret_refused", kinds=e.extra["kinds"])


async def screened_upload(
    src: KnowledgeSource, uri: str, content: str, title: str, policy: screening.ScreenPolicy
) -> screening.Screened:
    """A copy's `content` and `title` screened under `policy`: a refusal is
    `secret_refusal`'s."""
    try:
        return await screening.screen_text(
            org=src.org,
            namespace=src.namespace,
            source_uri=uri,
            content=content,
            title=title,
            description="",
            policy=policy,
        )
    except SecretRefusedError as e:
        raise secret_refusal(e) from e


async def unfurled_upload(
    w: CopyWriter,
    copy: Copy,
    seen: screening.Screened,
    quoting: tuple[str, suppression.Suppressor],
    hidden: hidden_text.HiddenMarks | None,
) -> tuple[screening.Screened, unfurl_app.Unfurled | None]:
    """`copy`'s text, whose screen is `seen`, with the pages its links to the hosts of
    `w`'s unfurl option point to quoted after it (`unfurl_app.apply`), the links in the
    passages its file hid (`hidden`) left alone, less each page the keep-out entries of
    `quoting` hold for the document's namespace address (`Suppressor.held_pages`),
    screened again with them under `w`'s policy, where `refuse` masks
    (`screening.masking_policy`), its original kept as `seen` keeps it
    (`screening.quoted`); `seen` itself when nothing was quoted. With it, the unfurl: the
    whole text and the sections over it; None for a writer with no option. Only a copy
    about to be written is unfurled."""
    if w.unfurl is None:
        return seen, None
    if w.turn is not None:  # a put's: a media job answers no op
        note_costlier_budget_shape(WORKER_PUT, "unfurl")
    address, erased = quoting
    u = await unfurl_app.apply(
        w.unfurl,
        copy.text,
        item_sha256=item_digest(seen),
        where=unfurl_app.source_key(w.src),
        skip=hidden.ranges() if hidden is not None else (),
        held=functools.partial(erased.held_pages, address),
    )
    if u.content == copy.text:
        return seen, u
    # The copy's own text passed the policy: a value in a page its author did not write is
    # masked, never a reason to refuse the copy.
    masking = screening.masking_policy(w.policy)
    whole = await screened_upload(w.src, copy.uri, u.content, seen.title, masking)
    return screening.quoted(whole, seen), u


def same_copy(
    bound_s: int,
    held: dict[str, Any],
    revision: str,
    permissions: access_list.AccessList | None,
    now: datetime,
) -> bool:
    """Whether the copy `held` holds an upload's `revision` and its list, and the list it
    holds is not past half the source's bound on a list (`bound_s`): a copy that also
    holds its text (`same_content`) is left as it is."""
    same_list = permissions is None or _entries(held["access"]) == _entries(permissions)
    refresh = permissions is not None and not access_list.fresh(
        held["access"], bound_s=bound_s // 2, now=now
    )
    return held["source_revision"] == revision and same_list and not refresh


class CopyRoom:
    """The source's room at `home` for the uploads of one call, decided as put decides
    one: the copies held there besides the turn's access probe (`probe`, '' for none),
    counted once on first need, and each new copy the call takes, up to `max_documents`.
    The access probe takes none of the source's room, and has none of its own to wait
    for: the turn's last commit retires it."""

    def __init__(self, src: KnowledgeSource, home: str, max_documents: int, probe: str) -> None:
        self._src, self._home, self._max, self._probe = src, home, max_documents, probe
        self._copies: int | None = None

    @classmethod
    def of(cls, turn: Turn, home: str) -> CopyRoom:
        """The room at `home` for one call of `turn`."""
        return cls(turn.src, home, turn.config.max_documents, probe_uri(turn))

    async def takes(self, uri: str, held: dict[str, Any] | None) -> bool:
        """Whether the upload at `uri`, whose copy there is `held` (`store.document_at`),
        fits: a copy the source holds and the access probe always fit, and a new copy fits
        while the copies are under the source's cap, and is then counted.
        SOURCE_ADDRESS_TAKEN when a document the source does not own is at the address."""
        if held is not None:
            if held["actor"] != SYNC_WORKER_ACTOR:
                raise SourceAddressTakenError(
                    "a document the source does not own is at this document's address"
                )
            return True
        if uri == self._probe:
            return True
        if self._copies is None:
            src = self._src
            with sequential_reads():  # a replica behind the turn's own writes would say room
                self._copies = await store.count_assigned_copies(
                    src.org, self._home, src.source_id, besides=self._probe
                )
        if self._copies >= self._max:
            return False
        self._copies += 1
        return True


async def _store_upload(
    turn: Turn,
    input: KnowledgeSourceWorkerPutInput,
    upload: Upload,
    text: str,
    permissions: access_list.AccessList | None,
    home: str,
    now: datetime,
    declared: write_labels.Declared,
) -> KnowledgeSourceWorkerPutOutput:
    """Store the checked upload `text` as the source's copy at `home`, with
    `permissions` for a mirrored source's copy (`write_copy`), labelled from the source's
    declaration `declared`; a copy about to be written first quotes the pages its links
    point to, less each a person erasure's keep-out holds (`unfurled_upload`). An address
    the exclusion list or a keep-out entry names is answered `unchanged`, writing
    nothing."""
    src = turn.src
    uri = copy_uri(src, input.document_id)
    # No status of its own for any, decided in put_batch's order: a worker that does not
    # know one fails its turn on it. The exclusion list and the keep-out entries name a
    # document by its address in the namespace; a copy past retention is left to the
    # governance pass. An upload kept out costs no screen.
    address = assigned_uri(src.source_id, input.document_id)
    if (
        await excluded(turn, address)
        or await kept_by_controls(
            turn,
            upload.date,
            copy_held=functools.partial(holds_copy, src, home, uri, input.moved_from),
        )
        or (kept := await keep_out(turn, address, uri, upload.title, text)).held
    ):
        await admitted(turn, uri)
        return KnowledgeSourceWorkerPutOutput(status="unchanged", source_uri=uri)
    tags, metadata = upload_fields(
        turn,
        input,
        upload,
        uri,
        await catalog_tags.wanted_for(src),
        ingested_format=observations.MIME_TYPES[input.mime_type],
    )
    copy = Copy(
        uri=uri,
        home=home,
        title=upload.title,
        text=text,
        revision=input.revision,
        tags=tags,
        metadata=metadata,
        access=permissions,
    )
    status = await write_copy(
        await turn_writer(turn, declared, now), copy, quoting=(address, kept.erased)
    )
    return KnowledgeSourceWorkerPutOutput(
        status=status, source_uri="" if status in ("over_cap", "over_budget") else uri
    )


class Copy(NamedTuple):
    """A source's copy as a put or a media job writes it: at `uri` in `home`, its title
    and text as sent (the screen reads them), its tags and metadata (`upload_fields`), the
    upstream revision it holds and its access list, None for a namespace source's."""

    uri: str
    home: str
    title: str
    text: str
    revision: str
    tags: list[str]
    metadata: dict[str, Any]
    access: access_list.AccessList | None


class CopyWriter(NamedTuple):
    """What a source's copy is written under: the source, the guard its storage writes
    run in, its secret policy, its bound on a copy's list (`assigned_bound_s`, 0 for a
    namespace source), its copy cap, the time lists are judged at, its label and its
    unfurl option (`unfurl_option`, None for none). A put's label is the declaration its
    copy is labelled from, and its writer names its turn, whose access probe takes none of
    the cap and whose record each outcome updates; a media job's is the label the put that
    queued it computed (`upload_label`), and its writer names no turn."""

    src: KnowledgeSource
    guard: Callable[[], contextlib.AbstractAsyncContextManager[None]]
    policy: screening.ScreenPolicy
    bound_s: int
    max_documents: int
    now: datetime
    label: LabelSet | write_labels.Declared
    turn: Turn | None = None
    unfurl: UnfurlConfig | None = None


async def turn_writer(turn: Turn, declared: write_labels.Declared, now: datetime) -> CopyWriter:
    """The writer of a put's copy under `turn`, under the turn's commit guard and the
    controls the turn read (`turn_controls`)."""
    controls = await turn_controls(turn)
    return CopyWriter(
        src=turn.src,
        guard=functools.partial(commit_guard, turn),
        policy=controls.policy,
        bound_s=turn.bound_s,
        max_documents=turn.config.max_documents,
        now=now,
        label=declared,
        turn=turn,
        unfurl=controls.unfurl,
    )


CopyStatus = Literal["stored", "unchanged", "over_cap", "over_budget"]


async def held_copy(org: str, copy: Copy) -> dict[str, Any] | None:
    """The live document at `copy`'s address (`store.document_at`), read with sequential
    consistency: SOURCE_ADDRESS_TAKEN when another writer's."""
    with sequential_reads():  # a replica behind a person's write would say free
        held = await store.document_at(org, copy.home, copy.uri)
    if held is not None and held["actor"] != SYNC_WORKER_ACTOR:
        raise SourceAddressTakenError(
            "a document the source does not own is at this document's address"
        )
    return held


async def write_copy(
    w: CopyWriter,
    copy: Copy,
    *,
    quoting: tuple[str, suppression.Suppressor],
    hidden: hidden_text.HiddenMarks | None = None,
    turn_map: TurnMap | None = None,
    stored_original: writes.Original | None = None,
) -> CopyStatus:
    """Write `copy` as `w.src`'s copy, screened first under its secret policy (a refusal
    is VALIDATION_FAILED, reason `secret_refused`); SOURCE_ADDRESS_TAKEN when another
    writer's document is at its address. A copy with the screened text's hash and with the
    revision and the list is left as it is, unless the list it holds admits other readers
    or is past half the source's bound, so a list read again keeps the copy readable; one
    with the title, text and tags has its row alone written (`keeps_chunks`). A copy read
    from a file (`BYTES_KEY` in its metadata) is left so only while it names the same
    bytes. A new copy past the source's cap is `over_cap` (`CopyRoom`).

    A put's copy about to be written is labelled from its declaration (`upload_label`),
    and a media job's with the label its put computed (`w.label`), so a copy answered
    `unchanged` or `over_cap` reads no run record. Its label's removal entries are stored
    once the write is judged and prepared (`before_store`), so one whose write is then
    refused (`over_budget`, a required suite) leaves none. A stored copy counts its
    declaration (`labels.count_stored`; a mirror's count is private work, which the
    mirror's scope drops) and leaves one audit row with its label's fields, the implicit
    declaration's included, and its address only by its hash. A required suite's refusal
    is recorded in the turn's record, then raised; ModelCallDeferred and
    ModelEndpointInsecure (an embedding call not sent for its endpoint) go on.

    `quoting`: the namespace address of the copy's document and the keep-out entries that
    erased it whole, which let its own text through: a copy about to be written quotes the
    pages its links point to after its text, less each those entries hold
    (`unfurled_upload`). `hidden`: the passages the file hid, whose links are left alone
    and which the description, built from the screened text, leaves out. `turn_map`: a
    transcript's. `stored_original`: the file the text was read from, already stored in
    `copy.home`."""
    src, turn = w.src, w.turn
    # Screened before the hash below, which is then the one the row builder writes, or the
    # one its quoted sections record.
    seen = await screened_upload(src, copy.uri, copy.text, copy.title, w.policy)
    read_from = copy.metadata.get(BYTES_KEY)
    held = await held_copy(src.org, copy)
    with sequential_reads():  # a replica behind the turn's own writes would say room
        # `unchanged` is the server's call: the hash the row builder would write equals
        # that of a copy that can be searched, read from the same bytes when it was read
        # from a file, and either the revision and the list are the copy's too, and
        # nothing is written, or the title, text and tags are, and the row alone is.
        if (
            held is not None
            and same_content(held, seen)
            and (read_from is None or read_from == held["bytes_sha256"])
        ):
            if same_copy(w.bound_s, held, copy.revision, copy.access, w.now) or (
                await keeps_chunks(
                    src,
                    copy.home,
                    w.guard,
                    copy.uri,
                    (seen.title, seen.content, copy.tags),
                    {**copy.metadata, "source_worker_subject": src.worker_subject},
                    access=copy.access,
                    item_sha256=item_digest(seen),
                )
            ):
                if turn is not None:
                    await admitted(turn, copy.uri)
                return "unchanged"
        probe = probe_uri(turn) if turn is not None else ""
        if not await CopyRoom(src, copy.home, w.max_documents, probe).takes(copy.uri, held):
            return "over_cap"
    stored, unfurled = await unfurled_upload(w, copy, seen, quoting, hidden)
    label = w.label
    if not isinstance(label, LabelSet):
        label = await upload_label(src.org, copy.home, label)

    async def record() -> None:
        await write_labels.record_write(src.org, copy.home, label, actor=writer_actor() or "")

    request = KnowledgeUpsertInput(
        org=src.org,
        namespace=copy.home,
        source_uri=copy.uri,
        content=stored.content,
        title=stored.title,
        # the item's own text, not the pages it quotes
        description=convert.description_without_hidden(seen.content, seen.remapped(hidden)),
        tags=copy.tags,
        metadata=copy.metadata,
        source_class="imported",
    )
    request._label_columns = write_labels.label_columns(label)
    try:
        with contextlib.suppress(PublicationPending):  # committed; the worker publishes it
            await writes.handle_knowledge_upsert(
                request,
                permissions=copy.access or access_list.UNREAD,
                author=src.worker_subject,
                commit_guard=w.guard,
                duplicate_hints=False,  # no caller reads a sync write's answer
                review_route=WORKER_PUT,
                embed_path="worker_put",
                before_store=record,
                screened=stored,
                hidden=hidden,
                turn_map=turn_map,
                stored_original=stored_original,
                unfurled=unfurled.sections if unfurled is not None else None,
            )
    except ModelCallDeferred:
        raise  # the gateway asked for a wait: the worker retries the put
    except ModelEndpointInsecure:
        # not sent for its endpoint: an error to fix, never a count (a put answers it; a
        # media job fails on it)
        raise
    except ModelCallRefused:
        # Any other refusal is the model gateway's, of the embedding call for the
        # namespace's identity, over its budget or not allowed: nothing was written.
        return "over_budget"
    except ChecksRequiredError as e:
        # The entry is the refusal's own, with the state and counts a narrowed request
        # is not served; the worker is answered the refusal whatever the record does.
        if turn is not None:
            entry = e.held[0]
            await _record(turn, lambda detail, full: holds.hold(detail, entry, full=full))
        raise
    if turn is not None:
        await admitted(turn, copy.uri)
    write_labels.count_stored(WORKER_PUT, label)
    # The address only by its hash: the audit log outlives the document.
    await audit.emit(
        event_type=WORKER_PUT,
        org=src.org,
        namespace=copy.home,
        actor=writer_actor() or "-",
        subject={
            "source_id": src.source_id,
            "address_sha256": removal_audit.address_sha256(copy.uri),
            **write_labels.audit_fields(label),
        },
    )
    return "stored"


async def holds_copy(src: KnowledgeSource, home: str, uri: str, moved_from: str) -> bool:
    """Whether the source holds the put's document at `home`, as its retention decides
    (`kept_by_controls`): a document at `uri`, or a document that moved while the source's
    own copy at the listed id `moved_from` is, which the commit retires once this one is
    stored. Decision statements, as the batch's read of its copies (`store.documents_at`)."""
    # Sequential: a replica behind a person's write would say free.
    with sequential_reads(), decision_reads():
        held = await store.document_at(src.org, home, uri)
        return held is not None or await _owns_copy(src, home, moved_from)


async def _owns_copy(src: KnowledgeSource, home: str, document_id: str) -> bool:
    """Whether the source holds its own copy of `document_id` at `home`; False for ''."""
    if not document_id:
        return False
    found = await store.document_at(src.org, home, copy_uri(src, document_id))
    return found is not None and found["actor"] == SYNC_WORKER_ACTOR


async def handle_knowledge_source_worker_renew(
    input: KnowledgeSourceWorkerRenewInput,
) -> KnowledgeSourceWorkerRenewOutput:
    """Renew the turn's upstream share, after teaching the budget the rate-limit answers
    the worker reports. Nothing of the turn's state is read under a lease or written. A
    turn of either kind renews here, each under its own method class."""
    turn = await current(
        input.org, input.namespace, domain.normalize_name(input.name), input.claim, kind=None
    )
    budget = turn.budget()
    await budget.observe(input.rate_limit_answers)
    return KnowledgeSourceWorkerRenewOutput(
        source_id=turn.src.source_id, budget=await budget.lease(input.budget_want_rps)
    )


async def admitted(turn: Turn, uri: str) -> None:
    """Drop the record's entry of the document at `uri`, whose put was admitted. A
    document the record does not name costs no statement."""
    await _record(turn, lambda detail, full: holds.admit(detail, uri))


async def record_batch(
    turn: Turn, admitted: Sequence[str], held: Sequence[HeldDocument] = ()
) -> None:
    """The record after a batch, as each of its puts alone would leave it, in one change:
    the entries of the documents at `admitted` dropped, and each document a required
    suite `held` recorded. A batch whose documents the record does not name costs no
    statement."""

    def change(detail: dict[str, Any], full: bool) -> dict[str, Any] | None:
        after, changed = detail, False
        for uri in admitted:
            if (d := holds.admit(after, uri)) is not None:
                after, changed = d, True
        for entry in held:
            if (d := holds.hold(after, entry, full=full)) is not None:
                after, changed = d, True
        return after if changed else None

    await _record(turn, change)


async def _record(
    turn: Turn, change: Callable[[dict[str, Any], bool], dict[str, Any] | None]
) -> None:
    """Apply `change` to the source's record of the puts a required suite holds.
    `change` answers the sync detail it leaves, or None for none, from a detail and
    whether the turn lists everything.

    The change is computed first on the state the turn's proof read, with no statement:
    one that leaves it as it is takes no lease. Otherwise the state is read again under
    the sources lease, which every writer of it holds, with the turn proved again, and
    the change is applied to that read: a commit may have landed since the proof, and a
    removal or an erasure may have retired the source.

    The record is a report, so nothing here reaches the caller: a lease busy past a
    second, a lost claim, a lease store or a ClickHouse that cannot answer are logged by
    type and the put answers what it would have. The next put of the document, or the
    next full listing that completes, sets the record right."""
    src = turn.src
    claimed_at = turn.claimed_at
    if claimed_at is None:  # an ended turn puts nothing
        return

    def changed(stored: dict[str, str]) -> dict[str, Any] | None:
        detail = domain.json_object(stored.get("detail", ""))
        full = schedule.claimed_full(
            schedule.turn_state(detail),
            version=src.version,
            full_interval=source_ops.assigned_full_interval(src),
            claimed_at=claimed_at,
            periodic=source_push_turns.periodic(turn.config),
        )
        return change(detail, full)

    if changed(turn.stored) is None:
        return
    try:
        async with source_ops.sources_lease(
            src.org, src.namespace, wait_s=RECORD_LEASE_WAIT_SECONDS
        ):
            await _still_current(turn)
            stored = await source_ops._read_state(src)
            after = changed(stored)
            if after is not None:
                await store.write_state(
                    src.org,
                    src.namespace,
                    src.name,
                    source_id=src.source_id,
                    state_value=stored.get("state_value", ""),
                    detail=after,
                )
    except Exception as e:  # noqa: BLE001 — the put's answer does not depend on its record
        log.warning(
            "knowledge.source.worker: the record of a held put was not written: %s",
            type(e).__name__,
        )


def worker_commit_audit_subject(
    input: KnowledgeSourceWorkerCommitInput, response: Any
) -> dict[str, Any]:
    """Which source's turn a worker subject committed and how it ended: never the claim,
    the checkpoint or a document's id."""
    return {
        "org": input.org,
        "namespace": input.namespace,
        "name": domain.normalize_name(input.name),
        "source_id": response["source_id"],
        "worker_subject": current_caller()[0],
        "done": input.done,
        "listing": input.listing,
        "error": input.error,
        "counts": input.counts.model_dump(),
        "retired": response.get("retired", 0),
        "absent_held": response.get("absent_held", 0),
    }


__all__ = [
    "Turn",
    "current",
    "handle_knowledge_source_worker_claim",
    "handle_knowledge_source_worker_commit",
    "handle_knowledge_source_worker_put",
    "handle_knowledge_source_worker_renew",
    "handle_knowledge_source_worker_stored",
    "worker_commit_audit_subject",
]
