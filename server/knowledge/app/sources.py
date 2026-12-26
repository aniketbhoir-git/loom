"""knowledge.source.* — the document sources a namespace's admins, or its writers
from their own connected accounts, register for Loom to pull from.

Every op is addressed by the namespace the source's documents live in, so the
transport's namespace gate decides who may call: readers list and inspect and parse
links, and writers add, update, check, remove and ask for a sync. A shared source also
needs the namespace's admin for each of those. A connected source needs its owner, or
that admin for check, sync and remove; only an admin rotates. A crawl source needs, for
every op but list and inspect, a namespace admin who is also an org admin (see
`crawl_sources`). The credential is sealed at rest under its own purpose (one for a
source a build without items can read, another for the rest, see `store`), held in
memory only for a probe, and never returned or audited.

Nothing here fetches documents: the sync worker does, outside the request path
(`server.knowledge.app.source_sync`). `sync_now` records what the worker should do
next in the source's sync state, and marks it for the request worker, which starts the
turn of a source shown to every reader of its namespace within a minute (`start_soon`);
`remove(delete_documents=true)` records it on the inactive registry row it writes.

Every write of a namespace's sources, registry rows and sync state alike (add, a
worker source's registration or assignment, update, rotate, remove, sync_now, and the retirement
when the namespace goes: code.repo.remove, namespace.delete, collection.delete and
the erasure step `knowledge_sources.retire`), runs under `sources_lease`, which
serializes them; the probes run outside it.

Which documents are a source's: see `SYNC_WORKER_ACTOR`.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hmac
import itertools
import json
import logging
import time
import uuid
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Container,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
    Set,
)
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, get_args

import pydantic

from server.auth import authz, machines, reach
from server.auth.context import current_auth
from server.auth.directory import ClassificationUnavailable
from server.auth.personal_namespace import is_own_namespace
from server.auth.reader_identity import check_persons, refused_persons
from server.auth.sharing import is_collection
from server.auth.single_user import acting_subject
from server.clients import _vendor
from server.clients import notion as notion_client
from server.clients._checked_access import Credential
from server.code.domain.index.remote import written_ref
from server.core import (
    ch,
    environment_tier,
    governance_journal,
    ifc,
    leases,
    pg,
    request_work,
    rmt_carry,
)
from server.core.caller_regex import compile_caller_regex
from server.core.ch import sequential_reads
from server.core.ch_errors import retry_may_pass
from server.core.datetimes import as_aware_utc, naive_utc_now_ms, parse_iso_aware, utc_now
from server.core.diagnostics import private_work
from server.core.errors import (
    AuthInsufficientError,
    BackendUnavailableError,
    BadConfigError,
    ErasureRunningError,
    OverloadedError,
    PreconditionFailedError,
    SourcePausedError,
    SourceReplacedError,
    SourceRetiringError,
    ValidationError,
    caller_text,
)
from server.core.field_classes import NO_MASKING
from server.core.hashing import sha256_text
from server.core.read_envelope import Applied
from server.core.secrets_at_rest import seal, unseal
from server.identity.app import namespace_classification
from server.identity.app.request_scope import request_narrowed
from server.identity.domain import widening
from server.knowledge.api.models_archive_import import KnowledgeSourceArchiveImport
from server.knowledge.api.models_catalog import KnowledgeSourceRate
from server.knowledge.api.models_facets import FacetFieldDeclared
from server.knowledge.api.models_held import HELD_LIST_MAX
from server.knowledge.api.models_inspect import CascadeCounts
from server.knowledge.api.models_sources import (
    BoardView,
    ExtractorDefault,
    KnowledgeSourceAccessRule,
    KnowledgeSourceAddInput,
    KnowledgeSourceAddOutput,
    KnowledgeSourceAssignment,
    KnowledgeSourceBotThreads,
    KnowledgeSourceChannel,
    KnowledgeSourceCheck,
    KnowledgeSourceCheckInput,
    KnowledgeSourceCheckOutput,
    KnowledgeSourceCopyCounts,
    KnowledgeSourceDerivation,
    KnowledgeSourceDocument,
    KnowledgeSourceEntry,
    KnowledgeSourceEvidenceGroup,
    KnowledgeSourceExclusion,
    KnowledgeSourceGroupEvidencePreview,
    KnowledgeSourceGroupEvidenceShown,
    KnowledgeSourceIdentities,
    KnowledgeSourceInspectInput,
    KnowledgeSourceInspectOutput,
    KnowledgeSourceKindOptions,
    KnowledgeSourceListInput,
    KnowledgeSourceListOutput,
    KnowledgeSourceMissingScope,
    KnowledgeSourceParsedLink,
    KnowledgeSourceParseLinksInput,
    KnowledgeSourceParseLinksOutput,
    KnowledgeSourceProbe,
    KnowledgeSourceRateBudget,
    KnowledgeSourceRemoveInput,
    KnowledgeSourceRemoveOutput,
    KnowledgeSourceRepository,
    KnowledgeSourceRevocation,
    KnowledgeSourceRevoked,
    KnowledgeSourceRotateInput,
    KnowledgeSourceRotateOutput,
    KnowledgeSourceSync,
    KnowledgeSourceSyncNowInput,
    KnowledgeSourceSyncNowOutput,
    KnowledgeSourceTableContract,
    KnowledgeSourceTranscription,
    KnowledgeSourceUnshare,
    KnowledgeSourceUpdateInput,
    KnowledgeSourceUpdateOutput,
    KnowledgeSourceWorker,
    ListingDecision,
    MissingScopeFeature,
    ProfilePreview,
    ProposedBoard,
    ReadsAsLabel,
    RetirementCount,
    SourceDecisions,
    SourceExtractor,
    SourceRetirements,
)
from server.knowledge.app import (
    catalog_admin,
    conformance,
    contract_admin,
    contract_view,
    copy_bounds,
    copy_freshness,
    document_rules,
    document_state,
    facet_reads,
    field_masking,
    item_links_write,
    legal_holds,
    link_checks,
    mail_guard,
    mode_advice,
    screening,
    source_access,
    source_draw,
    source_gates,
    source_items_view,
    source_notices,
    source_passes,
    source_probes,
    source_profile,
    source_publication,
    source_tiers,
    source_titles,
    source_unfurl,
    source_unread,
    sources_queue,
    sync_health,
)
from server.knowledge.app.code_readers import readable_repo
from server.knowledge.app.removal_audit import audit_requester
from server.knowledge.app.source_reads_as import (
    READS_AS_PERSON,
    items_named,
    refusal,
    target_counts,
)
from server.knowledge.domain import (
    catalog_card,
    failures,
    kinds,
    modes,
    rate_budget,
    recording_scope,
    reference_rules,
    rolling,
)
from server.knowledge.domain import mail_guard as mail_rules
from server.knowledge.domain import slack as slack_domain
from server.knowledge.domain import source_controls as controls_domain
from server.knowledge.domain import source_exclusions as exclusions
from server.knowledge.domain import source_probe_state as probe_state
from server.knowledge.domain import source_profile as profiles
from server.knowledge.domain import source_worker_schedule as schedule
from server.knowledge.domain import sources as domain
from server.knowledge.domain import store_check as check_domain
from server.knowledge.domain.access_list import DISCOVERABILITY_MIGRATION
from server.knowledge.domain.assigned_source import (
    AssignedSourceConfig,
    AssignedSourceRefused,
    assigned_bound_s,
    assigned_prefix,
    decode_assigned_source,
)
from server.knowledge.domain.contract_choice import CardContract
from server.knowledge.domain.discussion import TurnMap
from server.knowledge.domain.item_links import ExtractorCount
from server.knowledge.domain.kinds import github, github_boards
from server.knowledge.domain.kinds import linear as linear_kind
from server.knowledge.domain.kinds import notion as notion_kind
from server.knowledge.domain.kinds.slack import AUDIENCE_ATTESTATION
from server.knowledge.domain.legal_holds import hold_label
from server.knowledge.domain.mcp_identity import ResourceIdentity
from server.knowledge.domain.mcp_worker_source import (
    HINTED_AT,
    WorkerSourceConfig,
    WorkerSourceRefused,
    decode_worker_source,
    encode_worker_source,
)
from server.knowledge.domain.org_identity import ORG_IDENTITY_MIGRATION
from server.knowledge.domain.removal_request import requester_of
from server.knowledge.domain.slack_archive import ARCHIVE_KINDS
from server.knowledge.domain.source_links import (
    document_addresses,
    is_slack_message_link,
    parse_links,
)
from server.knowledge.domain.source_passes import counts_shown
from server.knowledge.domain.source_push import hint_share
from server.knowledge.domain.source_rules import Rule, RuleSet, parse_rule
from server.knowledge.domain.sources import GroupEvidence, KnowledgeSource
from server.knowledge.domain.sync_health import success_age_s
from server.knowledge.domain.transcripts import parse_time
from server.knowledge.store import catalog as catalog_store
from server.knowledge.store import discussion_turns, pg_source_lock, revocation_queue, source_boards
from server.knowledge.store import document_removals as removals_store
from server.knowledge.store import documents as documents_repo
from server.knowledge.store import held_items as held_store
from server.knowledge.store import link_audits as audit_store
from server.knowledge.store import source_controls as controls_store
from server.knowledge.store import source_exclusions as exclusion_store
from server.knowledge.store import source_governance as gov_store
from server.knowledge.store import source_requests as request_markers
from server.knowledge.store import source_rules as rules_store
from server.knowledge.store import source_unread as unread_store
from server.knowledge.store import sources as store
from server.knowledge.store import store_check as check_store
from server.knowledge.store.source_retirements import REMOVED, Retirement
from server.memory.app import decision_lineage
from server.memory.app.provenance import writer_actor
from server.memory.app.read_receipts import records_receipts
from server.observability import audit, degradations
from server.observability.budget_shape import note_budget_shape
from server.operations.base import Role
from server.settings import settings

if TYPE_CHECKING:
    from server.knowledge.app.source_controls import GovernanceView

log = logging.getLogger(__name__)

_CREDENTIAL_PURPOSE = "knowledge_sources.credential"
# The purpose of a credential in `secret_enc`, which a build without items never reads.
_SECRET_PURPOSE = "knowledge_sources.secret"
# Unreadable links a BAD_LINK message names, at most; the rest are counted.
_LINKS_NAMED = 10  # not a setting: a bound on one message
SOURCES_LEASE_WAIT_S = 5.0  # not a setting: how long a caller waits for a namespace's sources lease
_MIRRORED_REPO = "repo: a mirrored source's documents take no repository tag"
_CARD_AFTER_ADD = (
    "description, tags, item_descriptions, item_tags and authority are set with "
    "knowledge.source.update once the source is added"
)
_NO_KIND_OPTIONS = "kind_options: only a shared source of a native kind takes them"
_RATE_ADMIN = "rate_budget is set by a namespace administrator"
_RATE_CRAWL = (
    "rate_budget applies to a source Loom reads with its own client; a crawl source's "
    "fetches follow its crawl options"
)
_RATE_WORKER = (
    "rate_budget applies to a source Loom reads with its own client or to a source "
    "assigned to a worker; this source is neither"
)
_RATE_ASSIGNED_CLASSES = (
    "rate_budget.classes: a source assigned to a worker has one method class, default; "
    "set declared_rps"
)
_DISCOVERY_ADMIN = "discover_org_wide is set by a namespace administrator"
_DISCOVERY_WORKER = (
    "discover_org_wide applies to a source whose copies the namespace's readers read; a "
    "source worker's own registration keeps its copies for its owner"
)
_RECHECK_ADMIN = "recheck_after_s is set by a namespace administrator"
_PAUSE_ADMIN = "a namespace administrator pauses and resumes a source"
_RECHECK_WORKER = (
    "recheck_after_s applies to a source whose copies the namespace's readers read; a "
    "source worker's own registration keeps its copies for its owner"
)
_RECHECK_PER_ITEM = (
    "recheck_after_s applies to a shared or connected source whose copies are read per "
    "item through each copy's access list, which a live re-read can ask; a crawl's "
    "copies are never re-read live, and a source assigned to a worker bounds its lists "
    "with permission_lag_bound_s instead"
)
_EVIDENCE_WORKER = (
    "group_evidence applies to a source whose copies the namespace's readers read; a "
    "source worker's own registration keeps its copies for its owner"
)
# The days of retirements inspect counts, inside the 120 days a finished removal record
# is kept.
RETIREMENT_WINDOW_DAYS = 30  # not a setting: the answer names it, and no reader tunes it
# The audit row of a check that released a source from `upstream_disabled`: the check op
# is not audited, and the release is a write a person made.
DISABLED_RELEASED_EVENT = "knowledge.source.disabled_released"


def _iso(value: Any) -> str:
    return as_aware_utc(value).isoformat() if isinstance(value, datetime) else ""


def _now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _request_stamp() -> str:
    """A sync request's `requested_at`, to the microsecond with the fraction always
    written: a turn's end clears only the request it read at its start, by equality,
    so two requests of one second must not share a stamp."""
    return utc_now().isoformat(timespec="microseconds")


def _asked(*, full: bool, retry: Sequence[str] = ()) -> dict[str, Any]:
    """A person's sync request, as the change to a sync state: its stamp, the failure
    classes it re-queues with that stamp again (`failures.retry_classes`; none: a full
    request resets every wait), and the hold an empty turn left
    (`domain.prompt_not_before`) cleared, so the request waits the gap only."""
    stamp = _request_stamp()
    return {
        "requested_at": stamp,
        "full": full,
        "request_idle_at": "",
        "retry_classes": list(retry),
        "retry_for": stamp,
    }


def request_over(
    detail: Mapping[str, Any], *, full: bool, retry: Sequence[str] = ()
) -> dict[str, Any] | None:
    """The change a new sync request makes to the request waiting in `detail`; None
    leaves the waiting one as it stands, since a new request never narrows it. With no
    full request waiting (`domain.full_request_waits`: one a running recording walk took
    waits no more), the new request, stamped now (a retry request lists in full). A plain
    full request waiting stands: it resets every wait. A retry request waiting is
    replaced by a plain full request, and by a retry request that names a class it lacks
    with one for both requests' classes, stamped now; any other request leaves it."""
    if not domain.full_request_waits(detail, recording_scope.decoded(detail.get("window_cursor"))):
        return _asked(full=full or bool(retry), retry=retry)
    waiting = set(failures.retry_classes(detail))
    if not waiting:
        return None
    if full and not retry:
        return _asked(full=True)
    if set(retry) <= waiting:
        return None
    return _asked(full=True, retry=sorted(waiting | set(retry)))


def request_for_change(detail: Mapping[str, Any], *, full: bool) -> dict[str, Any]:
    """The sync request a change of the source's configuration makes, which only a turn
    started after it applies (a channel added, a floor moved down): `request_over`'s
    merge, always stamped now, so a turn already running never clears it. A waiting
    request that asks for as much is stamped again as it is, its classes kept."""
    return request_over(detail, full=full) or _asked(
        full=True, retry=failures.retry_classes(detail)
    )


def _person_request(
    detail: Mapping[str, Any], *, full: bool, retry: Sequence[str] = ()
) -> dict[str, Any] | None:
    """`request_over` for a person's request. On a source whose upstream API is turned
    off a request left waiting is stamped again, its `full` and retry classes kept: no
    turn runs meanwhile, and the next pass reads the person's act (`disabled_released`)."""
    change = request_over(detail, full=full, retry=retry)
    if change is None and detail.get("status") == domain.UPSTREAM_DISABLED:
        change = _asked(full=bool(detail.get("full")), retry=failures.retry_classes(detail))
    return change


def release_request(detail: Mapping[str, Any]) -> dict[str, Any]:
    """The sync request a release from `upstream_disabled` adds to `detail`. A request
    already waiting (an update's full request, a retry request) stands with its stamp,
    `full` and `retry_classes`, and only an empty turn's hold is cleared; otherwise a plain
    request."""
    if detail.get("requested_at"):
        return {"request_idle_at": ""}
    return _asked(full=False)


def credential_of(src: KnowledgeSource, *, warn: bool = True) -> str:
    """The source's credential, '' when it no longer opens."""
    if src.credential_mode != "shared":
        return ""  # A connected source never falls back to an ingestion credential.
    if src.secret_enc:
        return unseal(_SECRET_PURPOSE, src.secret_enc, warn=warn)
    return unseal(_CREDENTIAL_PURPOSE, src.credential_enc, warn=warn)


async def credential_for(src: KnowledgeSource, *, deadline: float) -> Credential:
    """A connected row selects only its exact owner and generation, never shared auth."""
    if src.credential_mode == "connected":
        from server.knowledge.app.connected_accounts import checked_for

        return await checked_for(src, deadline=deadline)
    if src.credential_mode != "shared":
        raise ValidationError(
            "the source credential mode is unavailable", code="CREDENTIAL_REFUSED"
        )
    return credential_of(src)


def _require_sealable(credential: str) -> None:
    """NO_ROOT_SECRET before a probe when this deployment cannot store a credential."""
    seal(_CREDENTIAL_PURPOSE, credential)


def _with_credential(src: KnowledgeSource, credential: str) -> KnowledgeSource:
    """`src` with `credential` sealed where its storage rule puts it."""
    if domain.id_list_config(src) is not None:
        return dataclasses.replace(
            src, credential_enc=seal(_CREDENTIAL_PURPOSE, credential), secret_enc=""
        )
    return dataclasses.replace(src, credential_enc="", secret_enc=seal(_SECRET_PURPOSE, credential))


def _stored_options(kind: str, items: list[dict[str, Any]], include: list[str]) -> dict[str, Any]:
    """The config a source of `items` stores: a `gdrive` source's `include`, checked
    against its filters; nothing for the other kinds."""
    if kind != "gdrive":
        return {}
    domain.check_filters(items, include)
    return {"include": include}


def sent_options(given: KnowledgeSourceKindOptions | None) -> dict[str, Any]:
    """The kind options a call sets: each one sent with a value (null keeps the stored one)."""
    return given.model_dump(exclude_none=True) if given is not None else {}


def options_shown(src: KnowledgeSource, *, shown: bool = True) -> dict[str, Any]:
    """An answer's `kind_options` and `author_tag_types`: None for a source that takes no
    options and for a caller not `shown` the items."""
    opts = kinds.entry_options(src) if shown else None
    if opts is None:
        return {"kind_options": None, "author_tag_types": None}
    return {
        "kind_options": KnowledgeSourceKindOptions(**opts),
        "author_tag_types": sorted(kinds.author_types(src)),
    }


def _private_sent(options: KnowledgeSourceKindOptions | None) -> bool:
    """Whether a call sends a Slack source's `private_channels` option."""
    return options is not None and options.private_channels is not None


def _items_of(
    kind: str,
    items: list[dict[str, Any]],
    links: list[str],
    prefix: str = "",
    held: KnowledgeSource | None = None,
    *,
    private: bool = False,
) -> list[dict[str, Any]]:
    """`items` and the items `links` name, checked, a refusal naming the fields they
    came in (`<prefix>items`, `<prefix>links`); BAD_LINK names the first links that
    name none or one of another kind, and counts the rest. A link to something `held`
    holds takes the held form (a recursive folder, a drive at its root); an item given
    for the same thing wins over the link. A Slack source of private channels
    (`private`) takes their ids as items."""
    given = domain.parse_items(kind, items, f"{prefix}items", private=private) if items else []
    linked: list[dict[str, Any]] = []
    unread: list[str] = []
    for parsed in parse_links(links):
        if parsed.unreadable:
            unread.append(f"{domain.shown(parsed.link)}: {parsed.unreadable[:100]}")
        elif parsed.kind != kind:
            unread.append(f"{domain.shown(parsed.link)}: a {parsed.kind} link, not {kind}")
        else:
            linked.append(parsed.item)
    if unread:
        more = f"; and {len(unread) - _LINKS_NAMED} more" if len(unread) > _LINKS_NAMED else ""
        message = f"unreadable {prefix}links: " + "; ".join(unread[:_LINKS_NAMED]) + more
        raise ValidationError(message, code="BAD_LINK")
    if held is not None:
        linked = _as_held(held, linked)
    keys = {domain.item_key(i) for i in given}
    return domain.unique_items(given + [i for i in linked if domain.item_key(i) not in keys])


def _without_drive_folders(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`items` less each folder a shared drive of its id is given beside: the drive reads
    all the folder does."""
    drives = {i["id"] for i in items if i["type"] == "shared_drive"}
    return [i for i in items if not (i["type"] == "folder" and i.get("id") in drives)]


def _require_count(kind: str, items: list[dict[str, Any]], fields: list[str]) -> None:
    """BAD_CONFIG naming `fields` when `items` name more than a source of `kind` holds; a
    lower bound before short ids are resolved (`domain.check_item_counts`)."""
    domain.check_item_counts(kind, items, " and ".join(fields))


# A tracker source's data sets are each team's, or the workspace's.
_TRACKER_INCLUDE = (
    "include: a tracker source's data sets are set per team: send the team again with them "
    "(--item team:<key> --include <data sets>, or the item's include)"
)


def _include(include: list[str] | None, kind: str) -> list[str] | None:
    if include is None:
        return None
    if kind == "linear":
        raise BadConfigError(_TRACKER_INCLUDE, reason="include")
    if kind != "gdrive":
        raise BadConfigError("include: a gdrive source's option")
    return domain.parse_include(include)


async def _require_customer_requests(
    org: str, namespace: str, kind: str, items: Sequence[Mapping[str, Any]]
) -> None:
    """A tracker item that names customer requests goes only to a restricted namespace;
    a classification that cannot be read refuses."""
    if kind != "linear" or not any(
        i.get("type") in ("team", "workspace") and "customer_requests" in domain.item_data_sets(i)
        for i in items
    ):
        return
    try:
        restricted = await namespace_classification.is_restricted(org, namespace)
    except ClassificationUnavailable:
        raise BackendUnavailableError("namespace classification unavailable; retry") from None
    if not restricted:
        raise BadConfigError(
            "include customer_requests: only on a restricted namespace",
            reason="namespace_not_restricted",
        )


def _registration(
    input: KnowledgeSourceAddInput, kind: str, sent: list[str]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The config and items an add registers, from its config or its items and links
    (the fields `sent`)."""
    if input.config is None and not sent:
        raise BadConfigError("give config, or items or links")
    if input.config is not None and sent:
        raise BadConfigError("config takes no items or links")
    include = _include(input.include, kind)
    if input.config is not None:
        if include is not None:
            raise BadConfigError("with config, give include inside it")
        config = domain.parse_config(kind, input.config)
        return domain.options_in(kind, config), domain.items_from_config(kind, config)
    if kind == "recording":
        raise BadConfigError("a recording source takes config, not items")
    private = kind == "slack" and _private_sent(input.kind_options)
    items = _without_drive_folders(
        _items_of(kind, input.items or [], input.links or [], private=private)
    )
    if not items:
        raise BadConfigError(f"{' and '.join(sent)}: {domain.item_bounds(kind)}")
    domain.require_propose_patterns(items, "items")
    _require_count(kind, items, sent)
    if kind == "linear":
        domain.check_tracker_items(items, credential_mode=input.credential_mode)
    elif kind == "notion":
        domain.notion_item_rules(items, credential_mode=input.credential_mode)
    return _stored_options(kind, items, include or list(domain.GDRIVE_DEFAULT_INCLUDE)), items


async def _probe_new(
    input: KnowledgeSourceAddInput,
    kind: str,
    items: list[dict[str, Any]],
    config: dict[str, Any],
    backfill_days: int,
    *,
    private: bool = False,
) -> tuple[
    KnowledgeSourceProbe, list[dict[str, Any]], dict[str, Any], dict[str, Any], source_probes.Probe
]:
    """A new source's probe, its items and config as stored, the sync state it starts
    with (a slack source's channels stamped and its workspace in its config), and what
    the probe found as it found it. A slack source of private channels (`private`) is
    probed as one."""
    if kind != "slack":
        # A recording probe reads the config as sent, so a user it refuses is named by the
        # index the request gave it; every add of the kind sends one.
        probed = input.config if kind == "recording" and input.config is not None else config
        # An attestation, if any, is the call's own: it covers every private repository.
        attested = bool(input.kind_options and input.kind_options.private_repositories_attested)
        rules = bool(input.kind_options and input.kind_options.board_rules)
        probed = _probe_options(kind, probed, attested, projects_read=rules)
        found, checked, items = await _probed(kind, items, probed, input.credential)
        return _sample_answer(found, checked, kind, items), items, config, {}, found
    from server.knowledge.app import slack_sources

    probe, config, found = await slack_sources.probe_for_add(
        items, backfill_days, input.credential, private=private
    )
    items = slack_sources.stamp(items, utc_now())
    state = slack_sources.initial_state(
        items, found, config, mining=slack_sources.add_mining(input)
    )
    return probe, items, config, state, found


async def _probe_items(
    kind: str,
    items: list[dict[str, Any]],
    config: dict[str, Any],
    credential: Credential,
    suffix: str = "",
) -> tuple[KnowledgeSourceProbe, list[dict[str, Any]]]:
    """`_probed`, the probe as an op answers it."""
    found, checked, items = await _probed(kind, items, config, credential, suffix)
    return _sample_answer(found, checked, kind, items), items


async def _probed(
    kind: str,
    items: list[dict[str, Any]],
    config: dict[str, Any],
    credential: Credential,
    suffix: str = "",
) -> tuple[source_probes.Probe, list[dict[str, Any]], list[dict[str, Any]]]:
    """Probe the sample of `items` (`source_probes.sample`); what it found, the items it
    checked, and `items` as the store names them, each once (a recursive folder the probe
    found is a shared drive's root becomes that drive). A refusal about one item ends with
    `suffix`. A page store source's excluded data sources are checked within the probe's
    bound, and are none of the items it samples."""
    checked = source_probes.sample(items, kind)
    excluded = domain.item_ids(items, "exclude_data_source")
    with _store_refusals(suffix):
        found = await source_probes.probe(
            kind, config, credential, items=checked, excluded=excluded
        )
    if refused := _scope_refusal(found):
        raise refused
    if found.trashed:
        message = f"the source could not be listed: file {found.trashed[0]}: in the trash"
        raise ValidationError(f"{message}; restore it first{suffix}", code="SOURCE_UNREACHABLE")
    if found.foreign:
        fid, mime = next(iter(found.foreign.items()))
        message = f"file {fid}: {domain.unread_file_note(mime)}"
        raise BadConfigError(message + suffix)
    if found.items:
        items = domain.unique_items(items[: len(items) - len(checked)] + found.items)
    return found, checked, items


def _sample_answer(
    found: source_probes.Probe,
    checked: list[dict[str, Any]],
    kind: str,
    items: list[dict[str, Any]],
) -> KnowledgeSourceProbe:
    """What a probe of the `checked` sample of a source's `items` found, weighed against
    the items a probe samples from (`domain.probed_items`)."""
    return _probe_answer(found, len(checked), len(domain.probed_items(kind, items)))


def _scope_refusal(found: source_probes.Probe) -> BadConfigError | None:
    """The refusal of a recording probe that found a person the store does not know, an
    account scope's credential that cannot list its users, or an account with more active
    users than a source may read; None for any other probe."""
    return (
        source_probes.unknown_user_refusal(found)
        or source_probes.users_scope_refusal(found)
        or source_probes.too_many_users_refusal(found)
    )


def _probe_answer(found: source_probes.Probe, checked: int, of: int) -> KnowledgeSourceProbe:
    """What a probe of `checked` of a source's `of` items found, as an op answers it."""
    return KnowledgeSourceProbe(
        documents=found.documents,
        more=found.more,
        sample=found.sample,
        checked=checked,
        sampled=checked < of,
        # A slack probe's channels, in item order, with what Slack answered of each.
        channels=[
            KnowledgeSourceChannel(id=i, name=found.names.get(i, ""), status=status)
            for i, status in found.statuses.items()
        ],
        participants=found.participants,
        missing_scope=found.missing_scope,
        missing_scopes=[
            KnowledgeSourceMissingScope.model_validate(m) for m in found.missing_scopes
        ],
        users=found.users,
        users_estimated=found.users_estimated,
        repositories=[KnowledgeSourceRepository(**r) for r in found.repositories],
        checks=[
            KnowledgeSourceCheck(name=c.name, outcome=c.outcome, detail=c.detail)
            for c in found.checks
        ],
    )


def _mode_check(src: KnowledgeSource) -> KnowledgeSourceCheck:
    """The last line of a github check: the mode the source reads at as its kind's proven
    words and its terms allow (`modes.mode`), before any choice of an admin's."""
    standing = contract_view.standing(src, {}, CardContract())
    rung = min((m.computed for _, _, m in standing.data_sets), key=modes.rung_key)
    if rung.name == "index":
        detail = "Index: every issue is copied and kept current"
        return KnowledgeSourceCheck(name="mode", outcome="passed", detail=detail)
    shown = catalog_card.rung_text(rung).capitalize()
    detail = f"{shown}: below index, so issues are not all copied and kept current"
    return KnowledgeSourceCheck(name="mode", outcome="attention", detail=detail)


def _probe_options(
    kind: str,
    config: dict[str, Any],
    attested: bool | Collection[int],
    *,
    projects_read: bool = False,
) -> dict[str, Any]:
    """`config` as a probe of the kind's items reads it: a github source's with the private
    repositories a person `attested` (GitHub's ids, or True for every one the call attests),
    the only private ones its sample may read (`source_probes.GITHUB_ATTESTED`), and
    whether it needs the projects read for board rules or for boards on items the probe
    does not read (`source_probes.GITHUB_PROJECTS_READ`)."""
    if kind != "github":
        return config
    return {
        **config,
        source_probes.GITHUB_ATTESTED: attested,
        source_probes.GITHUB_PROJECTS_READ: projects_read,
    }


def _private(probe: KnowledgeSourceProbe) -> list[KnowledgeSourceRepository]:
    """The private repositories a github probe found."""
    return [r for r in probe.repositories if r.private]


def _require_attested(
    attested: bool,
    private: Sequence[KnowledgeSourceRepository],
    checks: Sequence[KnowledgeSourceCheck],
) -> None:
    """BAD_CONFIG (reason private_not_attested) naming each of `private`, unless a person
    `attested` in this call that the namespace's readers are their intended audience. Its
    `checks` are the probe's lines up to the private repositories' one, which reads
    refused."""
    if attested or not private:
        return
    names = [r.repository for r in private]
    refused = KnowledgeSourceCheck(
        name="private_repositories", outcome="refused", detail=source_probes.private_detail(names)
    )
    reached = list(itertools.takewhile(lambda c: c.name != refused.name, checks))
    raise BadConfigError(
        "private repositories need a person's attestation that this namespace's "
        "readers are their intended audience: " + ", ".join(names),
        reason="private_not_attested",
        repositories=names,
        checks=[c.model_dump() for c in (*reached, refused)] if checks else [],
    )


def _attestation(options: dict[str, Any], probe: KnowledgeSourceProbe) -> dict[str, Any]:
    """A github source's kind `options` once its `probe` answered: the attestation given in
    this call completed with the private repositories it covers (`github.attestation`).
    BAD_CONFIG (reason private_not_attested) when none was given and the probe found one."""
    private = _private(probe)
    given = github.attested(options)
    _require_attested(given, private, probe.checks)
    if not given:
        return options
    key = github.PRIVATE_REPOSITORIES_ATTESTED.key
    return {
        **options,
        key: github.attestation(options[key], ((r.id, r.repository) for r in private)),
    }


def _options_probed(
    input: KnowledgeSourceAddInput, kind: str, options: dict[str, Any], probe: KnowledgeSourceProbe
) -> dict[str, Any]:
    """A new source's kind options once its probe answered: a github source's attestation
    completed with what it covers, or the add refused while a private repository needs
    one. A dry run is answered either way, with each repository's `private`, so the
    attestation can be asked."""
    if kind != "github" or input.dry_run:
        return options
    return _attestation(options, probe)


async def _attested_update(
    src: KnowledgeSource,
    sent: Mapping[str, Any],
    options: dict[str, Any],
    plan: _UpdatePlan | None,
) -> tuple[dict[str, Any], KnowledgeSourceProbe | None]:
    """The attestation a github source's update stores, as `{key: value}` ({} when it
    stores none), and the probe of the repositories it covers (None without one). A
    repository the update adds or changes that the probe finds private needs an
    attestation given in this call unless the stored one covers it: a stored one covers
    the repositories it was given for, by GitHub's id. One given covers the private
    repositories the source holds after the update, all of which are probed for it (the
    plan probed none: `_update`)."""
    key = github.PRIVATE_REPOSITORIES_ATTESTED.key
    if key not in sent:
        covered = github.attested_ids(src.kind_options)
        found = _private(plan.probe) if plan is not None else []
        checks = plan.probe.checks if plan is not None else []
        _require_attested(False, [r for r in found if r.id not in covered], checks)
        return {}, None
    items = (
        _updated(src, plan.added, plan.removed, plan.include).source.items
        if plan is not None
        else src.items
    )
    probed = _probe_options(src.kind, src.config, True)
    probe, _ = await _probe_items(src.kind, items, probed, _stored_credential(src))
    return {key: _attestation(options, probe)[key]}, probe


def _attestation_audit(
    kind_options: KnowledgeSourceKindOptions | None, answer: Any
) -> dict[str, Any]:
    """Which private repositories a person attested in the call, by the hash the source
    stores, over those the answer's probe found; the row's time is when. Never a
    repository's name. {} when the call attested none."""
    if kind_options is None or not kind_options.private_repositories_attested:
        return {}
    found = (answer.get("probe") or {}).get("repositories") or []
    covered = github.attested_sha256((r["id"], r["repository"]) for r in found if r["private"])
    return {"private_repositories_attestation": {"sha256": covered}}


async def place_refusal(org: str, namespace: str) -> ValidationError | None:
    """Why `namespace` takes no source, or None. A person's own place (PERSONAL_NAMESPACE):
    a user erasure erases what the person wrote there, and a source's documents are the
    sync worker's, so they would stay. A namespace whose directory row is inactive, or a
    collection the tree no longer holds (NAMESPACE_INACTIVE): the sync skips it and no
    delete reaches it."""
    # Through identity's app layer (the package contract allows no cross-plane store
    # import), imported here since server.identity.app.namespace imports this module.
    from server.identity.app.collections import in_tree

    row = await store.directory_row(org, namespace)
    if is_personal_namespace(namespace, claimed_at_signup=row.claimed_at_signup):
        return ValidationError(
            f"{namespace!r} is a person's own collection or namespace and holds no "
            "document source; register it on a shared one",
            code="PERSONAL_NAMESPACE",
        )
    gone = is_collection(namespace) and not await in_tree(org, namespace)
    if gone or row.inactive:
        return ValidationError(
            f"{namespace!r} is not an active namespace", code="NAMESPACE_INACTIVE"
        )
    return None


def is_personal_namespace(namespace: str, *, claimed_at_signup: bool) -> bool:
    """Whether `namespace` is a person's own place: a name of that form, or a namespace
    claimed at signup, whose directory row names the namespace itself as its owner. The
    caller holds that row, stored or about to be written, and says what it shows."""
    return is_own_namespace(namespace) or claimed_at_signup


async def _require_no_erasure(org: str, namespace: str, *, ch: Any = None) -> None:
    """Refuse a new source while an erasure of the namespace will still run: its first step
    may have read the sources already, so what a later source wrote would outlast it."""
    # Imported here: the erasure saga imports this module.
    from server.erasure.app import ledger_reads
    from server.erasure.domain.scopes import may_cover

    for row in await ledger_reads.open_namespace_erasures(org, ch=ch):
        if may_cover(str(row["scope_type"]), str(row["scope_value"]), namespace):
            raise ErasureRunningError(
                f"an erasure of {namespace!r} will still run; change its sources once it finishes"
            )


async def _require_source_namespace(org: str, namespace: str) -> None:
    if refusal := await place_refusal(org, namespace):
        raise refusal


def _require_self_service() -> None:
    """Refuse an op that takes a member's credential while the operator has turned
    self-service document sources off, before any probe or write."""
    if not settings.knowledge_source_self_service_enabled:
        raise ValidationError(
            "adding a document source or rotating its credential is off on this "
            "deployment (LOOM_KNOWLEDGE_SOURCE_SELF_SERVICE_ENABLED); ask the operator",
            code="SELF_SERVICE_OFF",
        )


def _require_kind(kind: str) -> None:
    if kind not in domain.KINDS:
        raise ValidationError(
            f"kind {domain.shown(kind)} is not served; one of: {', '.join(domain.KINDS)}",
            code="BAD_KIND",
        )


async def _source_or_404(org: str, namespace: str, name: str) -> KnowledgeSource:
    src = await store.get_source(org, namespace, domain.normalize_name(name))
    if src is None:
        raise domain.source_not_found(namespace, name)
    return src


async def fresh_under_lease(src: KnowledgeSource, op: str) -> KnowledgeSource:
    """`src` read again under the sources lease its caller holds. A source removed and
    added again under its name since `src` was read raises SourceReplacedError, so a
    change meant for `src` is never written to another source: the caller calls `op`
    again for the current one."""
    with sequential_reads():
        fresh = await _source_or_404(src.org, src.namespace, src.name)
    if fresh.source_id != src.source_id:
        raise SourceReplacedError(
            f"source {src.name!r} was removed and added again; call "
            f"{op} again for the current source"
        )
    return fresh


def _require_served(src: KnowledgeSource) -> None:
    """This build's ops serve sources shown to every reader of the namespace, a slack or
    tracker source of private channels or teams kept for their members, and a recording
    source whose meetings are kept for their attendees; its sync worker writes a mirrored
    `gdrive` one into the mirror (`mirror_synced`), and a later build serves it."""
    if not (
        domain.served(src)
        or domain.slack_mirrored(src)
        or domain.linear_mirrored(src)
        or domain.recording_mirrored(src)
    ):
        raise ValidationError(
            f"source {src.name!r} is not served by this server yet (access "
            f"{src.access!r}); retry once the deployment's upgrade completes",
            code="SOURCE_NOT_SERVED",
        )


async def require_source_admin(
    org: str,
    namespace: str,
    refused: str = "a namespace administrator is required for a shared source",
) -> None:
    if not await authz.row_in_scope(org, namespace, Role.ADMIN):
        raise await authz.scope_refusal(refused, Role.ADMIN, org, namespace)


_PRIVATE_TEAMS_FIXED = "private_teams: set when the source is added; add a new source to change it"
_PRIVATE_TEAMS_UNATTESTED = (
    "private_teams access namespace: needs private_teams_attested, which a person gives in "
    "the dashboard (Add a source, Private teams) or with loom knowledge source add "
    "--namespace <ns> --name <source> --private-teams-attested"
)


def _require_team_options(items: Sequence[Mapping[str, Any]], options: Mapping[str, Any]) -> None:
    """A tracker source's lifecycle options (`options`, as sent) on a source of team or
    workspace `items` alone, whose turn reads teams (`kinds.items_take`); BAD_CONFIG
    naming the first one sent to a source of project items."""
    specs = (kinds.option_spec("linear", k) for k in options)
    if sent := next((o.key for o in specs if o and not kinds.items_take(o, items)), None):
        raise BadConfigError(
            f"kind_options.{sent}: a linear source of team or workspace items takes it",
            reason="kind_options",
        )


def _require_private_teams(items: Sequence[Mapping[str, Any]], options: Mapping[str, Any]) -> None:
    """A tracker add's private-team options (`options`, parsed), before any tracker
    request: member access is added only with sign-in and mirrored sources on, since its
    copies live in the namespace's mirror; namespace access carries a person's
    attestation, and an attestation goes with namespace access alone."""
    _require_team_options(items, options)
    access = domain.private_access("linear", options)
    if access == "members" and (
        refused := mirror_refusal(
            "member access to private teams", without_sign_in=MEMBERS_NEED_AUTH
        )
    ):
        raise refused
    attested = "private_teams_attested" in options
    if access == "namespace" and not attested:
        raise BadConfigError(_PRIVATE_TEAMS_UNATTESTED, reason="private_teams_not_attested")
    if attested and access != "namespace":
        raise BadConfigError(
            "private_teams_attested goes with private_teams access namespace",
            reason="private_teams_attested",
        )


# What a member-access add answers on a deployment without sign-in (`mirror_refusal`).
MEMBERS_NEED_AUTH = "members_need_auth"


def mirror_refusal(what: str, *, without_sign_in: str = "") -> BadConfigError | None:
    """Why this deployment refuses `what`, a source or an assignment whose copies live in
    its namespace's mirror, or None where it takes it: with mirrored sources off it is
    refused (`mirrored_sources_off`), and without sign-in too where `without_sign_in` names
    the reason, since a mirror's copies are read only by a reader who signed in. A kept
    source's copies are read while sign-in is on, whatever the setting says. Each add,
    update and assignment that needs a mirror reads it, and so do the list's
    `linear_private_team_members` and `slack_private_channel_members`."""
    if without_sign_in and not settings.auth_actually_required():
        return BadConfigError(
            f"{what} needs sign-in; this deployment runs without auth", reason=without_sign_in
        )
    if not settings.knowledge_mirrored_sources_enabled:
        return BadConfigError(
            f"{what} needs the namespace's mirror, and mirrored sources are off on this "
            "deployment (knowledge_mirrored_sources_enabled)",
            reason=domain.REASON_MIRRORED_SOURCES_OFF,
        )
    return None


def _update_options(src: KnowledgeSource, sent: Mapping[str, Any]) -> dict[str, Any]:
    """The kind options an update leaves `src` with: `sent` parsed over the stored ones,
    a tracker source's private-team options refused first. Its lifecycle options are
    checked on the items the update leaves (`_commit_update`)."""
    if src.kind == "linear":
        _require_private_teams_unchanged(sent)
    return kinds.parse_kind_options(src.kind, sent, prior=src.kind_options)


def _require_private_teams_unchanged(sent: Mapping[str, Any]) -> None:
    """A tracker update never sets a private-team option: both are fixed at add, and the
    attestation is withdrawn by removing the source."""
    if "private_teams" in sent:
        raise BadConfigError(_PRIVATE_TEAMS_FIXED, reason="access_fixed")
    if "private_teams_attested" in sent:
        raise BadConfigError(linear_kind.WITHDRAW_HINT, reason="access_fixed")


def _require_native(src: KnowledgeSource) -> None:
    if domain.is_worker_source(src):
        raise ValidationError(
            f"source {src.name!r} is a worker source, which this operation does not manage; "
            "retrying does not change that",
            code="SOURCE_WORKER_OWNED",
        )


@contextlib.contextmanager
def _store_refusals(suffix: str = "", about: Mapping[str, str] | None = None) -> Iterator[None]:
    """A probe's or a lookup's refusal, as the op answers it; one about an item ends with
    `suffix`, or when `about` is given with what it names for that item, either carrying
    its own separator. An upstream that answered its API is turned off is refused
    SOURCE_UNREACHABLE with reason `upstream_disabled`, never as a refused credential; a
    credential that lacks a read an option needs, BAD_CONFIG with what it lacks."""
    with _vendor.watching():
        try:
            yield
        except source_probes.PermissionMissing as e:
            raise BadConfigError(str(e), **e.detail) from None
        except source_probes.CredentialRefused as e:
            if (off := _vendor.disabled()) is not None:
                raise _disabled_refusal(off) from None
            raise ValidationError(
                f"the source refused the credential: {e}", code="CREDENTIAL_REFUSED", **e.detail
            ) from None
        except source_probes.SourceUnreachable as e:
            if (off := _vendor.disabled()) is not None:
                raise _disabled_refusal(off) from None
            end = (suffix if about is None else about.get(e.item_id, "")) if e.item_id else ""
            message = f"the source could not be listed: {e}"
            raise ValidationError(message + end, code="SOURCE_UNREACHABLE", **e.detail) from None


def _disabled_words(reason: str) -> str:
    """What every answer says of an upstream that answered `reason`, that its API is
    turned off."""
    return f"{domain.disabled_error(reason)}. {domain.DISABLED_ACTION}"


def _disabled_refusal(reason: str) -> ValidationError:
    """A request's refusal when its upstream answered `reason`, that its API is turned
    off: the credential works."""
    return ValidationError(
        _disabled_words(reason), code="SOURCE_UNREACHABLE", reason=domain.UPSTREAM_DISABLED
    )


def _answered_include(src: KnowledgeSource) -> list[str]:
    """`include` as the ops answer it: a folder source's file kinds, the data sets a
    tracker source's team and workspace items read between them, [] for any other."""
    if src.kind == "gdrive":
        return domain.include_in(src.config)
    return list(domain.data_sets(src))


def _sync(src: KnowledgeSource, state: dict[str, str] | None) -> KnowledgeSourceSync:
    """The sync state the namespace's readers are shown, the held files as
    `_held_as_read` serves them."""
    return KnowledgeSourceSync(
        **_held_as_read(domain.sync_shown(src, (state or {}).get("detail", "")))
    )


def _state_detail(state: Mapping[str, str] | None) -> dict[str, Any]:
    """The `detail` of a source's stored sync state as a JSON object; {} without one."""
    return domain.json_object((state or {}).get("detail", ""))


async def sync_detail(src: KnowledgeSource) -> dict[str, Any]:
    """The `detail` of the source's stored sync state without its maps, read
    sequentially; {} without one."""
    with sequential_reads():
        states = await store.read_states(src.org, src.namespace, {src.name: src.source_id})
    return _state_detail(states.get(src.name))


def _participants(detail: dict[str, Any]) -> dict[str, Any]:
    """`participants`, `missing_scope` and `missing_scopes` as the source's last sync pass
    found its credential, from its sync-state `detail`; none before the first. A stored
    `missing_scopes` entry this build does not read is left out."""
    found = detail.get("participants")
    if not isinstance(found, dict) or found.get("state") not in ("available", "unavailable"):
        return {}
    stored = detail.get("missing_scopes")
    return {
        "participants": str(found["state"]),
        "missing_scope": str(found.get("missing_scope") or ""),
        "missing_scopes": [
            KnowledgeSourceMissingScope(feature=m["feature"], scope=str(m.get("scope") or ""))
            for m in (stored if isinstance(stored, list) else ())
            if isinstance(m, dict) and m.get("feature") in get_args(MissingScopeFeature)
        ],
    }


async def _table_contract(
    src: KnowledgeSource,
    assignment: AssignedSourceConfig | None,
    detail: dict[str, Any],
    viewer: _WorkerViewer,
) -> KnowledgeSourceTableContract | None:
    """The table contract the source's last turn reported, from its sync-state `detail`,
    while the source is assigned (`assignment`, `_assignment`) on the profile that turn
    ran: None for any other source, for a report of an earlier profile and before the
    first. A failed check and its detail name the owner's columns and grants, so only a
    namespace admin is shown them."""
    stored = detail.get("table_contract")
    if (
        assignment is None
        or not isinstance(stored, dict)
        or stored.get("profile_digest") != assignment.profile_digest
    ):
        return None
    kit = stored.get("kit")
    kit = kit if isinstance(kit, dict) else {}
    shown = bool(kit) and not kit.get("passed") and await viewer.admin(src)
    try:
        return KnowledgeSourceTableContract(
            contract=stored["contract"],
            kind=stored["kind"],
            access=stored["access"],
            deletion_mode=stored["deletion_mode"],
            permission_lag_s=stored.get("permission_lag_s"),
            checked_at=stored.get("at", ""),
            kit_passed=kit.get("passed") if kit else None,
            kit_check=kit.get("check", "") if shown else "",
            kit_detail=kit.get("detail", "") if shown else "",
        )
    except (KeyError, pydantic.ValidationError):
        return None


def _held_as_read(shown: dict[str, Any]) -> dict[str, Any]:
    """`shown`, a sync block's fields, with its held files as the request may read them.
    A token narrowed below the namespace reads their addresses, suites and hashes, never
    a state or a count, as in the refusal of a write a suite holds."""
    if not shown.get("checks_held") or not request_narrowed():
        return shown
    withheld = {"state", "passed", "failed", "unavailable", "drifted"}
    held = [{k: v for k, v in entry.items() if k not in withheld} for entry in shown["checks_held"]]
    return {**shown, "checks_held": held}


def _access_rule(
    src: KnowledgeSource, *, items_shown: bool, assignment: AssignedSourceConfig | None = None
) -> KnowledgeSourceAccessRule:
    """Who reads `src`'s copies, as list, inspect and add answer it. `later_matches`
    follows from the items, so only a caller shown them (`items_shown`) gets it. An
    assigned source's follows from its `assignment`'s selection (`_assignment`): it lists
    a container (`listed`) or reads the documents it names. A source worker's registration
    names exact resources and no mode adds one, so its answer is false for every reader.
    A mirrored assignment also answers the bound every read applies to a copy's list, and
    whether its own is above the deployment's cap, which applies instead. A source that
    takes a recheck age (`domain.takes_recheck`) answers it, and any other None."""
    rule = domain.access_rule(
        src,
        auth_on=settings.auth_actually_required(),
        mirrors_on=bool(settings.knowledge_mirrored_sources_enabled),
        team_reads_on=bool(settings.knowledge_source_worker_team_reads_enabled),
        copies_on=bool(settings.knowledge_source_worker_copies_enabled),
    )
    later_matches = None
    stated = rule.reader_policy != domain.POLICY_NOT_STATED
    if stated and domain.is_worker_source(src) and not domain.is_assigned(src):
        later_matches = False
    elif stated and items_shown:
        later_matches = (
            assignment is not None and assignment.selection == "listed"
            if domain.is_assigned(src)
            else domain.takes_later_matches(src.kind, src.items)
        )
    bound: int | None = None
    capped = False
    if assignment is not None and src.access == domain.MIRRORED_ACCESS:
        bound = assigned_bound_s(assignment)
        # The bound read is the cap exactly when the source's own is above it.
        capped = (assignment.permission_lag_bound_s or 0) > bound
    return KnowledgeSourceAccessRule(
        reader_policy=rule.reader_policy,
        reason=rule.reason,
        stores_copy=rule.stores_copy,
        later_matches=later_matches,
        limits=list(rule.limits),
        permission_lag_bound_s=bound,
        capped=capped,
        recheck_after_s=src.recheck_after_s if domain.takes_recheck(src) else None,
    )


def _assignment(
    src: KnowledgeSource, detail: dict[str, Any]
) -> tuple[dict[str, Any], AssignedSourceConfig | None]:
    """What list and inspect show every reader of the namespace of a source assigned to
    a worker subject, which holds no private detail (its items, who syncs it, through
    which reader with which options as its sync-state `detail` holds them, who manages
    it, and the key range its copies are stored under), and the stored assignment. ({},
    None) for any other row."""
    try:
        config, items = decode_assigned_source(src)
    except AssignedSourceRefused:
        return {}, None
    shown = {
        "items": [{"id": item.id} for item in items],
        "worker_subject": src.worker_subject,
        "reader": config.reader,
        "reader_options": schedule.reader_options(detail),
        "managed_by": src.registrant_subject,
        "max_documents": config.max_documents,
        # The start of every address the worker's upload writes (`assigned_uri`).
        "uri_prefix": assigned_prefix(src.source_id),
    }
    return shown, config


def _own_assignment(
    src: KnowledgeSource, config: AssignedSourceConfig | None
) -> KnowledgeSourceAssignment | None:
    """The assignment's fields inspect answers to the subject that assigned the source,
    which wrote them; None for any other caller and with sign-in off."""
    auth = current_auth()
    if config is None or auth is None or auth.subject != src.registrant_subject:
        return None
    return KnowledgeSourceAssignment(
        ref=config.ref,
        generation=config.generation,
        profile_digest=config.profile_digest,
        selection=config.selection,
        changed_since=config.changed_since,
    )


def assigned_interval(config: AssignedSourceConfig, *, access: str) -> int:
    """Seconds between the turns of a source assigned to a worker subject: a mirrored
    one's at the sync interval, since each turn reads every access list again."""
    if access == domain.MIRRORED_ACCESS:
        return int(settings.knowledge_source_sync_interval_seconds)
    return schedule.interval_seconds(
        selection=config.selection,
        changed_since=config.changed_since,
        sync_interval=int(settings.knowledge_source_sync_interval_seconds),
        full_interval=int(settings.knowledge_source_sync_full_interval_seconds),
    )


def assigned_full_interval(src: KnowledgeSource) -> int:
    """Seconds between the full listings of a source assigned to a worker subject: 0 for
    a mirrored one, whose every turn lists everything, so every list is read again. A
    push source's turns do not read it: they list everything only on a full request
    (`source_push_turns.periodic`)."""
    if src.access == domain.MIRRORED_ACCESS:
        return 0
    return int(settings.knowledge_source_sync_full_interval_seconds)


# What every reader of the namespace is not shown of a mirrored assignment's sync: the
# counts of its turns and of its copies, which describe documents only the readers each
# copy's list admits may know of, as a native mirrored source's counts are shown to none.
_MIRRORED_COUNTS = (
    "documents_seen",
    "changed",
    "removed",
    "unconverted",
    "unconverted_reasons",
    "failed_reasons",
    "absent_held",
    "copies",
    "reader_stats",
    "dropped_elements",
    "fields",
    "links_invalid",
    "links_capped",
    "links_refused",
    "facets_dropped",
    "pending_transcription",
    *schedule.OBJECT_COUNTS,
)


def _assigned_sync(
    src: KnowledgeSource, detail: dict[str, Any], now: datetime
) -> KnowledgeSourceSync:
    """The sync block of a source assigned to a worker subject, from its sync-state
    `detail`, shown to every reader of the namespace: its turn's state holds counts,
    codes and, for a put a required suite holds, the copy's address, the hash of its
    text and the suite's name; never a document's id, title, link or text. The held puts
    are listed as a synced source's held files are (`domain.checks_held_shown`,
    `_held_as_read`). `now` is the one time a request compares every source with. A
    source whose copies are withheld at `now` with their deletion still ahead answers
    `copies_withheld` 0, for its caller to set to the copies the source holds; a mirrored
    one never does, and shows none of its counts (`_MIRRORED_COUNTS`) and none of its held
    puts: its copies are for the readers each one's list admits, so no count or address
    of them is shown. A mirrored source's copies are withheld once their lists pass its
    bound, so its withhold time is the verified stamp plus that bound."""
    try:
        config, _items = decode_assigned_source(src)
    except AssignedSourceRefused:
        return KnowledgeSourceSync()
    turn = schedule.turn_state(detail)
    created_at = as_aware_utc(src.created_at) or now
    interval = assigned_interval(config, access=src.access)
    shown = schedule.shown(detail, version=src.version, interval=interval, now=now)
    shown["api_version_held"] = schedule.api_version_held(detail, config.profile_digest)
    counted = src.access != domain.MIRRORED_ACCESS
    if not counted:
        for key in _MIRRORED_COUNTS:
            shown.pop(key, None)
    if config.paused:
        shown["next_due_at"] = ""
    # The retirement pass's own predicate, so the list and the pass count the same sources.
    shown["silent"] = schedule.silent(
        turn,
        created_at=created_at,
        paused=config.paused,
        now=now,
        max_age=int(settings.knowledge_source_worker_copy_max_age_seconds),
    )
    # The stamp the withhold check judges by; a paused source has the times of any other.
    stamp = schedule.verified_stamp(turn, created_at=created_at)
    times = copy_freshness.times(stamp)
    if not counted:
        # Each list is read again by every turn, so no copy's list outlives the last
        # verified turn by more than the source's bound.
        bound = timedelta(seconds=assigned_bound_s(config))
        times = dataclasses.replace(times, withheld_at=min(stamp + bound, times.delete_at))
    shown["copies_withheld_at"] = times.withheld_at.replace(microsecond=0).isoformat()
    shown["copies_delete_at"] = times.delete_at.replace(microsecond=0).isoformat()
    shown["copies_withheld"] = 0 if counted and times.withheld(now) else None
    shown["outside_bound"] = copy_bounds.outside_bound(shown["verified_gap_seconds"])
    if counted:
        shown.update(domain.checks_held_shown(detail))
    if src.identity_stream:
        shown["identities"] = _identities_shown(
            detail, bound_s=assigned_bound_s(config), now=now, designated=src.org_identity
        )
    return KnowledgeSourceSync(**_held_as_read(shown))


def _identities_shown(
    detail: dict[str, Any], *, bound_s: int, now: datetime, designated: bool = False
) -> KnowledgeSourceIdentities:
    """The identity clock of a source whose worker reads its users and groups, and for the
    org's designated identity source the counts of its last complete turn under the org's
    key."""
    state = schedule.identity_state(detail)
    due = schedule.identities_due_at(state, bound_s=bound_s, now=now)
    return KnowledgeSourceIdentities(
        read_at=state.read_at,
        status=state.status,
        users=state.users,
        groups=state.groups,
        users_status=state.users_status,
        due_at=due.replace(microsecond=0).isoformat(),
        org_identity=designated,
        kept_out=state.org_turn.kept_out if designated else None,
        depth_cut=state.org_turn.depth_cut if designated else None,
        cycle_cut=state.org_turn.cycle_cut if designated else None,
    )


def _exclusions(
    src: KnowledgeSource, stored: exclusion_store.StoredList | None
) -> tuple[exclusions.Exclusion, ...] | None:
    """The source's exclusion list from the row stored under its name; None for one
    that cannot be read, which is never an empty list."""
    if stored is None:
        return ()
    try:
        return exclusions.of_source(src.source_id, stored.source_id, stored.detail)
    except exclusions.ExclusionsUnreadable:
        return None


def _shown_exclusions(
    src: KnowledgeSource, excluded: tuple[exclusions.Exclusion, ...] | None
) -> tuple[exclusions.Exclusion, ...]:
    """The entries list counts and inspect shows to every reader of the namespace: none of
    a mirrored source's, whose entries name copies only the readers each copy's access
    admits may know of, and none of a list that cannot be read."""
    return () if src.access == domain.MIRRORED_ACCESS else excluded or ()


def _shown_sync(
    src: KnowledgeSource,
    state: dict[str, str] | None,
    detail: dict[str, Any],
    now: datetime,
    *,
    details: bool,
    excluded: tuple[exclusions.Exclusion, ...] | None,
) -> KnowledgeSourceSync:
    """The sync block list and inspect answer, from the source's sync `state` and its
    `detail` as parsed. An assigned source whose exclusion list cannot be read
    (`excluded` None) is offered to no worker until the list is written again, so its
    block says `blocked` and names no next turn."""
    sync = _sync(src, state) if details else _assigned_sync(src, detail, now)
    if excluded is None and domain.is_assigned(src):
        sync.status = schedule.BLOCKED
        sync.reason = exclusions.UNREADABLE
        sync.next_due_at = ""
    # A source this build does not serve shows no count of the copies it holds.
    if details and src.kind == "notion" and domain.served(src):
        bound = kinds.option(src, notion_kind.UNSHARE_BOUND.key)
        if (unshare := notion_kind.unshare_shown(detail, bound, now)) is not None:
            sync.unshare = KnowledgeSourceUnshare(**unshare)
    return sync


async def _count_withheld(
    org: str, namespace: str, found: list[KnowledgeSource], entries: list[KnowledgeSourceEntry]
) -> None:
    """Set `copies_withheld` of every listed source whose copies are withheld to the
    live copies it holds: one statement for each 500 of them (`count_copies_by_source`),
    and none when no source is withheld."""
    withheld = {
        s.source_id: e.sync
        for s, e in zip(found, entries, strict=True)
        if e.sync.copies_withheld is not None
    }
    if not withheld:
        return
    counts = await store.count_copies_by_source(org, namespace, list(withheld))
    for source_id, sync in withheld.items():
        sync.copies_withheld = counts.get(source_id, 0)


async def _fill_revocations(
    org: str,
    namespace: str,
    found: Sequence[KnowledgeSource],
    blocks: Sequence[KnowledgeSourceSync],
    details: Sequence[bool],
    viewer: _WorkerViewer,
    op: str,
) -> None:
    """Set `revocation` on the sync block of each source a revocation purge was queued
    for, in one read, to whom the rest of its sync block is shown (an assigned source's
    to every reader of the namespace, any other's to a caller shown its `details`) and to
    a namespace admin, whose audit log holds the purge's receipt: the counts to the
    admin, the deferring holds as `_revocation_shown` names them, and the counts to
    anyone else only for a source whose copies are not in a mirror, which only each
    copy's readers may count. Left null, noted in `degraded`, when the queue cannot be
    read."""
    try:
        queued = await revocation_queue.of_sources(org, namespace, [s.source_id for s in found])
    except Exception as e:  # noqa: BLE001 — an unread queue leaves the blocks out
        degradations.partial(op, "revocations_unread", e)
        return
    for s, sync, shown in zip(found, blocks, details, strict=True):
        if (item := queued.get(s.source_id)) is None:
            continue
        admin = await viewer.admin(s)
        if not (admin or shown or domain.is_assigned(s)):
            continue
        counted = admin or s.access != domain.MIRRORED_ACCESS
        sync.revocation = _revocation_shown(item, admin=admin, counted=counted)


async def _unlisted_revocations(
    org: str, namespace: str, found: Sequence[KnowledgeSource], viewer: _WorkerViewer
) -> list[KnowledgeSourceRevoked]:
    """The pending revocation purges of the namespace's sources `found` does not hold,
    such as a connected source whose account stopped, by name: an assigned source's
    (one found by its address prefix) to every reader of the namespace, as its sync block
    is, any other's to a namespace admin, since a stopped source's details are shown to
    no one. Counts and holds as `_fill_revocations` answers them, to the admin alone. []
    noted in `degraded` when the queue cannot be read."""
    try:
        unlisted = await revocation_queue.pending_in(
            org, namespace, listed=[s.source_id for s in found]
        )
    except Exception as e:  # noqa: BLE001 — an unread queue leaves the purges out
        degradations.partial("knowledge.source.list", "revocations_unread", e)
        return []
    admin = bool(unlisted) and await viewer.admin_in(org, namespace)
    return [
        KnowledgeSourceRevoked(
            name=item.name, revocation=_revocation_shown(item, admin=admin, counted=admin)
        )
        for item in unlisted
        if admin or item.prefix
    ]


def _revocation_shown(
    item: revocation_queue.Revocation, *, admin: bool, counted: bool
) -> KnowledgeSourceRevocation:
    """A revocation entry as list and inspect answer it: the counts when `counted`, the
    deferring holds to a namespace `admin`."""
    return KnowledgeSourceRevocation(
        state=item.state,
        learned_at=_iso(item.learned_at),
        due_by=_iso(item.due_by),
        done_at=_iso(item.done_at),
        removed=item.removed if counted else 0,
        purged=item.purged if counted else 0,
        deferred=item.deferred if counted else 0,
        hold_ids=[hold_label(h) for h in item.hold_ids] if admin else None,
    )


async def _fill_access_counts(
    org: str,
    namespace: str,
    found: Sequence[KnowledgeSource],
    entries: Sequence[KnowledgeSourceEntry | KnowledgeSourceInspectOutput],
    states: Mapping[str, Mapping[str, str]],
    viewer: _WorkerViewer,
    now: datetime,
    *,
    op: str,
) -> None:
    """Set the access counts of every assigned source in `found` on its answer entry, for
    a namespace administrator only: the documents the last turn could not store for want
    of a usable access list, those whose list the worker found past the source's lag
    (`acl_stale`) among them, and those its worker kept back, from the turn's counts in
    its sync state (`states`, by name), and for a mirrored source the copies whose list
    is past its bound now. The stale copies are counted in the namespace's mirror, one
    statement for the request, on a request that can be marked; None when they cannot be
    read. Any other caller costs no statement and is answered none of the three."""
    assigned = [(s, e) for s, e in zip(found, entries, strict=True) if domain.is_assigned(s)]
    if not assigned or not await viewer.admin(assigned[0][0]):
        return
    cutoffs: dict[str, datetime] = {}
    mirrored = []
    for s, entry in assigned:
        counts = schedule.turn_state(_state_detail(states.get(s.name))).counts
        # A row the worker found past the lag stores nothing, so it is a document not
        # stored. A copy it already holds keeps a list at least as old, which is past the
        # same bound: `access_stale` counts that copy too.
        entry.access_missing = int(counts.get("access_missing", 0)) + int(
            counts.get("acl_stale", 0)
        )
        entry.withheld_n1 = int(counts.get("withheld_n1", 0))
        entry.access_stale = 0
        if s.access != domain.MIRRORED_ACCESS:
            continue
        entry.access_stale = None
        try:
            bound = assigned_bound_s(decode_assigned_source(s)[0])
        except AssignedSourceRefused:
            continue
        cutoffs[s.source_id] = now - timedelta(seconds=bound)
        mirrored.append((s, entry))
    if not cutoffs or not request_work.mark_mirrored():
        return
    from server.knowledge.app.mirrors import live_mirror  # it imports this module

    try:
        with private_work():
            mirror = await live_mirror(org, namespace)
            stale = await store.count_stale_lists(org, mirror, cutoffs) if mirror else {}
    except Exception as e:  # noqa: BLE001 — the counts must not fail the source read
        degradations.partial(op, "access_counts_unread", e)
        return
    for s, entry in mirrored:
        entry.access_stale = stale.get(s.source_id, 0)


async def _count_held(
    org: str, namespace: str, found: list[KnowledgeSource], entries: list[KnowledgeSourceEntry]
) -> None:
    """Set `held_now` of every listed namespace source to the values its documents hold
    aside, counted to one past a held list's page: one grouped statement for the list.
    A mirrored source's stays None: its held list leaves out the documents a reader may
    not read, and a count would tell of them. A failed read leaves every one None."""
    names = [s.name for s in found if s.access == domain.NAMESPACE_ACCESS]
    if not names:
        return
    try:
        counts = await held_store.held_counts(org, namespace, names, cap=HELD_LIST_MAX + 1)
    except Exception as exc:  # noqa: BLE001 — the counts must not fail the source list
        degradations.partial("knowledge.source.list", "held_counts_unread", exc)
        return
    for s, e in zip(found, entries, strict=True):
        if s.access == domain.NAMESPACE_ACCESS:
            e.sync.held_now = counts.get(s.name, 0)


def _copy_counts(
    found: list[KnowledgeSource], entries: list[KnowledgeSourceEntry], now: datetime
) -> KnowledgeSourceCopyCounts:
    """The list's counts over its assigned sources, from the sync blocks it built."""
    assigned = [e.sync for s, e in zip(found, entries, strict=True) if domain.is_assigned(s)]
    return KnowledgeSourceCopyCounts(
        expired_sources_week=sum(
            schedule.expired_within(sync.copies_expired_at, now=now) for sync in assigned
        ),
        silent_sources=sum(sync.silent for sync in assigned),
        # By time alone: a withheld source that holds no copy counts.
        withheld_sources=sum(sync.copies_withheld is not None for sync in assigned),
    )


class _Caller:
    """The caller's canonical (org, subject), read at most once per request, inside private
    work, and only once a connected source or a worker registration needs it."""

    def __init__(self) -> None:
        self._read = False
        self._owner: tuple[str, str] | None = None

    async def owner(self) -> tuple[str, str] | None:
        if not self._read:
            self._read = True
            from server.knowledge.app import connected_accounts as accounts

            with private_work():
                try:
                    self._owner = await accounts.own_subject(current_auth())
                except Exception:  # noqa: BLE001 — an unverifiable caller owns nothing
                    self._owner = None
        return self._owner


class _WorkerViewer:
    """Who the caller is to a namespace's sources: a namespace administrator, which no
    request narrowed to an audience is, or a worker registration's canonical owner who
    still writes there. Each grant and the caller's subject are read at most once per
    request, and only once a source needs them."""

    def __init__(self, caller: _Caller) -> None:
        self._caller = caller
        self._roles: dict[tuple[str, str, Role], bool] = {}

    async def _role(self, org: str, namespace: str, role: Role) -> bool:
        key = (org, namespace, role)
        if key not in self._roles:
            with private_work():
                try:
                    # What an answer shows; a refusal here refuses nothing the caller asked.
                    self._roles[key] = await authz.row_in_scope(
                        org, namespace, role, hides_answer=False
                    )
                except Exception:  # noqa: BLE001 — an unverifiable grant shows nothing
                    self._roles[key] = False
        return self._roles[key]

    async def admin(self, src: KnowledgeSource) -> bool:
        return await self.admin_in(src.org, src.namespace)

    async def admin_in(self, org: str, namespace: str) -> bool:
        return not reach.narrowed() and await self._role(org, namespace, Role.ADMIN)

    async def owner(self, src: KnowledgeSource) -> bool:
        if await self._caller.owner() != (src.org, src.owner_subject):
            return False
        return await self._role(src.org, src.namespace, Role.WRITER)


class _Registration(NamedTuple):
    """What list and inspect answer of a source worker's registration: its `worker`
    block, whether it is paused, and whether the caller is its owner as the block
    answers it. Empty for any other row."""

    worker: KnowledgeSourceWorker | None = None
    paused: bool = False
    owned: bool = False


async def _worker_registration(
    src: KnowledgeSource,
    viewer: _WorkerViewer,
    state: dict[str, str] | None,
    *,
    resources: bool = False,
) -> _Registration:
    """What list and inspect show of a source worker's registration: how it reads and
    whether it is paused to every reader of the namespace; the worker and profile it runs
    on and its turn's state (from `state`, the source's namespace sync state) to its
    owner and a namespace administrator; and the registration's id, its team access and
    the owner's account on them, with the selected resource ids when `resources` asks
    (inspect), to its owner alone."""
    try:
        config, items = decode_worker_source(src)
    except WorkerSourceRefused:
        return _Registration()
    shown = KnowledgeSourceWorker(
        mode=config.mode,
        interval_seconds=config.interval_seconds,
        resource_count=len(items),
    )
    owner = await viewer.owner(src)
    if not (owner or await viewer.admin(src)) or not request_work.mark_mirrored():
        return _Registration(shown, config.paused)
    shown.worker_id = config.worker_id
    shown.profile_digest = config.profile_digest
    detail = (state or {}).get("detail", "")
    sync = domain.sync_shown(src, detail)
    shown.status = sync.get("status", "")
    shown.last_synced_at = sync.get("last_synced_at", "")
    shown.requested_at = sync.get("requested_at", "")
    # Read here and not through the sync block, which every reader of the namespace sees.
    hinted = domain.json_object(detail).get(HINTED_AT)
    shown.hinted_at = hinted if isinstance(hinted, str) else ""
    if owner:
        # What a replacement of the selection sends back (`replaces` and the fields that
        # must be the source's own).
        shown.source_id = uuid.UUID(src.source_id)
        shown.team_access = config.reader_policy == "current_team_access"
        shown.connection_id = config.owner_connection_id
        shown.connection_generation = str(config.owner_connection_generation)
        if resources:
            shown.resources = [item.id for item in items]
    return _Registration(shown, config.paused, owner)


async def _source_access(src: KnowledgeSource, caller: _Caller) -> tuple[bool, bool]:
    """(owned, details) for the caller. `owned`: the caller is a connected source's canonical
    owner. `details`: its private details may be shown, which also needs the account's
    standing; a shared source's details are the namespace's, and a crawl source's a
    current operator's (`crawl_sources.require_operator`); a crawl source is never owned.
    A worker source shows none of its private details, and whether the caller owns a
    source worker's registration is `_worker_registration`'s answer."""
    if (anyone := _details_for_any_reader(src)) is not None:
        return False, anyone
    if src.credential_mode == "crawl":
        from server.knowledge.app.crawl_sources import require_operator

        with private_work():
            try:
                # Deciding what a listing shows keeps the org's grant caches.
                await require_operator(src, fresh=False)
                return False, True
            except Exception:  # noqa: BLE001 — unverifiable crawl selectors remain private
                return False, False
    if src.credential_mode != "connected" or not request_work.mark_mirrored():
        return False, False
    if await caller.owner() != (src.org, src.owner_subject):
        return False, False
    from server.knowledge.app import connected_accounts as accounts
    from server.knowledge.store import connected_accounts as account_store

    with private_work():
        try:
            account = await account_store.get(src.org, src.owner_subject, src.kind)
            if account is None:
                return True, False
            await accounts._source_standing(src, account)
            return True, True
        except Exception:  # noqa: BLE001 — unverifiable personal-source details stay private
            return True, False


def _details_for_any_reader(src: KnowledgeSource) -> bool | None:
    """Whether every reader of `src`'s namespace is shown its private details: true for a
    shared source, whose details are the namespace's, false for a worker source, which
    shows none; None for any other, whose details turn on the caller (`_source_access`)."""
    if domain.is_worker_source(src):
        return False
    return True if src.credential_mode == "shared" else None


async def _admin_reads(src: KnowledgeSource, viewer: _WorkerViewer) -> bool:
    """Whether the caller reads `src` as an administrator of its namespace: who connected
    it, and the listing state of a source no person owns. Only where an administrator may
    read a listing at all (`source_access.admin_reads_listing`), and only on a request
    that can be marked, as the worker binding an administrator is shown."""
    if not source_access.admin_reads_listing(current_auth(), src):
        return False
    return request_work.mark_mirrored() and await viewer.admin(src)


class _ReadsAsShown(NamedTuple):
    """A source's `reads_as` as inspect answers it: the mapping, and its `user:` targets
    that admit nothing, those Loom now knows as a person and those whose lookup failed.
    None each where the mapping is not shown."""

    mapping: dict[str, list[str]] | None = None
    persons: list[str] | None = None
    unchecked: list[str] | None = None


async def _reads_as_shown(src: KnowledgeSource, viewer: _WorkerViewer) -> _ReadsAsShown:
    """The source's `reads_as` mapping as inspect answers it, with the `user:` targets
    that admit nothing. To an administrator of its namespace, since its principals name
    people its lists name, on a deployment that requires sign-in and a call that carries a
    principal (with sign-in off the grant check passes any role). Nothing for a source
    that maps no label, which reads no role, and for anyone else."""
    if not src.reads_as or not settings.auth_actually_required() or current_auth() is None:
        return _ReadsAsShown()
    if not await viewer.admin(src):
        return _ReadsAsShown()
    checked = await check_persons(src.org, domain.mapped_users(src.reads_as))
    return _ReadsAsShown(
        mapping={label: list(named) for label, named in src.reads_as.items()},
        persons=[f"user:{e}" for e in sorted(checked.persons)],
        unchecked=[f"user:{e}" for e in sorted(checked.unread)],
    )


async def _channel_admin(src: KnowledgeSource, viewer: _WorkerViewer) -> bool:
    """Whether the caller reads `src`'s chat channels or tracker teams as an administrator
    of its namespace, who is shown one no copy admits it to by name and state
    (`source_items_view`): a mirrored source's, whose state its mirror keeps, as the
    listing state is shown (`_admin_reads`); one every reader of the namespace reads,
    whose state the namespace keeps, on the admin grant alone, sign-in off included, as
    the update that confirms a waiting channel and the work list that names it ask."""
    if src.access == domain.NAMESPACE_ACCESS:
        return await viewer.admin(src)
    return await _admin_reads(src, viewer)


async def _owner_shown(src: KnowledgeSource, details: bool, viewer: _WorkerViewer) -> str:
    """`owner_subject` as list and inspect answer it: to a caller shown the source's
    details, and a connected source's to an administrator of its namespace, who is shown
    nothing else of it."""
    if details:
        return src.owner_subject
    if src.credential_mode != "connected" or not src.owner_subject:
        return ""
    return src.owner_subject if await _admin_reads(src, viewer) else ""


async def _config_shown(
    src: KnowledgeSource, details: bool, viewer: _WorkerViewer
) -> dict[str, Any]:
    """`config` as list and inspect answer it: to a caller shown the source's details. Every
    reader of a namespace is shown a shared source's details, so the people a recording
    source reads or leaves out go only to an administrator of its namespace."""
    if not details:
        return {}
    config = domain.answered_config(src)
    named = recording_scope.PEOPLE_KEYS & config.keys()
    if named and not await viewer.admin(src):
        return {k: v for k, v in config.items() if k not in named}
    return config


def mirror_figures_shown() -> bool:
    """Whether the caller is shown the figures of a source's copies that only some readers
    of its namespace may read, as a mirrored source's: a platform admin, unless the
    request is narrowed to an audience, which reads as that audience."""
    return not reach.narrowed() and authz.is_platform_admin(current_auth())


async def _sync_for_viewer(
    src: KnowledgeSource,
    state: dict[str, str] | None,
    detail: dict[str, Any],
    now: datetime,
    viewer: _WorkerViewer,
    *,
    details: bool,
    excluded: tuple[exclusions.Exclusion, ...] | None,
) -> KnowledgeSourceSync:
    """List and inspect show the last change notification and its share of writes
    to the same administrators who can read the source's push setup."""
    sync = _shown_sync(src, state, detail, now, details=details, excluded=excluded)
    hinted = detail.get("push_delivered_at")
    last = hinted if isinstance(hinted, str) else ""
    share = hint_share(detail.get("hints"))
    # A source no notification reached needs no grant check.
    if (last or share is not None) and domain.served(src) and await viewer.admin(src):
        sync.last_hint_at, sync.hint_share = last, share
    return sync


def _sync_block_shown(src: KnowledgeSource, details: bool) -> bool:
    """Whether the caller is shown `src`'s sync block (`_shown_sync`), and with it the
    source's last good passes: a source whose details it is shown, or one assigned to a
    worker subject, whose block every reader of its namespace is shown."""
    return details or domain.is_assigned(src)


async def sync_blocks_shown(srcs: Iterable[KnowledgeSource]) -> set[str]:
    """The ids of `srcs` whose sync block, and with it their last good passes, the caller
    is shown, as `knowledge.source.list` decides it for each (`_sync_block_shown`)."""
    caller = _Caller()
    shown: set[str] = set()
    for src in srcs:
        _owned, details = await _source_access(src, caller)
        if _sync_block_shown(src, details):
            shown.add(src.source_id)
    return shown


def _rate_shown(src: KnowledgeSource, details: bool) -> bool:
    """Whether a namespace administrator may be shown `src`'s upstream budget (`rate`) and
    declared rate (`rate_budget`). A connected source's budget is its account
    connection's, drawn by every source on that connection in any namespace and by its
    owner's live searches, so both go only to a caller shown the source's details, its
    owner, who alone sets the rate (`_require_rate_owner`); an administrator is shown the
    owner of another person's source and nothing else of it (`_owner_shown`)."""
    return details or src.credential_mode != "connected"


async def _require_rate_owner(src: KnowledgeSource) -> None:
    """Refuse a declared rate for a connected source from anyone but its owner, whose
    account standing must hold: the rate paces the account connection's budget, which
    the owner's sources in every namespace and live searches share. Refused as the
    source's other owner-only changes are."""
    owned, details = await _source_access(src, _Caller())
    if not (owned and details):
        from server.knowledge.app import connected_accounts as accounts

        raise accounts.unavailable()


async def handle_knowledge_source_list(
    input: KnowledgeSourceListInput,
) -> KnowledgeSourceListOutput:
    from server.knowledge.app import slack_sources, tracker_sources  # they import this module

    ch.set_query_tag("knowledge.source.list")
    found = await store.list_sources(input.org, input.namespace)
    states = await store.read_states(
        input.org, input.namespace, {s.name: s.source_id for s in found}
    )
    lists = await exclusion_store.read(input.org, input.namespace, [s.name for s in found])
    entries = []
    caller = _Caller()
    viewer = _WorkerViewer(caller)
    now = utc_now()
    titles: dict[str, str | None] = {}
    # Before the entries: a Slack source's notice names its retention and reaction.
    views = await _governance(input.org, input.namespace, found, states)
    cards = await catalog_admin.cards_of(
        found, op="knowledge.source.list", admin=lambda: viewer.admin(found[0])
    )
    sync_details = {s.name: _state_detail(states.get(s.name)) for s in found}
    contracts = await contract_view.views(
        found,
        sync_details,
        cards.contracts,
        admin=lambda: viewer.admin(found[0]),
        op="knowledge.source.list",
    )
    # What the caller is shown of the chat sources' channels and the tracker sources'
    # teams, read once for the page: the catalogue's count rows of the namespace and of its
    # mirror (a clocks and a rows statement each), and for a mirrored source a mirror plan
    # and its evidence read again.
    seen = await source_items_view.read(
        input.org,
        input.namespace,
        found,
        admin=lambda s: _channel_admin(s, viewer),
        admin_role=viewer.admin,
        op="knowledge.source.list",
    )
    rated: list[KnowledgeSource] = []  # the sources whose budget the caller may be shown
    shown_details: list[bool] = []  # per source, whether the caller is shown its details
    synced: set[str] = set()  # the sources whose sync block the caller is shown
    for s in found:
        owned, details = await _source_access(s, caller)
        shown_details.append(details)
        if _rate_shown(s, details):
            rated.append(s)
        if _sync_block_shown(s, details):
            synced.add(s.name)
        detail = sync_details[s.name]
        assigned, assignment = _assignment(s, detail)
        registration = await _worker_registration(s, viewer, states.get(s.name))
        excluded = _exclusions(s, lists.get(s.name))
        # A slack or tracker source answers the items its viewer is shown.
        shown = (
            await slack_sources.listed(s, states.get(s.name), titles, views.get(s.name), seen)
            | await tracker_sources.listed(s, states.get(s.name), seen)
            if details
            else {}
        )
        items = shown.pop("items", s.items) if details else []
        entries.append(
            KnowledgeSourceEntry(
                name=s.name,
                kind=domain.wire_kind(s),
                credential_mode=s.credential_mode,
                access=s.access,
                owner_subject=await _owner_shown(s, details, viewer),
                crawl_options=s.crawl_options if details and s.credential_mode == "crawl" else {},
                owned_by_caller=owned or registration.owned,
                paused=s.paused or registration.paused or bool(assignment and assignment.paused),
                **(assigned or {"items": items}),
                include=_answered_include(s) if details else [],
                config=await _config_shown(s, details, viewer),
                created_by=s.created_by if details else "",
                created_at=_iso(s.created_at),
                sync=await _sync_for_viewer(
                    s, states.get(s.name), detail, now, viewer, details=details, excluded=excluded
                ),
                access_rule=_access_rule(
                    s,
                    items_shown=details or bool(assigned),
                    assignment=assignment,
                ),
                mine_decisions=domain.mines(s),
                discover_org_wide=s.discover_org_wide,
                repo=s.repo,
                **options_shown(s, shown=details),
                worker=registration.worker,
                excluded=len(_shown_exclusions(s, excluded)),
                card=cards.summaries.get(s.name),
                contract=contracts.get(s.name),
                table_contract=await _table_contract(s, assignment, detail, viewer),
                **_participants(detail),
                **shown,
            )
        )
    rates = await _list_rates(input.org, rated, viewer)
    _fill_rates(found, entries, rates, sync_details, now)
    await _count_withheld(input.org, input.namespace, found, entries)
    await _fill_revocations(
        input.org,
        input.namespace,
        found,
        [e.sync for e in entries],
        shown_details,
        viewer,
        "knowledge.source.list",
    )
    await _fill_access_counts(
        input.org, input.namespace, found, entries, states, viewer, now, op="knowledge.source.list"
    )
    await _count_held(input.org, input.namespace, found, entries)
    await _fill_mailboxes(found, entries, states, viewer, op="knowledge.source.list")
    await legal_holds.fill_sources(input.org, input.namespace, entries)
    _fill_governance(found, entries, views)
    await _fill_tiers(found, entries, viewer)
    await _fill_cascades(input.org, input.namespace, found, entries)
    await _fill_coverage(
        input.org,
        input.namespace,
        found,
        entries,
        sync_details,
        viewer,
        op="knowledge.source.list",
        mirror_figures_shown=mirror_figures_shown(),
        sync_block_shown=synced,
    )
    applied = await _fill_unresolved(input, found, entries)
    # The sources whose sync counts the caller is shown.
    counted = {s.name for s, d in zip(found, shown_details, strict=True) if d and domain.served(s)}
    await _fill_listed_profiles(
        input.org,
        input.namespace,
        found,
        entries,
        sync_details,
        counted,
        admin=lambda: viewer.admin(found[0]),
    )
    return await _list_answer(input, found, entries, applied, viewer, now)


async def _list_answer(
    input: KnowledgeSourceListInput,
    found: list[KnowledgeSource],
    entries: list[KnowledgeSourceEntry],
    applied: list[Applied],
    viewer: _WorkerViewer,
    now: datetime,
) -> KnowledgeSourceListOutput:
    """The list's answer around its filled `entries`: the revocations of sources it does
    not hold, its copy counts, and what the namespace accepts and offers the caller."""
    revoked = await _unlisted_revocations(input.org, input.namespace, found, viewer)
    accepts = await place_refusal(input.org, input.namespace) is None
    self_service = bool(settings.knowledge_source_self_service_enabled)
    offered = await _private_offered(input, accepts and self_service)
    return KnowledgeSourceListOutput(
        accepts_sources=accepts,
        sources=entries,
        applied=applied,
        revoked_sources=revoked,
        copy_counts=_copy_counts(found, entries, now),
        enabled=bool(settings.knowledge_source_sync_enabled),
        self_service=self_service,
        slack_private_channels=offered.channels,
        slack_private_channel_members=offered.channel_members,
        linear_private_team_members=offered.team_members,
        extractor_defaults=[
            ExtractorDefault(id=r.id, version=r.version)
            for r in sorted(reference_rules.default_rules(), key=lambda r: r.id)
        ],
        facet_fields=await _facet_fields(input.org, input.namespace),
        facet_count_fields_max=settings.knowledge_facet_count_max_fields,
    )


def _fill_rates(
    found: Sequence[KnowledgeSource],
    entries: Sequence[KnowledgeSourceEntry],
    rates: Mapping[str, KnowledgeSourceRate],
    sync_details: Mapping[str, dict[str, Any]],
    now: datetime,
) -> None:
    """Each entry's budget (`rates`, by source id) and sync health. Health is judged as the
    org-wide list judges it, from the sync details read for the list, for the sources whose
    sync block the namespace's readers are shown: one whose rate the caller is shown also
    reads paused while that budget's pause runs."""
    pauses = {i: parse_iso_aware(r.paused_until) for i, r in rates.items() if r.paused_until}
    served = [s for s in found if domain.served(s)]
    health = sync_health.health_of_details(
        served, {s.source_id: sync_details[s.name] for s in served}, pauses, now
    )
    for s, entry in zip(found, entries, strict=True):
        entry.rate = rates.get(s.source_id)
        if (h := health.get(s.source_id)) is not None:
            entry.sync.health, entry.sync.lag_bound_s = h.state, h.lag_bound_s
            entry.sync.last_success_age_s = success_age_s(s, sync_details[s.name], h, now)


async def _fill_unresolved(
    input: KnowledgeSourceListInput,
    found: Sequence[KnowledgeSource],
    entries: Sequence[KnowledgeSourceEntry],
) -> list[Applied]:
    """With `unresolved`, each source's unresolved-reference report
    (`link_checks.fill_unresolved`); the answer's `applied` entries."""
    if not input.unresolved:
        return []
    note = await link_checks.fill_unresolved(input.org, input.namespace, found, entries)
    return [] if note is None else [note]


class _PrivateOffered(NamedTuple):
    channels: bool
    channel_members: bool
    team_members: bool


_NOT_OFFERED = _PrivateOffered(channels=False, channel_members=False, team_members=False)


async def _private_offered(input: KnowledgeSourceListInput, adds: bool) -> _PrivateOffered:
    """What a list answers may be added here to a caller who may add sources (`adds`, and
    namespace administration): a slack source of private channels where the deployment's
    switch is on, its channels kept for their members where the deployment also runs what
    that needs, and a tracker source whose private teams are kept for their members where
    it does (`mirror_refusal`). Whether the namespace is restricted is namespace.get's to
    say."""
    channels = bool(settings.knowledge_slack_private_channels_enabled)
    members = mirror_refusal("member access", without_sign_in=MEMBERS_NEED_AUTH) is None
    if not (adds and (channels or members)):
        return _NOT_OFFERED
    from server.knowledge.app import source_controls  # it imports this module

    if not await source_controls.is_admin(input.org, input.namespace):
        return _NOT_OFFERED
    return _PrivateOffered(
        channels=channels, channel_members=channels and members, team_members=members
    )


async def _facet_fields(org: str, namespace: str) -> list[FacetFieldDeclared] | None:
    """The facets the namespace's active sources declare, by field, each `masked` whose
    class is hidden from the caller there; None, and noted, when they or the masking could
    not be read, which an empty list would read as none declared."""
    try:
        found = await facet_reads.declared(org, [namespace])
        masking = await field_masking.masking_for(org, [namespace]) if found else NO_MASKING
    except Exception as e:  # noqa: BLE001 — the declared facets must not fail the source list
        degradations.partial("knowledge.source.list", "facets_unread", e)
        return None
    hidden = masking.names(namespace)
    return [
        FacetFieldDeclared(field=f, types=sorted(found[f].types), masked=f in hidden)
        for f in sorted(found)
    ]


async def _fill_mailboxes(
    found: Sequence[KnowledgeSource],
    entries: Sequence[KnowledgeSourceEntry | KnowledgeSourceInspectOutput],
    states: Mapping[str, Mapping[str, str]],
    viewer: _WorkerViewer,
    *,
    op: str,
) -> None:
    """Each mail source's mailboxes, to a namespace admin: the card's mailboxes decided on
    the evidence and the facts of the last check, with the card's attestations as they are
    now. One read of the sources' cards, none for a namespace with no assigned source."""
    assigned = [s for s in found if domain.is_assigned(s)]
    if not assigned or not await viewer.admin(assigned[0]):
        return
    try:
        cards = await catalog_store.read_mail(
            assigned[0].org, assigned[0].namespace, [(s.name, s.source_id) for s in assigned]
        )
    except Exception as e:  # noqa: BLE001 — the mailboxes must not fail the sources' answer
        degradations.partial(op, "mailboxes_unread", e)
        return
    for src, entry in zip(found, entries, strict=True):
        try:
            config = mail_rules.mail_config(cards.get((src.name, src.source_id), ""))
        except mail_rules.MailUnreadable:
            continue  # a later build's fields: that build shows them
        if config is None:
            continue
        stored = mail_guard.stored_entries(_state_detail(states.get(src.name)))
        verdicts = mail_guard.decide_all(config, stored, mail_guard.last_facts(stored))
        entry.mailboxes = mail_guard.shown(config, stored, verdicts)


async def _fill_listed_profiles(
    org: str,
    namespace: str,
    found: Sequence[KnowledgeSource],
    entries: Sequence[KnowledgeSourceEntry],
    sync_details: Mapping[str, Mapping[str, Any]],
    counted: Set[str],
    *,
    admin: Callable[[], Awaitable[bool]],
) -> None:
    """Each listed source's reference extractors and re-derivation, from its stored
    profile, read for every source this server syncs in one statement per batch of
    sources (`source_profile.read_profile_rows`). Its extractors: id, version and origin
    wherever the source is listed, the counters its sync detail (`sync_details`) holds
    since each version first ran for the sources in `counted`, zero for the others, and
    each one's audit for a namespace admin (`admin`, `link_audits.fill_serving`); its
    re-derivation from the same profiles (`_fill_derivations`). A failed read, or a
    source's row that does not decode, leaves both empty and is noted."""
    synced = [s for s in found if not domain.is_worker_source(s)]
    if not synced:
        return
    try:
        rows = await source_profile.read_profile_rows(org, namespace, [s.name for s in synced])
    except Exception as e:  # noqa: BLE001 — the extractors must not fail the source list
        degradations.partial("knowledge.source.list", "profile_unread", e)
        return
    shipped = reference_rules.default_rules()
    by_name = {e.name: e for e in entries}
    out: dict[str, profiles.StoredProfile] = {}
    for s in synced:
        try:
            stored = source_profile.stored_of(rows.get(s.name, []), s.source_id)
        except profiles.ProfileUnreadable as e:
            degradations.partial("knowledge.source.list", "profile_unread", e)
            continue
        out[s.name] = stored
        counts = sync_details[s.name].get("extractor_counts") if s.name in counted else None
        counts = counts if isinstance(counts, Mapping) else {}
        by_name[s.name].extractors = [
            SourceExtractor(
                id=spec.rule.id,
                version=spec.rule.version,
                origin=spec.origin,
                **ExtractorCount.stored(counts.get(spec.label)).stored_form(),
            )
            for spec in profiles.extractor_specs(stored.profile.extractors, shipped)
        ]
    await _fill_derivations(org, found, entries, out, counted)
    if any(e.extractors for e in entries) and await admin():
        # Imported here: the audit reads links, whose readers import this module.
        from server.knowledge.app import link_audits

        await link_audits.fill_serving(org, namespace, entries)


async def _fill_derivations(
    org: str,
    found: Sequence[KnowledgeSource],
    entries: Sequence[KnowledgeSourceEntry],
    stored: Mapping[str, profiles.StoredProfile],
    counted: Set[str],
) -> None:
    """Each listed source's re-derivation, from its rows and its stored profile
    (`stored`, by name), in one keyed read: state and profile version wherever the
    source is listed, and the lap's counts for the sources in `counted`. A failed read
    leaves them out and is noted."""
    # Imported here: the re-derivation imports the mirrors, which import this module.
    from server.knowledge.app import item_derive

    try:
        states = await item_derive.current_states(org, found, stored)
    except Exception as e:  # noqa: BLE001 — the re-derivation must not fail the source list
        degradations.partial("knowledge.source.list", "derivation_unread", e)
        return
    for s, entry in zip(found, entries, strict=True):
        if (held := states.get(s.name)) is not None:
            entry.derivation = item_derive.shown(held[1], counts=s.name in counted)


async def _fill_coverage(
    org: str,
    namespace: str,
    found: list[KnowledgeSource],
    entries: Sequence[Any],
    details: Mapping[str, dict[str, Any]],
    viewer: _WorkerViewer,
    *,
    op: str,
    mirror_figures_shown: bool,
    sync_block_shown: Container[str],
    include_samples: bool = False,
) -> None:
    """Read the mirror once for progress, last good passes and unread items.
    Only sources in `sync_block_shown` show their last good pass. Only inspect asks
    for sampled items. The viewer must administer the namespace to see unread counts."""
    side = await source_passes.mirror_side(
        org, namespace, found, mirror_figures_shown=mirror_figures_shown
    )
    covered = await source_passes.coverage(
        org,
        namespace,
        found,
        details,
        mirror_figures_shown=mirror_figures_shown,
        op=op,
        sync_block_shown=sync_block_shown,
        side=side,
    )
    unread = await source_unread.answers(
        found,
        details,
        admin=viewer.admin,
        # An administrator's request is never narrowed: shown the figures is platform admin.
        platform_admin=mirror_figures_shown,
        side=side,
        op=op,
        rows=include_samples,
    )
    for src, entry in zip(found, entries, strict=True):
        entry.unread = unread.get(src.name)
        shown = covered[src.name]
        entry.progress, entry.last_good_pass = shown.progress, shown.last_good_pass


async def source_syncs(org: str, namespace: str) -> list[tuple[str, str, KnowledgeSourceSync]]:
    """Each source of the namespace by name, with its kind and the sync block
    `knowledge.source.list` shows a reader who owns none of them: a shared source's last
    pass, an assigned source's turn, and nothing of a source whose state is its owner's or
    its operator's."""
    found = await store.list_sources(org, namespace)
    states = await store.read_states(org, namespace, {s.name: s.source_id for s in found})
    lists = await exclusion_store.read(org, namespace, [s.name for s in found])
    now = utc_now()
    out = []
    for s in found:
        state = states.get(s.name)
        sync = _shown_sync(
            s,
            state,
            _state_detail(state),
            now,
            details=_details_for_any_reader(s) is True,
            excluded=_exclusions(s, lists.get(s.name)),
        )
        out.append((s.name, domain.wire_kind(s), sync))
    return out


async def _governance(
    org: str,
    namespace: str,
    found: list[KnowledgeSource],
    syncs: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, GovernanceView]:
    """The governance view of each source that takes retention
    (`domain.retention_governed`), from its controls, acting changes, governance row, rules
    and sync state (`syncs`, the caller's read; read here when None): four statements and
    the namespace's retention, whatever the count. One admin check: every pending change
    field and the rules show to an admin only."""
    from server.knowledge.app import source_controls  # it imports this module

    if not any(domain.retention_governed(s) for s in found):
        return {}
    admin = await source_controls.is_admin(org, namespace)
    return await source_controls.governance_views(org, namespace, found, admin=admin, syncs=syncs)


def _fill_governance(
    found: list[KnowledgeSource],
    entries: list[Any],
    views: Mapping[str, GovernanceView],
) -> None:
    """The retention, window, reaction and exclusion rule fields of each source with a
    view, and a recording source's held store deletions in its sync block; a source whose
    retention or rules cannot be read shows blocked."""
    for src, entry in zip(found, entries, strict=True):
        view = views.get(src.name)
        if view is None:
            continue
        for field, value in view.fields().items():
            setattr(entry, field, value)
        if entry.sync is not None and view.store_deleted_held:
            entry.sync.store_deleted_held = view.store_deleted_held
        if view.unreadable and entry.sync is not None:
            entry.sync.status = "blocked"
            entry.sync.reason = controls_domain.RETENTION_UNREADABLE
        elif view.rules_unreadable and entry.sync is not None:
            entry.sync.status = "blocked"
            entry.sync.reason = controls_domain.RULES_UNREADABLE


async def _fill_controls(
    src: KnowledgeSource,
    output: KnowledgeSourceInspectOutput,
    views: Mapping[str, GovernanceView],
    viewer: _WorkerViewer,
) -> None:
    """The inspect fields of the source's controls: its governance fields
    (`_fill_governance`), then its `unfurl` option (`source_unfurl.view`, from the
    controls its governance view read, when it has one)."""
    _fill_governance([src], [output], views)
    output.unfurl = await source_unfurl.view(src, lambda: viewer.admin(src), views.get(src.name))


async def _fill_tiers(
    found: list[KnowledgeSource], entries: list[Any], viewer: _WorkerViewer
) -> None:
    """Each source's `tier` and `tier_check` (`source_tiers.tier_view`), after the
    governance fill (`_fill_governance`): a held source reads blocked with `tier_mismatch`,
    the first reason. The caller's admin role is read once, and only when an override's
    reason may be shown."""
    checks = [source_tiers.check_of(s) for s in found]
    admin = any(c.state == "override" for c in checks) and await viewer.admin(found[0])
    for src, c, entry in zip(found, checks, entries, strict=True):
        entry.tier, entry.tier_check = source_tiers.tier_view(src, c, entry.sync, admin=admin)


async def _fill_cascades(
    org: str, namespace: str, found: list[KnowledgeSource], entries: list[Any]
) -> None:
    """Each entry's `cascade`, one statement for every row; a failed read leaves every
    one None."""
    if not found:
        return
    try:
        tallies = await decision_lineage.cascade_by_sources(org, namespace, [s.name for s in found])
    except Exception as e:  # noqa: BLE001 — the counts must not fail the source list
        degradations.partial("knowledge.source.list", "decision_counts_unread", e)
        return
    for src, entry in zip(found, entries, strict=True):
        t = tallies.get(src.name)
        if t is not None:
            entry.cascade = CascadeCounts(retired=t.retired, deleted=t.deleted, kept=t.kept)


async def failing_sources(
    org: str, *, sample: int, scope: str, scope_params: dict[str, Any]
) -> tuple[int, list[dict[str, Any]]]:
    """How many of the org's sources that every reader of their namespace sees ended their
    last sync turn failing, and `sample` of them ({namespace, name, status, no_access}:
    the items its turns could not read), the latest failure first. A mirrored source is
    not counted. The caller decides who may read them: they span every namespace of the
    org."""
    return await store.failing_sources(org, sample=sample, scope=scope, scope_params=scope_params)


async def notice_waiting_sources(
    org: str, *, sample: int, cutoff: datetime, scope: str, scope_params: dict[str, Any]
) -> tuple[int, list[dict[str, str]]]:
    """How many of the org's sources that every reader of their namespace sees have a
    followed channel waiting for its notice since `cutoff` or earlier, and `sample` of them
    ({namespace, name, channel_id, channel_name, waiting_since}, the channel the one
    waiting longest), the longest waiting first. A mirrored source is not counted. The
    caller decides who may read them: they span every namespace of the org."""
    return await store.notice_waiting_sources(
        org,
        sample=sample,
        cutoff=slack_domain.iso_second(cutoff),
        scope=scope,
        scope_params=scope_params,
    )


async def slack_team_ids(org: str, namespace: str) -> tuple[str, ...]:
    """The team ids of the namespace's Slack sources, active or removed, sorted: each
    source's in `slack_sources.config_of`'s places (its row's config, else its sync
    state's copy), a source with neither left out; `source_links.MAX_SLACK_TEAMS` at most."""
    return await store.slack_team_ids(org, namespace)


async def document_address(org: str, namespace: str, value: str) -> str | None:
    """The address of the stored document `value` names (`document_addresses_in`); None
    when it names none."""
    return (await document_addresses_in(org, namespace, [value]))[value]


async def document_addresses_in(
    org: str, namespace: str, values: Sequence[str], *, src: KnowledgeSource | None = None
) -> dict[str, str | None]:
    """For each of `values`, keyed as given, the address of the stored document of the
    namespace it names, live or a tombstone still in its restore window: the first of
    its `source_links.document_addresses` that is one, else None. One value names one
    document, and its forms come most likely first (the thread a Slack link points at
    before its channel-day). With `src`, each form is read as `src` stores its copy
    (`domain.stored_uri`: a mirrored source's, in its mirror, with its suffix). One
    team-id read, only when a value is a Slack message link, and one head read over every
    candidate."""
    # in-body: restore's own imports reach this module
    from server.knowledge.app import restore

    teams = await slack_team_ids(org, namespace) if any(map(is_slack_message_link, values)) else ()
    candidates = {
        v: list(
            dict.fromkeys(
                domain.stored_uri(src, a) if src is not None else a
                for a in document_addresses(v, slack_team_ids=teams)
            )
        )
        for v in values
    }
    heads = await document_state.head_facts(
        org, namespace, {a for found in candidates.values() for a in found}
    )
    floor = utc_now() - restore.RESTORE_WINDOW

    def stored(address: str) -> bool:
        head = heads.get(address)
        if head is None:
            return False
        if not head.deleted:
            return True
        deleted_at = as_aware_utc(head.superseded_at)
        return deleted_at is not None and deleted_at >= floor

    return {v: next(filter(stored, found), None) for v, found in candidates.items()}


async def handle_knowledge_source_inspect(
    input: KnowledgeSourceInspectInput,
) -> KnowledgeSourceInspectOutput:
    from server.knowledge.app import slack_sources, tracker_sources  # they import this module

    plan = await _inspect_plan(input)
    with private_work() if plan.marked else contextlib.nullcontext():
        src = await _source_or_404(input.org, input.namespace, input.name)
        caller = _Caller()
        viewer = _WorkerViewer(caller)
        owned, details = await _source_access(src, caller)
        states = await _inspected_states(src, details)
        detail = _state_detail(states.get(src.name))
        assigned, assignment = _assignment(src, detail)
        registration = await _worker_registration(src, viewer, states.get(src.name), resources=True)
        lists = await exclusion_store.read(src.org, src.namespace, [src.name])
        excluded = _exclusions(src, lists.get(src.name))
        views = await _governance(
            src.org, src.namespace, [src], states if _inspect_reads_state(src, details) else None
        )
        seen = await source_items_view.read(
            src.org,
            src.namespace,
            [src] if details else [],
            admin=lambda s: _channel_admin(s, viewer),
            admin_role=viewer.admin,
            plan=plan,
            op="knowledge.source.inspect",
        )
        # A slack or tracker source answers the items its viewer is shown.
        shown = (
            await slack_sources.listed(
                src, states.get(src.name), {}, views.get(src.name), seen, whole=True
            )
            | await tracker_sources.listed(src, states.get(src.name), seen)
            if details
            else {}
        )
        items = shown.pop("items", src.items) if details else []
        cards = await catalog_admin.cards_of(
            [src], op="knowledge.source.inspect", admin=lambda: viewer.admin(src), items=True
        )
        contracts = await contract_view.views(
            [src],
            {src.name: detail},
            cards.contracts,
            admin=lambda: viewer.admin(src),
            op="knowledge.source.inspect",
        )
        mapped = await _reads_as_shown(src, viewer)
        output = KnowledgeSourceInspectOutput(
            name=src.name,
            kind=domain.wire_kind(src),
            credential_mode=src.credential_mode,
            access=src.access,
            owner_subject=await _owner_shown(src, details, viewer),
            crawl_options=src.crawl_options if details and src.credential_mode == "crawl" else {},
            owned_by_caller=owned or registration.owned,
            paused=src.paused or registration.paused or bool(assignment and assignment.paused),
            **(assigned or {"items": items}),
            include=_answered_include(src) if details else [],
            config=await _config_shown(src, details, viewer),
            created_by=src.created_by if details else "",
            created_at=_iso(src.created_at),
            sync=await _sync_for_viewer(
                src,
                states.get(src.name),
                detail,
                utc_now(),
                viewer,
                details=details,
                excluded=excluded,
            ),
            access_rule=_access_rule(
                src,
                items_shown=details or bool(assigned),
                assignment=assignment,
            ),
            mine_decisions=domain.mines(src),
            discover_org_wide=src.discover_org_wide,
            reads_as=mapped.mapping,
            reads_as_person=mapped.persons,
            reads_as_unchecked=mapped.unchecked,
            group_evidence=await _group_evidence_shown(src, viewer),
            identity_stream=src.identity_stream,
            identity_kind=src.identity_kind if src.identity_stream else "",
            repo=src.repo,
            **options_shown(src, shown=details),
            worker=registration.worker,
            assignment=_own_assignment(src, assignment),
            exclusions=[
                KnowledgeSourceExclusion(**e._asdict()) for e in _shown_exclusions(src, excluded)
            ],
            card=cards.summaries.get(src.name),
            contract=contracts.get(src.name),
            table_contract=await _table_contract(src, assignment, detail, viewer),
            **_participants(detail),
            **await _boards_shown(src, details=details),
            **shown,
        )
        if output.sync.copies_withheld is not None:
            output.sync.copies_withheld = await store.count_assigned_copies(
                src.org, src.namespace, src.source_id
            )
        await _fill_revocations(
            src.org,
            src.namespace,
            [src],
            [output.sync],
            [details],
            viewer,
            "knowledge.source.inspect",
        )
        await _fill_mailboxes([src], [output], states, viewer, op="knowledge.source.inspect")
        await _fill_access_counts(
            src.org,
            src.namespace,
            [src],
            [output],
            states,
            viewer,
            utc_now(),
            op="knowledge.source.inspect",
        )
        await _fill_documents(plan, src, output, owned=owned, details=details)
        if (
            src.credential_mode in ("shared", "crawl")
            and output.access_rule is not None
            and output.access_rule.reader_policy == domain.POLICY_SOURCE_PERMISSION_CHECKED
            and await _admin_reads(src, viewer)
        ):
            # A source no person owns: its state says whether the collection's copies are
            # current, which its administrators read. After the titles, as an owner's.
            output.permission_evidence = source_access.listing_state(plan, src)
        await _fill_decisions(src, output)
        await _fill_retirements(src, output, viewer)
        await _fill_rate(src, output, viewer, detail, details=details)
        await _fill_inspected_profile(src, output, counts=details and domain.served(src))
        await _fill_controls(src, output, views, viewer)
        await _fill_tiers([src], [output], viewer)
        output.archive_imports = await _archive_imports(src, viewer)
        await _fill_inspected_coverage(src, output, detail, viewer, details=details)
        return output


async def _boards_shown(src: KnowledgeSource, *, details: bool) -> dict[str, Any]:
    """A github source's boards, to a caller shown its `details`, as its last turns left
    them (`store.source_boards`): each board its items select, `pending` before its first
    listing, and while it has board rules, what they propose. No read for a source with
    neither."""
    if not details or src.kind != "github":
        return {}
    chosen = github_boards.selected(src.items)
    rules = kinds.option(src, github.BOARD_RULES.key)
    if not chosen and not rules:
        return {}
    state = await source_boards.read(src.org, src.namespace, src.name, src.source_id)
    entries = state["boards"]
    shown: dict[str, Any] = {
        "boards": [
            BoardView.model_validate({**entries.get(b.text(), {}), "board": b.text()})
            for b in chosen
        ]
    }
    if rules:
        shown["proposed_boards"] = [
            ProposedBoard.model_validate(p)
            for p in github_boards.open_proposals(state["proposed"], chosen)
        ]
        shown["proposals_capped"] = sum(state["capped_by_owner"].values())
    return shown


async def _fill_documents(
    plan: source_access.ReadPlan,
    src: KnowledgeSource,
    output: KnowledgeSourceInspectOutput,
    *,
    owned: bool,
    details: bool,
) -> None:
    """`output.documents` of `knowledge.source.inspect`: a mirrored source's titles the
    caller may read, with its permission evidence for an owner of a connected one, or the
    stored documents of a served source a read serves the caller (`_served_documents`),
    with their item times and holds."""
    if src.access == domain.MIRRORED_ACCESS and details:
        titles = await source_titles.collect(
            plan, src.namespace, limit=200, source_id=src.source_id
        )
        output.documents = [
            KnowledgeSourceDocument(
                source_uri=title.source_uri,
                title=title.title,
                source_revision=title.source_revision,
                ingested_at=_iso(title.ingested_at),
            )
            for title in titles
        ]
        maps = await _title_maps(src, titles)
        for doc, title in zip(output.documents, titles, strict=True):
            if (tm := maps.get(title.stored_at)) is not None:
                doc.item_time, doc.time_precision = _iso(tm.item_time), tm.time_precision
        for title in titles:
            source_publication.retain(title.proof)
        if src.credential_mode == "connected" and owned:
            # After the titles: a plan that failed while they were read is not `fresh`.
            output.permission_evidence = source_access.listing_state(plan, src)
    elif domain.served(src):
        docs = await _served_documents(src)
        held = await legal_holds.fill_sources(src.org, src.namespace, [output])
        uris = [str(d.get("source_uri") or "") for d in docs]
        precisions = await _fill_turn_times(src, output, uris) if details else {}
        output.documents = [
            KnowledgeSourceDocument(
                source_uri=uri,
                title=str(d.get("title") or ""),
                source_revision=str(d.get("source_revision") or ""),
                ingested_at=_iso(d.get("ingested_at")),
                # What an exclusion of the document stores as its upstream id.
                document_id=str(d.get("document_id") or uri),
                item_time=_iso(parse_time(str(d.get("source_modified_at") or ""))),
                time_precision=precisions.get(uri, ""),
            )
            for uri, d in zip(uris, docs, strict=True)
        ]
        for doc, d in zip(output.documents, docs, strict=True):
            doc.on_hold, doc.hold_ids = legal_holds.document_hold_fields(
                held, doc.source_uri, d.get("tags") or ()
            )


async def _served_documents(src: KnowledgeSource) -> list[dict[str, Any]]:
    """The stored documents of a source shown to every reader of its namespace
    (`store.source_documents`), less those a read leaves out for the caller: a source
    withheld past its deletion bound (`copy_freshness.served`) and a row the caller's label
    condition hides (`documents.label_hidden`). Every reader of the namespace calls
    inspect, so it names no document a search would not serve them."""
    docs = await store.source_documents(src.org, src.namespace, domain.source_tag(src.name))
    uris = [str(d.get("source_uri") or "") for d in docs]
    served = await copy_freshness.served(src.org, src.namespace, uris)
    kept = set(served) - await documents_repo.label_hidden(src.org, src.namespace, served)
    return [d for d, uri in zip(docs, uris, strict=True) if uri in kept]


async def _inspect_plan(input: KnowledgeSourceInspectInput) -> source_access.ReadPlan:
    """The read plan of `knowledge.source.inspect`, refused where a field class is hidden
    from the caller: the source's profile's facet rules spell the values they derive, and
    its documents' titles are served as stored."""
    await field_masking.refuse_hidden(input.org, [input.namespace], "knowledge.source.inspect")
    return await source_access.prepare(input.org, [input.namespace])


async def _fill_inspected_profile(
    src: KnowledgeSource, output: KnowledgeSourceInspectOutput, *, counts: bool
) -> None:
    """The source's stored link profile and its version, as the profile file of
    `update --profile-file` holds it, and its re-derivation, with the lap's counts where
    `counts`; none for a source worker's own registration, which takes no profile, and
    no re-derivation for a source assigned to a worker subject, whose copies take its
    profile at their next upload (`_set_profile`). A stored row that does not decode, or
    a read that fails, leaves them out and is noted: the rest of the answer stands."""
    assigned = domain.is_assigned(src)
    if domain.is_worker_source(src) and not assigned:
        return
    # Imported here: the re-derivation imports the mirrors, which import this module.
    from server.knowledge.app import item_derive

    try:
        stored = await source_profile.read(src)
    except Exception as e:  # noqa: BLE001 — the link profile must not fail the source's inspect
        degradations.partial("knowledge.source.inspect", "profile_unread", e)
        return
    output.profile, output.profile_version = stored.profile, stored.version
    if assigned:
        return
    try:
        output.derivation = await item_derive.shown_derivation(src, stored, counts=counts)
    except Exception as e:  # noqa: BLE001 — the re-derivation must not fail the source's inspect
        degradations.partial("knowledge.source.inspect", "derivation_unread", e)


def _inspect_reads_state(src: KnowledgeSource, details: bool) -> bool:
    """Whether inspect reads `src`'s sync state: of a source whose details the caller is
    shown, and of a worker source, for its `sync` or its `worker` block, and an assigned
    source's for its reader's options."""
    return details or domain.is_worker_source(src)


async def _inspected_states(src: KnowledgeSource, details: bool) -> dict[str, dict[str, str]]:
    """`src`'s sync state as inspect reads it ({name: state}; {} when it reads none,
    `_inspect_reads_state`), sequentially, as the pass records are read
    (`_fill_inspected_coverage`): one source's state is one row."""
    if not _inspect_reads_state(src, details):
        return {}
    with sequential_reads():
        return await store.read_states(src.org, src.namespace, {src.name: src.source_id})


async def _fill_inspected_coverage(
    src: KnowledgeSource,
    output: KnowledgeSourceInspectOutput,
    detail: dict[str, Any],
    viewer: _WorkerViewer,
    *,
    details: bool,
) -> None:
    """Inspect's `progress`, `last_good_pass` and `unread` (with its sampled items) of
    `src`, from the sync-state `detail` the handler read (`_inspected_states`), with
    sequential consistency as that read: inspect right after a turn shows the pass it
    recorded and the listing it wrote, with the rows it sampled. A state the handler did
    not read is read here once, only for a caller shown the source's counts or one whose
    unread record that row holds (an administrator of the namespace, of a source not every
    item of which is private). The mirror is read once for both, for a caller shown its
    figures."""
    figures_shown = mirror_figures_shown()
    reread = not _inspect_reads_state(src, details) and (
        figures_shown
        or counts_shown(src)
        or (not source_unread.all_private(src) and await viewer.admin(src))
    )
    with sequential_reads():
        if reread:
            states = await store.read_states(src.org, src.namespace, {src.name: src.source_id})
            detail = _state_detail(states.get(src.name))
        await _fill_coverage(
            src.org,
            src.namespace,
            [src],
            [output],
            {src.name: detail},
            viewer,
            op="knowledge.source.inspect",
            mirror_figures_shown=figures_shown,
            sync_block_shown={src.name} if _sync_block_shown(src, details) else (),
            include_samples=True,
        )


async def _list_rates(
    org: str, rated: Sequence[KnowledgeSource], viewer: _WorkerViewer
) -> dict[str, KnowledgeSourceRate]:
    """The budgets of a namespace's sources by source id, in one read, to a namespace
    admin, of the sources `rated` names (`_rate_shown`); {} for anyone else, who costs no
    read, and when the store did not answer."""
    if not rated or not await viewer.admin(rated[0]):
        return {}
    return await sync_health.rate_views(org, rated, admin=True, op="knowledge.source.list") or {}


async def _fill_rate(
    src: KnowledgeSource,
    output: KnowledgeSourceInspectOutput,
    viewer: _WorkerViewer,
    detail: Mapping[str, Any],
    *,
    details: bool,
) -> None:
    """The source's budget and declared rate, for a namespace admin alone where
    `_rate_shown` allows it (`details`, whether the caller is shown the source's
    details): the declared rate of a source that takes one, an assigned source's from
    its sync detail (`detail`), another's from its row; none for a crawl source or
    another worker row."""
    if not _rate_shown(src, details) or not await viewer.admin(src):
        return
    rates = await sync_health.rate_views(src.org, [src], admin=True, op="knowledge.source.inspect")
    output.rate = (rates or {}).get(src.source_id)
    if domain.is_assigned(src):
        stored = rate_budget.parsed(detail.get(rate_budget.DETAIL_KEY)) or {}
    elif domain.is_worker_source(src) or src.credential_mode == "crawl":
        return
    else:
        stored = src.rate_budget
    output.rate_budget = KnowledgeSourceRateBudget(**stored)


async def _archive_imports(
    src: KnowledgeSource, viewer: _WorkerViewer
) -> list[KnowledgeSourceArchiveImport]:
    """A chat source's archive import jobs, its open one, a preview waiting for its confirm
    and those that moved last, for its namespace's admins alone; [] for anyone else and for
    another kind. A failed read raises, as inspect's other reads of the source do."""
    if src.kind not in ARCHIVE_KINDS or not await viewer.admin(src):
        return []
    from server.knowledge.app import archive_import  # it imports this module

    return await archive_import.jobs_for_inspect(src)


async def _fill_turn_times(
    src: KnowledgeSource, output: KnowledgeSourceInspectOutput, uris: list[str]
) -> dict[str, str]:
    """The source's meeting and chat documents by their turn maps' precision into
    `output` ({} when it holds none), and the precision of each of `uris`; nothing for a
    source whose documents get no turn map (`domain.turn_mapped`), so no count of
    `pending` waits for a map nothing writes. A failed read leaves both empty."""
    if not domain.turn_mapped(src):
        return {}
    namespace, tag = domain.home(src)
    try:
        counts = await discussion_turns.precision_counts(src.org, namespace, tag)
        precisions = await discussion_turns.precisions_of(src.org, namespace, uris)
    except Exception as e:  # noqa: BLE001 — the turn times must not fail the source's inspect
        degradations.partial("knowledge.source.inspect", "turn_times_unread", e)
        return {}
    output.time_precision_counts = counts if any(counts.values()) else {}
    return precisions


async def _title_maps(
    src: KnowledgeSource, titles: list[source_titles.Title]
) -> dict[tuple[str, str], TurnMap]:
    """Where each of a mirrored source's checked titles is stored -> the header of its
    map at the title's revision, from one read in the private scope the titles were read
    in. Nothing for a source whose documents get no turn map, for no title, and on a
    failed read, which leaves no note: a mirror's read says nothing of itself."""
    if not domain.turn_mapped(src) or not titles:
        return {}
    keys = [(*title.stored_at, title.revision) for title in titles]
    with private_work():
        try:
            maps = await discussion_turns.turn_maps_many(src.org, keys, with_turns=False)
        except Exception:  # noqa: BLE001 — the turn times must not fail the source's inspect
            return {}
    return {(ns, uri): tm for (ns, uri, _revision), tm in maps.items()}


async def _fill_decisions(src: KnowledgeSource, output: KnowledgeSourceInspectOutput) -> None:
    """The decisions mined from the source's documents: what the cascade did after a
    removal (`cascade`) and what a removal would do now (`decisions`). A failed read leaves
    the zero counts."""
    try:
        done = await decision_lineage.cascade_by_source(src.org, src.namespace, src.name)
        live = await decision_lineage.source_decisions(src.org, src.namespace, src.name)
    except Exception as e:  # noqa: BLE001 — the counts must not fail the source's inspect
        degradations.partial("knowledge.source.inspect", "decision_counts_unread", e)
        return
    output.cascade = CascadeCounts(retired=done.retired, deleted=done.deleted, kept=done.kept)
    output.decisions = SourceDecisions(unfrozen=live.unfrozen, frozen=live.frozen)


async def _fill_retirements(
    src: KnowledgeSource, output: KnowledgeSourceInspectOutput, viewer: _WorkerViewer
) -> None:
    """How the source's documents were retired and removed over the last
    RETIREMENT_WINDOW_DAYS, where they live, for an admin of its namespace (`viewer`'s
    check); for a mirrored source, whose counts would tell of copies the caller may not
    read, for a platform admin alone. Anyone else, a read narrowed to an audience and a
    failed read leave None."""
    from server.knowledge.app import mirrors  # it imports this module

    if src.access == domain.MIRRORED_ACCESS:
        if not mirror_figures_shown():
            return
    elif not await viewer.admin(src):
        return
    name, days = src.name, RETIREMENT_WINDOW_DAYS
    try:
        if src.access == domain.MIRRORED_ACCESS and not src.mirror:
            # The registry row names no mirror: the namespace's live one holds the copies.
            src = dataclasses.replace(src, mirror=await mirrors.live_mirror(src.org, src.namespace))
            if not src.mirror:  # none made yet: nothing synced, so nothing retired
                output.retirements = SourceRetirements(days=days)
                return
        namespace = domain.home(src)[0]
        counts, last = await asyncio.gather(
            removals_store.retirement_summary(src.org, namespace, source_name=name, days=days),
            removals_store.last_listing(src.org, namespace, source_name=name, days=days),
        )
    except Exception as e:  # noqa: BLE001 — the retirements must not fail the source's inspect
        degradations.partial("knowledge.source.inspect", "retirements_unread", e)
        return
    output.retirements = SourceRetirements(
        days=RETIREMENT_WINDOW_DAYS,
        counts=[
            RetirementCount(
                mechanism=c.mechanism, cause=c.cause, count=c.count, last_at=_iso(c.last_at)
            )
            for c in counts
        ],
        last_listing=None
        if last is None
        else ListingDecision(
            at=_iso(last.at),
            pass_id=last.pass_id,
            listing_count=last.listing_count,
            listing_digest=last.listing_digest,
            profile_digest=last.profile_digest,
            retired=last.retired,
        ),
    )


async def handle_knowledge_source_add(input: KnowledgeSourceAddInput) -> KnowledgeSourceAddOutput:
    if input.profile is None:
        return await _add(input)
    # Checked before the source is stored: a refused profile stores no source, so its
    # retry is no duplicate name. The apply after the store checks again under the lease,
    # writes the rules, and then moves the field class watermark if they change a class.
    # A dry run writes no profile row, so it does not wait for the gate.
    await require_source_admin(input.org, input.namespace, source_profile.ADMIN_REASON)
    merged = profiles.merge(profiles.SourceProfile(), input.profile)
    if not input.dry_run:
        await source_profile.require_open()
    await source_profile.validate_all(input.org, input.namespace, merged, kind=_kind_of(input))
    if not input.dry_run:
        name = domain.normalize_name(input.name)
        await source_profile.check_classes(input.org, input.namespace, name, merged)
        await source_profile.require_backports_open(merged)
        await source_profile.require_schemes_open(merged)
    out = await _add(input)
    if input.dry_run:
        return out
    try:
        with sequential_reads():
            src = await _source_or_404(input.org, input.namespace, out.name)
        out.profile = await source_profile.apply(src, input.profile)
    except Exception as e:  # noqa: BLE001 — the stored source must be answered
        # Refused, its retry would read as a duplicate name: the answer leaves `profile`
        # out and `degraded` names why, and an update applies the profile.
        log.warning("source %s stored without its profile: %s", out.name, type(e).__name__)
        degradations.partial("knowledge.source.add", "profile_not_stored", e)
    return out


def _kind_of(input: KnowledgeSourceAddInput) -> str:
    """The kind an add stores: what its profile is checked under and its source holds."""
    return input.kind.strip().lower()


async def _add(input: KnowledgeSourceAddInput) -> KnowledgeSourceAddOutput:
    _require_self_service()
    name = domain.normalize_name(input.name)
    if not domain.valid_name(name):
        raise ValidationError(
            "source name: 2-32 lower-case letters, digits, - or _, starting with a letter",
            code="BAD_NAME",
        )
    kind = _kind_of(input)
    _require_kind(kind)
    admitted = await source_tiers.admit(
        input.org,
        input.namespace,
        input.tier,
        input.tier_override_reason,
        what=f"source {name!r}",
        dry_run=input.dry_run,
    )
    out = await _add_admitted(input, name, kind, admitted)
    out.tier_check = environment_tier.view(admitted.check, admin=True)
    return out


async def _add_admitted(
    input: KnowledgeSourceAddInput, name: str, kind: str, admitted: source_tiers.Admitted
) -> KnowledgeSourceAddOutput:
    """The add of a source whose tier `admitted` admitted, by its credential mode."""
    from server.knowledge.app import slack_sources  # it imports this module

    tier = {"tier": admitted.tier, "tier_override": admitted.override_json}
    controls, rules = _add_controls(input, name, kind), _add_rules(input, name, kind)
    backfill = slack_sources.require_add_fields(input, kind)
    sent = [f for f in ("items", "links") if getattr(input, f) is not None]
    config, items = _registration(input, kind, sent)
    _require_boards_within(kind, items)
    if input.repo.strip() and input.credential_mode != "shared":
        raise BadConfigError(_MIRRORED_REPO)
    if input.credential_mode != "shared" and catalog_admin.card_fields_sent(input):
        raise BadConfigError(_CARD_AFTER_ADD, reason="card_after_add")
    options = sent_options(input.kind_options)
    if options and not kinds.takes_options(kind, input.credential_mode):
        raise BadConfigError(_NO_KIND_OPTIONS, reason="kind_options")
    # On an add each option set is one sent: the gate reads the same keys.
    options = kinds.parse_kind_options(kind, options, prior={})
    if notion_kind.UNSHARE_BOUND.key in options:
        # A new source stores and lists no page yet: its sync turns' floor alone.
        _require_unshare_held(
            options[notion_kind.UNSHARE_BOUND.key], notion_kind.unshare_turn_floor_s(), 0
        )
    budget = await _added_rate_budget(input, kind)
    if input.discover_org_wide:
        await _require_discovery(input.org, input.namespace, dry_run=input.dry_run)
    if input.credential_mode == "crawl":
        from server.knowledge.app.crawl_sources import add as add_crawl

        return await add_crawl(input, name=name, kind=kind, config=config, items=items, **tier)
    if input.crawl_options is not None:
        raise BadConfigError("crawl_options requires crawl credential mode")
    if input.credential_mode == "connected":
        from server.knowledge.app.connected_sources import add

        return await add(
            input,
            name=name,
            kind=kind,
            config=config,
            items=items,
            sent=sent,
            budget=budget,
            **tier,
        )
    source_id = str(uuid.uuid4())
    with source_draw.adding_scope(
        input.org,
        input.namespace,
        name,
        kind,
        source_id=source_id,
        dry_run=input.dry_run,
        budget=budget,
    ):
        return await _add_shared(
            input,
            source_id=source_id,
            name=name,
            kind=kind,
            controls=controls,
            rules=rules,
            backfill=backfill,
            sent=sent,
            config=config,
            items=items,
            options=options,
            budget=budget,
            **tier,
        )


def _sent_rate_budget(sent: KnowledgeSourceRateBudget | None) -> dict[str, Any] | None:
    """A sent declared rate as it is stored ({} clears it); None when none was sent."""
    return None if sent is None else rate_budget.stored(sent.model_dump())


async def _added_rate_budget(input: KnowledgeSourceAddInput, kind: str) -> dict[str, Any]:
    """The declared rate an add stores, checked: {} for none. A crawl source takes none,
    and setting one needs namespace administration, beyond the writer role an add needs."""
    budget = _sent_rate_budget(input.rate_budget)
    if budget is not None and input.credential_mode == "crawl":
        raise BadConfigError(_RATE_CRAWL, reason="rate_budget")
    if not budget:
        return {}
    source_draw.check_rate_budget(kind, budget)
    await require_source_admin(input.org, input.namespace, refused=_RATE_ADMIN)
    return budget


async def _require_discovery(org: str, namespace: str, *, dry_run: bool = False) -> None:
    """Turning `discover_org_wide` on: a namespace administrator's call, written only once
    every live process reads the option, since an older build's rewrite would drop it and
    its crawl reads a crawl source's options that hold it as unavailable. A dry run writes
    nothing, so it does not wait."""
    await require_source_admin(org, namespace, refused=_DISCOVERY_ADMIN)
    if not dry_run:
        await machines.require_fleet(ch.get_client(), DISCOVERABILITY_MIGRATION)


async def _add_shared(
    input: KnowledgeSourceAddInput,
    *,
    source_id: str,
    name: str,
    kind: str,
    controls: tuple[controls_domain.Controls, str] | None,
    rules: list[Rule],
    backfill: int,
    sent: list[str],
    config: dict[str, Any],
    items: list[dict[str, Any]],
    options: dict[str, Any],
    budget: dict[str, Any],
    tier: str,
    tier_override: str,
) -> KnowledgeSourceAddOutput:
    """`knowledge.source.add` of a source holding its own credential, as `source_id`,
    inside the scope its probes draw in; `options` are its parsed kind options, `budget`
    its checked declared rate, and `tier` and `tier_override` what its admission stores."""
    from server.knowledge.app import slack_sources  # it imports this module

    await require_source_admin(input.org, input.namespace)
    mine = _mined_on_add(input, kind, options)
    if kind == "slack":
        await slack_sources.require_private_allowed(input, options)
    if kind == "linear":
        _require_private_teams(items, options)
    # Before any store request: the notice is what the person must give first.
    await slack_sources.require_attested(
        input, kind, backfill, items, retention_days=_retention_days(controls)
    )
    attendees = _recording_attendees(input, kind)
    notice = await _recording_add_notice(input, kind)
    if not input.credential.strip():
        raise ValidationError("a credential is required", code="CREDENTIAL_REFUSED")
    await _require_source_namespace(input.org, input.namespace)
    repo = await _source_repo(input.org, input.repo)
    await _require_no_erasure(input.org, input.namespace)
    await _require_free(input.org, input.namespace, name)
    # A deployment that cannot store the credential says so before the probe.
    _require_sealable(input.credential)
    await _require_rules_checkable(kind, rules, input.credential)
    items = await _resolved_new(input, kind, items, sent)
    if not input.dry_run:
        # The probe only turns a recursive folder into a drive, neither of which the
        # id-list form holds; a dry run stores nothing.
        # A Slack source's stored config is built after the probe: its window is the
        # one shape of it the gate reads.
        stored = {**config, "backfill_days": backfill} if kind == "slack" else config
        await source_gates.require_fleet(
            max(
                source_gates.gate_of(kind, items, options, stored),
                source_gates.credential_gate(kind, input.credential),
            )
        )
        await _require_governance_fleet(kind, controls, rules)
    card_sent = catalog_admin.card_fields_sent(input)
    card = (
        await catalog_admin.check_add_card(
            input.org, input.namespace, name, kind, card_sent, dry_run=input.dry_run
        )
        if card_sent
        else None
    )
    private = domain.private_access(kind, options)
    probe, items, config, initial, found = await _probe_new(
        input, kind, items, config, backfill, private=bool(private)
    )
    if attendees:
        _require_participants_readable(probe)
    if kind == "slack":
        await slack_sources.require_one_audience(
            input.org, input.namespace, config["team_id"], private=bool(private), name=name
        )
    src = KnowledgeSource(
        org=input.org,
        namespace=input.namespace,
        name=name,
        kind=kind,
        source_id=source_id,
        config=config,
        items=items,
        mine_decisions=mine,
        repo=repo,
        kind_options=_options_probed(input, kind, options, probe),
        rate_budget=budget,
        discover_org_wide=bool(input.discover_org_wide),
        created_by=acting_subject(),
        # Member access keeps each copy in the namespace's mirror, for the channel's or
        # the team's current members, and a participants audience each meeting's for its
        # attendees.
        access=(
            domain.MIRRORED_ACCESS if private == "members" or attendees else domain.NAMESPACE_ACCESS
        ),
        tier=tier,
        tier_override=tier_override,
    )
    src = _with_credential(src, input.credential)
    _require_governable_add(src, controls, rules)
    if kind == "github":
        probe = probe.model_copy(update={"checks": [*probe.checks, _mode_check(src)]})
    shown = {"notice": notice} | await slack_sources.add_answer(
        input, src, probe, initial, backfill, retention_days=_retention_days(controls)
    )
    out = KnowledgeSourceAddOutput(
        name=name,
        kind=kind,
        namespace=input.namespace,
        items=src.items,
        include=_answered_include(src),
        config=domain.answered_config(src),
        probe=probe,
        dry_run=input.dry_run,
        access_rule=_access_rule(src, items_shown=True),
        repo=src.repo,
        **options_shown(src),
        recording_links=input.recording_links,
        card=card,
        **shown,
    )
    if input.dry_run:
        governance = (
            controls[0] if controls else controls_domain.defaults(kind, source_id),
            RuleSet(tuple(rules), kind=kind),
        )
        out.transcription, out.transcription_unread = await _transcription(
            src, input.credential, found, governance
        )
        return out
    await _land_add(src, controls, rules, card_sent, initial, private=bool(private))
    catalog_admin.start_index(src)
    return out


async def _land_add(
    src: KnowledgeSource,
    controls: tuple[controls_domain.Controls, str] | None,
    rules: list[Rule],
    card_sent: dict[str, Any],
    initial: dict[str, Any],
    *,
    private: bool,
) -> None:
    """Writes the checked new source `src` under its namespace's sources lease: its
    state, controls, rules and card before its row goes active, once the checks the
    probe ran outside the lease hold again. `initial` is its first state detail."""
    from server.knowledge.app import slack_sources  # it imports this module

    org, namespace, name = src.org, src.namespace, src.name
    # Made before the lease, which making it takes: a mirrored source's channels start
    # under the mirror, so no channel's name is written in the namespace row.
    mirror = await _mirror_for_add(src)
    async with sources_lease(org, namespace):
        # Under the lease nothing else writes this namespace's sources, so the checks
        # hold until the insert: the probe took seconds and ran outside it.
        # A namespace deleted during the probe (code.repo.remove deletes its own) has
        # retired its sources under this lease; the add must not land after it.
        with sequential_reads():
            await _require_source_namespace(org, namespace)
            await _require_no_erasure(org, namespace)
        await _require_free(org, namespace, name)
        if src.kind == "slack":
            await slack_sources.require_one_audience(
                org, namespace, src.config["team_id"], private=private, name=name
            )
        card_changes = await catalog_admin.add_card_changes(src, card_sent) if card_sent else {}
        # A new source starts with a full listing, never on the stamp an earlier
        # source of this name left; reset before the row goes active. A slack source's
        # starts with its channels' entries and the copy of its config.
        if mirror:
            await store.write_state(
                org, mirror, src.source_id, source_id=src.source_id, state_value="", detail=initial
            )
        await store.write_state(
            org,
            namespace,
            name,
            source_id=src.source_id,
            state_value="",
            detail={} if mirror else initial,
        )
        await _insert_add_controls(src, controls)
        await _insert_add_rules(src, rules)  # both before the row goes active
        if card_changes:
            await catalog_admin.insert_add_card(src, card_changes)
        await store.insert_source(src)


async def _mirror_for_add(src: KnowledgeSource) -> str:
    """The mirror a new mirrored slack or recording source's state starts in, made when
    the namespace has none; '' for every other source."""
    if not (domain.slack_mirrored(src) or domain.recording_mirrored(src)):
        return ""
    from server.knowledge.app import mirrors  # it imports this module

    async def still_current() -> None:
        await _require_source_namespace(src.org, src.namespace)
        await _require_no_erasure(src.org, src.namespace)

    return await mirrors.ensure_mirror(src.org, src.namespace, still_current=still_current)


def _recording_attendees(input: KnowledgeSourceAddInput, kind: str) -> bool:
    """Whether a recording add keeps each meeting's copy for its attendees (`audience:
    participants`), in the namespace's mirror: refused (`mirrored_sources_off`) before
    any store request while mirrored sources are off or sign-in is not required."""
    if kind != "recording" or input.config is None:
        return False
    if recording_scope.parse(input.config)[0].audience != "participants":
        return False
    _require_participants_mirror()
    return True


def _require_participants_mirror() -> None:
    """A participants audience keeps its copies in the namespace's mirror: refused with
    `mirrored_sources_off` while mirrored sources are off or sign-in is not required."""
    if refused := mirror_refusal(
        "config.audience: participants", without_sign_in=domain.REASON_MIRRORED_SOURCES_OFF
    ):
        raise refused


def _require_participants_readable(probe: KnowledgeSourceProbe) -> None:
    """A participants audience's access lists name each meeting's participants, which only
    a credential that reads them can give."""
    from server.clients import recording

    if probe.participants != "available":
        raise BadConfigError(
            f"config.audience: participants needs the {recording.PARTICIPANTS_SCOPE_NAMED} scope",
            reason="participants_scope_required",
        )


async def _recording_add_notice(input: KnowledgeSourceAddInput, kind: str) -> str:
    """The participant notice of a recording add read by scope; NOTICE_REQUIRED with it,
    before any store request, for an add that writes without the statement. '' for any
    other add."""
    if kind != "recording" or input.config is None:
        return ""
    rs, notified = recording_scope.parse(input.config)
    return await _recording_notice(input.org, input.namespace, rs, notified, dry_run=input.dry_run)


async def _recording_notice(
    org: str, namespace: str, rs: recording_scope.RecordingScope, notified: bool, *, dry_run: bool
) -> str:
    """The notice a recording scope needs, refused when a write is not attested; '' for an
    ids scope."""
    notice = await source_notices.recording_notice(
        org, namespace, rs, attested=notified and not dry_run
    )
    if rs.scope != "ids":
        source_notices.require_notified(
            notice,
            attested=notified,
            dry_run=dry_run,
            message=source_notices.NOTICE_REQUIRED,
            reason="notice_required",
        )
    return notice


def _retention_days(controls: tuple[controls_domain.Controls, str] | None) -> int:
    """The retention an add starts the source with, as its notice names it; 0 for none."""
    return controls[0].retention_days if controls is not None else 0


def _add_rules(input: KnowledgeSourceAddInput, name: str, kind: str) -> list[Rule]:
    """The exclusion rules an add sets, parsed before any probe: in force before the
    source's first sync pass. A document rule is refused (a new source holds no document
    yet); a crawl or connected source keeps its copies elsewhere and takes none."""
    if not input.rules:
        return []
    if input.credential_mode in ("crawl", "connected"):
        raise controls_domain.not_governable(name)
    out: list[Rule] = []
    for i, r in enumerate(input.rules):
        if r.kind == "document":
            raise BadConfigError(
                f"rules[{i}]: a new source holds no document yet; exclude one once it is stored.",
                reason="rule_kind",
                index=i,
            )
        if r.reason is not None or r.requester.strip():
            raise BadConfigError(
                f"rules[{i}]: reason and requester go with a document rule only",
                reason="field_not_for_kind",
                index=i,
            )
        try:
            rule_kind, value, keys = parse_rule(kind, r.kind, r.value, r.note.strip())
        except BadConfigError as e:
            raise BadConfigError(f"rules[{i}]: {e.message}", **{**e.extra, "index": i}) from None
        out.append(Rule(f"add:{i}", rule_kind, value, keys, r.note.strip(), "", utc_now()))
    return out


async def _require_rules_checkable(kind: str, rules: Sequence[Rule], credential: str) -> None:
    """A recording source's participant rule needs a credential that reads attendees, a
    Slack source's by email or name the scopes that read them."""
    people = [r for r in rules if r.kind == "participant"]
    if kind == "recording" and people:
        from server.knowledge.app import source_rules  # it imports this module

        await source_rules.require_participants_readable(credential)
    if kind == "slack" and people:
        from server.knowledge.app import slack_sources  # it imports this module

        await slack_sources.require_rule_scopes(credential, people)


def _require_governable_add(
    src: KnowledgeSource,
    controls: tuple[controls_domain.Controls, str] | None,
    rules: Sequence[Rule],
) -> None:
    """Rules apply to a source Loom serves from its own copies or writes into the mirror
    (`governed`), retention and recording links only to one it serves from the namespace.
    A recording source kept for each meeting's attendees answers why with the sentence
    its form shows."""
    if rules and not domain.governed(src):
        raise controls_domain.not_governable(src.name)
    if controls is not None and not domain.served(src):
        raise controls_domain.retention_not_governable(src)


async def _require_governance_fleet(
    kind: str, controls: tuple[controls_domain.Controls, str] | None, rules: Sequence[Rule]
) -> None:
    """An add that sets controls waits for every live replica to read source controls,
    and its kind's retention when it sets one, and one that sets rules for every live
    replica to read exclusion rules, and their field kinds when it sets one."""
    from server.knowledge.app import source_controls, source_rules  # they import this module

    if controls is not None:
        await source_controls.require_controls_fleet(kind, controls[0].retention_days)
    if rules:
        await source_rules.require_rules_fleet(rules)


async def _insert_add_rules(src: KnowledgeSource, rules: Sequence[Rule]) -> None:
    """The rules an add sets, under the sources lease before the source row goes active:
    three statements (the next rule number, a version, one insert)."""
    if not rules:
        return
    first = await rules_store.next_rule_no(src.org, src.namespace, src.name)
    version = await rules_store.rules_next_version(src.org, src.namespace, src.name)
    actor, now = writer_actor(), utc_now()
    await rules_store.insert(
        [
            rules_store.rule_row(
                src,
                dataclasses.replace(r, rule_id=f"r_{first + k}", created_at=now),
                actor=actor,
                version=version,
            )
            for k, r in enumerate(rules)
        ]
    )


async def _insert_add_controls(
    src: KnowledgeSource, asked: tuple[controls_domain.Controls, str] | None
) -> None:
    """The controls an add sets, in force before the source's first sync pass: written
    under the sources lease, before the source row goes active."""
    if asked is None:
        return
    controls, raw_scope = asked
    version = await controls_store.controls_next_version(src.org, src.namespace, src.name)
    row = controls_store.controls_row(
        src,
        dataclasses.replace(controls, source_id=src.source_id),
        raw_scope,
        actor=writer_actor(),
        version=version,
    )
    await controls_store.insert_controls([row])


def _add_controls(
    input: KnowledgeSourceAddInput, name: str, kind: str
) -> tuple[controls_domain.Controls, str] | None:
    """The controls an add sets, its `retention` (follow-the-store included: a new source
    stores nothing to check, so it is on at once) and `recording_links`, validated before
    any probe (a dry run validates and writes nothing), with the scope it sent; None when
    it sets nothing. A crawl or connected source keeps its copies elsewhere and takes
    none."""
    if input.recording_links and kind != "recording":
        raise BadConfigError("recording_links applies to a recording source")
    asked = input.retention
    retention = asked is not None and bool(
        asked.retention_days or asked.retention_scope or asked.follow_store
    )
    if not retention and not input.recording_links:
        return None
    if input.credential_mode in ("crawl", "connected"):
        raise controls_domain.not_governable(name)
    blank = controls_domain.StoredControls(controls_domain.defaults(kind, ""), "")
    controls, raw_scope = blank.controls, ""
    if asked is not None and retention:
        request = controls_domain.RetentionRequest(
            asked.retention_days, asked.retention_scope, asked.follow_store or None
        )
        controls = controls_domain.merge(kind, blank, request)
        raw_scope = asked.retention_scope or ""
    if controls.retention_days and kind not in controls_domain.RETENTION_KINDS:
        raise controls_domain.kind_not_ready(kind)
    return dataclasses.replace(controls, recording_links=input.recording_links), raw_scope


def _sources_lease_name(org: str, namespace: str) -> str:
    return f"knowledge-source:{org}:{namespace}"


def _busy(namespace: str) -> OverloadedError:
    return OverloadedError(
        f"another change to the document sources of {namespace!r} is running; retry"
    )


@contextlib.asynccontextmanager
async def sources_lease(
    org: str, namespace: str, *, wait_s: float = SOURCES_LEASE_WAIT_S, ch: Any = None
) -> AsyncIterator[None]:
    """Hold the lease that serializes every write of a namespace's sources. Busy
    past `wait_s`: OVERLOADED, retry; a lease store that cannot answer refuses
    (LeaseUnavailable), and a Postgres outage taking the source lock answers 503,
    never writing unlocked."""
    async with sources_leases(org, namespace, wait_s=wait_s, ch=ch):
        yield


# The sources lease's TTL: it outlives the few reads and inserts of one write with room to
# spare (a holder that dies is taken over after it).
SOURCES_LEASE_TTL_S = 60.0  # not a setting: a bound on one write, not a knob


@contextlib.asynccontextmanager
async def sources_leases(
    org: str,
    *namespaces: str,
    wait_s: float = SOURCES_LEASE_WAIT_S,
    ch: Any = None,
) -> AsyncIterator[None]:
    """`sources_lease` of each of `namespaces`, taken in name order so two writes that
    cross never each hold one and wait for the other. Under Postgres their source locks
    share one lock session: a write holds one short session however many namespaces it
    locks. Their queue, lease and lock waits share the one `wait_s`."""
    end = time.monotonic() + wait_s
    names = sorted(set(namespaces))
    async with contextlib.AsyncExitStack() as held:
        for namespace in names:
            queue = sources_queue.queued(org, namespace, max(0.0, end - time.monotonic()))
            if not await held.enter_async_context(queue):
                raise _busy(namespace)
            lease = leases.holding(
                _sources_lease_name(org, namespace),
                ttl_s=SOURCES_LEASE_TTL_S,
                wait_s=max(0.0, end - time.monotonic()),
                ch=ch,
                settle_writes=True,
            )
            if not await held.enter_async_context(lease):
                raise _busy(namespace)
        if not pg.enabled():
            yield
            return
        # Live source frames hold this lock shared while they hand off a source's bytes.
        remaining = max(0.0, end - time.monotonic())
        async with pg_source_lock.exclusive(org, *names, wait_s=remaining) as lock:
            try:
                yield
            finally:
                # The lease outlives a send the server has not answered; so must the
                # lock, or a frame could pass its reread before that write lands.
                if rmt_carry.unanswered_claim_writes():
                    lock.keep_s = rmt_carry.send_bound_s()


async def _require_free(org: str, namespace: str, name: str, *, owner_subject: str = "") -> None:
    """Refuse a taken name, a full namespace, a name an earlier source's live documents
    still carry, and the name of a removed assignment whose copies are still queued
    for retirement (SOURCE_RETIRING)."""
    with sequential_reads():
        if await store.get_source(org, namespace, name) is not None:
            raise ValidationError(
                f"a source named {name!r} exists in {namespace!r}", code="SOURCE_EXISTS"
            )
        limit = (
            settings.knowledge_connected_sources_max_per_namespace
            if owner_subject
            else settings.knowledge_sources_max_per_namespace
        )
        if await store.active_count(org, namespace, connected=bool(owner_subject)) >= limit:
            raise ValidationError(
                f"{namespace!r} has {limit} sources of this credential class; remove one first",
                code="SOURCE_QUOTA",
            )
        if (
            owner_subject
            and await store.active_count(
                org, namespace, connected=True, owner_subject=owner_subject
            )
            >= settings.knowledge_connected_sources_max_per_person
        ):
            raise ValidationError(
                "the person's connected source quota for this namespace is full",
                code="SOURCE_QUOTA",
            )
        documents = await store.count_documents(org, namespace, domain.source_tag(name))
        earlier = await store.latest_source(org, namespace, name)
        # A removed assignment owns its copies by its id, never by this name, so the
        # name is free once its retirement entry is cleared; until then the retirement
        # holds the turn lease the name's next source would sync under.
        freed = earlier is not None and domain.is_assigned(earlier)
        # A removed org identity source's row holds the option until the retirement
        # pass has retired its evidence; a new row of the name would hide it from that pass.
        if (
            earlier is not None
            and freed
            and (earlier.org_identity or await _retirement_pending(earlier))
        ):
            raise SourceRetiringError(
                f"the removed source {name!r} is still being retired; "
                "retry once that is done, or use another name"
            )
    # Any other removed worker source keeps its name here; SOURCE_NOT_SERVED would
    # wrongly tell the caller an upgrade frees it.
    if earlier is not None and not freed:
        _require_native(earlier)
    # A new row under the name would orphan a removed mirrored source's documents and
    # any delete request for them, which only the build that serves mirrored sources
    # (their ops and their delete requests) acts on.
    if earlier is not None and not freed and not domain.served(earlier):
        raise ValidationError(
            f"the name {name!r} belongs to a removed source this server does not serve "
            "yet; register the new source under another name, or retry once the "
            "deployment's upgrade completes",
            code="SOURCE_NOT_SERVED",
        )
    # A new source of the same name would take the earlier source's documents over:
    # its sync would rewrite or retire them.
    if documents and earlier is not None and earlier.pending_delete:
        raise ValidationError(
            f"documents of the removed source {name!r} are still waiting to be removed "
            f"({documents} left); register the new source under another name, or once "
            "they are gone",
            code="SOURCE_DELETE_PENDING",
        )
    if documents:
        raise ValidationError(
            f"the removed source {name!r} kept its documents ({documents} left); "
            "knowledge.source.remove with delete_documents=true removes them for good, which "
            "cannot be undone, before the name is reused; or register the source under "
            "another name",
            code="SOURCE_DOCUMENTS_KEPT",
        )


def _require_supported_recording_provider(src: KnowledgeSource) -> None:
    if src.kind == "recording" and src.config.get("provider") == "meet":
        raise ValidationError(
            "Meet transcripts and notes use a gdrive shared-folder source", code="BAD_CONFIG"
        )


async def handle_knowledge_source_check(
    input: KnowledgeSourceCheckInput,
) -> KnowledgeSourceCheckOutput:
    src = await _source_or_404(input.org, input.namespace, input.name)
    with source_draw.live_scope(src):
        return await _check(src, input)


async def _check(
    src: KnowledgeSource, input: KnowledgeSourceCheckInput
) -> KnowledgeSourceCheckOutput:
    """The check of `src` on its credential mode's path. An upstream that answered on any
    path that its API is turned off is answered so, never as a refused credential, whether
    the path raised a refusal, answered one or a kind's handler took the answer as an
    item's own."""
    with _vendor.watching():
        try:
            out = await _check_by_mode(src, input)
        except ValidationError:
            # A crawl source's authority refuses whatever its upstream refused.
            if (off := _vendor.disabled()) is None:
                raise
            return _turned_off(src, off, _now_iso())
        if (off := _vendor.disabled()) is not None:
            return _turned_off(src, off, out.checked_at)
    return out


def _turned_off(src: KnowledgeSource, reason: str, checked_at: str) -> KnowledgeSourceCheckOutput:
    return KnowledgeSourceCheckOutput(
        name=src.name,
        reachable=False,
        summary=f"{domain.UPSTREAM_DISABLED}: {_disabled_words(reason)}",
        checked_at=checked_at,
    )


async def _check_by_mode(
    src: KnowledgeSource, input: KnowledgeSourceCheckInput
) -> KnowledgeSourceCheckOutput:
    _require_native(src)
    if src.credential_mode == "crawl":
        from server.knowledge.app.crawl_sources import check

        return await check(src)
    if src.credential_mode == "connected":
        from server.knowledge.app.connected_sources import check

        return await check(src)
    await require_source_admin(input.org, input.namespace)
    _require_served(src)
    _require_supported_recording_provider(src)
    checked_at = _now_iso()
    credential = credential_of(src)
    if not credential:
        # Fail closed: a credential that no longer opens is never read as "no auth".
        return KnowledgeSourceCheckOutput(
            name=src.name,
            reachable=False,
            summary="credential_invalid: the stored credential no longer opens; rotate it",
            checked_at=checked_at,
        )
    checked = source_probes.sample(src.items, src.kind)
    try:
        found = await source_probes.probe(
            src.kind,
            await probe_config(src),
            credential,
            items=checked,
            private=domain.private_slack(src),
        )
    except source_probes.CredentialRefused as e:
        return KnowledgeSourceCheckOutput(
            name=src.name,
            reachable=False,
            summary=f"credential refused: {e}",
            checked_at=checked_at,
            checks=e.detail.get("checks", []),
        )
    except source_probes.SourceUnreachable as e:
        return KnowledgeSourceCheckOutput(
            name=src.name,
            reachable=False,
            summary=f"unreachable: {e}",
            checked_at=checked_at,
            checks=e.detail.get("checks", []),
        )
    if refused := _scope_refusal(found):
        # A recording scope's person the store no longer knows, or an account over the
        # users bound, answers as an unreachable store does.
        return KnowledgeSourceCheckOutput(
            name=src.name,
            reachable=False,
            summary=f"refused: {caller_text(refused)}",
            checked_at=checked_at,
        )
    await release_disabled(src, checked_at)
    transcription, unread = await _transcription(src, credential, found)
    plus = "+" if found.more else ""
    answer = _sample_answer(found, checked, src.kind, src.items)
    if src.kind == "slack":
        from server.knowledge.app.slack_sources import check_summary

        # Reachable whatever the channels' states: each is answered with its own.
        summary = check_summary(found)
    elif found.users is not None:
        about = "about " if found.users_estimated else ""
        summary = (
            f"reads the meetings of {about}{recording_scope.people(found.users)}; "
            f"{found.documents}{plus} documents in the newest month of the first of them"
        )
    else:
        summary = f"{found.documents}{plus} documents listed"
        if found.withheld:
            teams = "team" if found.withheld == 1 else "teams"
            summary += f"; {found.withheld} private {teams} withheld"
    return KnowledgeSourceCheckOutput(
        name=src.name,
        reachable=True,
        documents=found.documents,
        more=found.more,
        sample=found.sample,
        checked=answer.checked,
        sampled=answer.sampled,
        summary=summary,
        checked_at=checked_at,
        channels=answer.channels,
        participants=answer.participants,
        missing_scope=answer.missing_scope,
        missing_scopes=answer.missing_scopes,
        users=answer.users,
        users_estimated=answer.users_estimated,
        repositories=answer.repositories,
        checks=[*answer.checks, _mode_check(src)] if src.kind == "github" else answer.checks,
        transcription=transcription,
        transcription_unread=unread,
    )


async def _transcription(
    src: KnowledgeSource,
    credential: str,
    found: source_probes.Probe,
    governance: tuple[controls_domain.Controls, RuleSet] | None = None,
) -> tuple[KnowledgeSourceTranscription | None, bool]:
    """What transcribing the shared source's media would take, projected within what is
    left of the bound of the probe that `found` it (`media_projection.project`, under the
    `governance` an add sets, else the stored source's), and whether a source that
    transcribes could not be projected (a failed read); (None, False) for a source that
    transcribes nothing."""
    from server.knowledge.app import media_projection, media_sources  # they reach this module

    if not media_sources.transcribes(src):
        return None, False
    projected = await media_projection.project(src, credential, found, governance)
    return projected, projected is None


async def release_disabled(src: KnowledgeSource, checked_at: str) -> None:
    """After a check whose probe passed on the API the source's turns call: a source
    whose upstream API was turned off leaves `upstream_disabled` (`domain.clear_disabled`),
    with the check recorded as its probe and the next turn's request (`release_request`),
    in one write, and an audit row names the caller (`DISABLED_RELEASED_EVENT`). Nothing
    for another status, or when the check's scope noted the API still off (a kind's
    handler took that answer as an item's own)."""
    if _vendor.disabled() is not None or not await _held_disabled(src):
        return

    def release(detail: dict[str, Any]) -> bool:
        if not domain.clear_disabled(detail):
            return False
        # A passing probe's record owes nothing to the last one.
        passed = probe_state.next_record(None, "ok", "", datetime.fromisoformat(checked_at))
        detail["probe"] = probe_state.as_detail(passed)
        detail.update(release_request(detail))
        return True

    if await edit_sync_detail(src, release):
        await audit.emit(
            DISABLED_RELEASED_EVENT,
            org=src.org,
            namespace=src.namespace,
            actor=writer_actor(),
            subject={"name": src.name, "released": domain.UPSTREAM_DISABLED},
        )


async def standing_summary(src: KnowledgeSource, summary: str) -> str:
    """The summary of a passing check that proved the credential's standing only, not the
    API the source's turns call (a crawl source's, a connected source's by an
    administrator), so it releases no source whose upstream API is turned off: for such a
    source it says so."""
    if not await _held_disabled(src):
        return summary
    return (
        f"{summary}; the upstream API was turned off and this check does not reach it: "
        "sync the source now to try it again"
    )


async def _held_disabled(src: KnowledgeSource) -> bool:
    """Whether the source's stored sync status is `upstream_disabled`."""
    with sequential_reads():
        states = await store.read_states(src.org, src.namespace, {src.name: src.source_id})
    return _state_detail(states.get(src.name)).get("status") == domain.UPSTREAM_DISABLED


async def probe_config(
    src: KnowledgeSource, detail: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The config a probe of a stored source checks against: a slack source's from its
    row or its sync state's copy (`slack_sources.config_of`), so a token of another
    workspace is refused even after an older build rewrote the row; a github source's with
    the private repositories its stored attestation covers and whether it has board rules
    (`_probe_options`), which need the boards read as an item's `boards` do. `detail`, the
    members of that state a caller already read, spares the read."""
    if src.kind != "slack":
        rules = bool(src.kind_options.get(github.BOARD_RULES.key))
        attested = github.attested_ids(src.kind_options)
        return _probe_options(src.kind, src.config, attested, projects_read=rules)
    from server.knowledge.app.slack_sources import config_of

    if detail is None:
        detail = domain.json_object((await _read_state(src)).get("detail", ""))
    return config_of(src, detail)


async def handle_knowledge_source_rotate(
    input: KnowledgeSourceRotateInput,
) -> KnowledgeSourceRotateOutput:
    _require_self_service()
    src = await _source_or_404(input.org, input.namespace, input.name)
    with source_draw.live_scope(src):
        return await _rotate(src, input)


async def _rotate(
    src: KnowledgeSource, input: KnowledgeSourceRotateInput
) -> KnowledgeSourceRotateOutput:
    _require_native(src)
    if src.credential_mode == "crawl":
        from server.knowledge.app.crawl_sources import rotate

        return await rotate(src, input.credential)
    _require_served(src)
    _require_supported_recording_provider(src)
    if not input.credential.strip():
        raise ValidationError("a credential is required", code="CREDENTIAL_REFUSED")
    # A deployment that cannot store the credential says so before the probe.
    _require_sealable(input.credential)
    await _require_source_namespace(input.org, input.namespace)
    await source_gates.require_fleet(source_gates.credential_gate(src.kind, input.credential))
    checked = source_probes.sample(src.items, src.kind)
    config = await probe_config(src)
    with _store_refusals():
        found = await source_probes.probe(
            src.kind, config, input.credential, items=checked, private=domain.private_slack(src)
        )
    # A person of the stored config whom the store no longer knows refuses nothing here:
    # the walk counts them (`source_probes.unknown_user_refusal`). A credential that cannot
    # list an account scope's users would end every turn.
    if refused := source_probes.users_scope_refusal(found):
        raise refused
    probe = _sample_answer(found, checked, src.kind, src.items)
    if domain.recording_mirrored(src):
        # A credential that reads no participants would write each later copy for its
        # host and groups alone.
        _require_participants_readable(probe)
    async with sources_lease(input.org, input.namespace):
        # The probe ran outside the lease: the source may have been removed, or removed
        # and added again as another source this credential was not probed against.
        with sequential_reads():
            fresh = await _source_or_404(input.org, input.namespace, src.name)
            # A source of a namespace that is gone gets no new credential.
            await _require_source_namespace(input.org, input.namespace)
        if fresh.source_id != src.source_id:
            raise SourceReplacedError(
                f"source {src.name!r} was removed and added again while its new credential "
                "was probed; rotate the current source"
            )
        _require_native(fresh)
        if _moved(fresh, src):
            # Another write changed what this credential was probed against.
            raise OverloadedError("the source changed during the probe; retry", retry_after_s=1)
        # A provider binding must be set up again for the new credential.
        from server.knowledge.app.source_push import retire

        await retire(fresh)
        # Only the credential changes; every other column is carried forward, and a
        # slack source's config is written back, which an older build's rewrite lost.
        if fresh.kind == "slack":
            fresh = dataclasses.replace(fresh, config={**fresh.config, **config})
        await store.insert_source(_with_credential(fresh, input.credential))
        await _stop_revoked_clock(fresh)
    return KnowledgeSourceRotateOutput(name=src.name, probe=probe, rotated_at=_now_iso())


async def _stop_revoked_clock(src: KnowledgeSource) -> None:
    """Clear a running revoked-token clock, under the sources lease the caller holds: a
    rotation's new credential deletes nothing for the old one's refusals. The clock is in
    the sync state the source's turn writes it to: its namespace row, or a member-access
    slack source's own row under the namespace's mirror (`slack_sources.state_of`)."""
    if domain.slack_mirrored(src):
        from server.knowledge.app import slack_sources  # it imports this module

        state = await slack_sources.state_of(src)
        if keys := domain.revoked_clock_cleared(domain.json_object(state.get("detail", ""))):
            await slack_sources.write_own(src, state, keys)
        return
    state = await _read_state(src)
    if keys := domain.revoked_clock_cleared(domain.json_object(state.get("detail", ""))):
        await _update_state(src, state, keys)


async def handle_knowledge_source_update(
    input: KnowledgeSourceUpdateInput,
) -> KnowledgeSourceUpdateOutput:
    _require_derivation_alone(input)
    _require_profile_alone(input)
    src = await _source_to_update(input)
    if input.tier is not None or input.tier_override_reason is not None:
        return await source_tiers.update(src, input)
    if input.unfurl is not None:
        return await source_unfurl.update(src, input)
    with source_draw.live_scope(src):
        if input.derivation is not None:  # sent alone (`_require_derivation_alone`)
            return await _set_derivation(src, input.derivation)
        if input.profile is not None:  # sent alone (`_require_profile_alone`)
            return await _set_profile(src, input, input.profile)
        return await _update(src, input)


# Update fields that change nothing of a source: the profile's own, and the audience.
_PROFILE_CALL = frozenset({"profile", "dry_run", "audience"})
# And those a cancel or resume of the re-derivation is sent with.
_DERIVATION_CALL = frozenset({"derivation", "audience"})


def _require_profile_alone(input: KnowledgeSourceUpdateInput) -> None:
    """A profile change goes in a call of its own (`domain.changed_fields`), beside only its
    `dry_run`: refused before any read, so a refused profile never follows other changes
    already stored."""
    if input.profile is not None and (
        other := sorted(domain.changed_fields(input) - _PROFILE_CALL)
    ):
        raise ValidationError(
            f"profile is changed on its own: send it without {', '.join(other)}.",
            reason="profile_alone",
            field="profile",
        )


def _require_derivation_alone(input: KnowledgeSourceUpdateInput) -> None:
    """A cancel or resume of the re-derivation goes in a call of its own
    (`domain.changed_fields`), refused before any read."""
    if input.derivation is not None and domain.changed_fields(input) - _DERIVATION_CALL:
        raise ValidationError(
            "derivation is set alone: send it without other changes",
            reason="derivation_alone",
            field="derivation",
        )


async def _set_derivation(
    src: KnowledgeSource, action: Literal["cancel", "resume"]
) -> KnowledgeSourceUpdateOutput:
    """Cancel or resume the re-derivation of the source's stored items, a namespace
    admin's for every credential mode."""
    # Imported here: the re-derivation imports the mirrors, which import this module.
    from server.knowledge.app import item_derive

    await require_source_admin(
        src.org,
        src.namespace,
        "a namespace administrator cancels or resumes a source's re-derivation",
    )
    derivation = await item_derive.set_derivation(src, action)
    return KnowledgeSourceUpdateOutput(
        name=src.name, derivation=derivation, **await card_update_registration(src)
    )


async def _set_profile(
    src: KnowledgeSource, input: KnowledgeSourceUpdateInput, sent: profiles.SourceProfile
) -> KnowledgeSourceUpdateOutput:
    """Preview (`dry_run`) or apply a profile change of a source this server syncs, or of
    one assigned to a worker subject, whose copies take it at their next upload, with the
    links and facets their rows declare (`item_links_write._worker_profile`). A source
    worker's own registration takes none: its items are its worker's. A preview answers
    the text of the items it lists, so it leaves a read receipt of each, at the revision
    it read, as a read of the items would (`records_receipts`), and it masks none of it,
    so it is refused where a field class is hidden from the caller. An apply that changed
    the profile of a source this build re-derives answers the backfill it starts, which
    runs only where its copies live: none for a mirrored source in a namespace with no
    live mirror, nor for an assigned one."""
    if not domain.is_assigned(src):
        _require_native(src)
    registration = await card_update_registration(src)
    if input.dry_run:
        await field_masking.refuse_hidden(
            src.org, [src.namespace], "knowledge.source.update's profile preview"
        )

        async def dry_run(_: KnowledgeSourceUpdateInput) -> ProfilePreview:
            return await source_profile.preview(src, sent)

        preview = await records_receipts()(dry_run)(input)
        return KnowledgeSourceUpdateOutput(name=src.name, preview=preview, **registration)
    answer = await source_profile.apply(src, sent)
    derivation = None
    if answer.changed and domain.governed(src) and await item_links_write.home_of(src):
        derivation = KnowledgeSourceDerivation(
            profile_version=answer.profile_version, state="backfill"
        )
    return KnowledgeSourceUpdateOutput(
        name=src.name, profile=answer, derivation=derivation, **registration
    )


async def _require_kind_options_settable(
    src: KnowledgeSource, sent: dict[str, Any], options: dict[str, Any]
) -> None:
    """Refuse the kind options an update `sent` that cannot be set: a page store source's
    unshare bound that it cannot hold at its rate for the pages it stores (counted here, as
    a turn counts them) and those its last id pass listed (from its sync state), then any
    option until every process runs the build that reads them, then a github source's
    board rules while its installation does not read the owners' boards. The value goes
    first, as on an add."""
    if src.kind == "notion" and notion_kind.UNSHARE_BOUND.key in sent:
        pages = await store.count_items(src.org, *domain.home(src))
        last = notion_kind.UnsharePass.of((await sync_detail(src)).get(notion_kind.UNSHARE))
        rps = source_draw.default_rps(src, notion_client.DOCUMENTED)
        _require_unshare_held(
            options[notion_kind.UNSHARE_BOUND.key],
            notion_kind.unshare_min_bound(pages, last.listed, rps),
            max(pages, last.listed),
        )
    # The items a change writes are gated in `_update_plan`, after it builds them.
    await source_gates.require_fleet(source_gates.gate_of(src.kind, src.items, sent, src.config))
    if src.kind == "github" and sent.get(github.BOARD_RULES.key):
        # Rules set in this call need the boards read their proposals list; an item's
        # `boards` are checked by its probe.
        with _store_refusals():
            await source_probes.require_boards_readable(_stored_credential(src))


def _require_unshare_held(bound_s: int, smallest: int, listing: int) -> None:
    """Refuse a page store source's unshare bound below `smallest`, the smallest it holds
    (`kinds.notion.unshare_min_bound`), saying which binds: its sync turns, which an id
    pass due every half bound waits for, or its rate budget, a quarter of which two passes
    a bound over `listing` page ids fit in."""
    if bound_s >= smallest:
        return
    binds = notion_kind.unshare_binds(smallest)
    if binds == "rate":
        why = (
            f"two id passes a bound must list the {listing:,} pages its integration shares "
            "within a quarter of its rate budget"
        )
    else:
        why = (
            "an id pass is due every half bound and runs in a sync turn, and a source's next "
            f"turn can end {notion_kind.unshare_turn_gap_s():,} s after the last one starts "
            "(knowledge_source_sync_interval_seconds plus twice "
            "knowledge_source_sync_max_pass_seconds)"
        )
    raise source_draw.cadence_refusal(smallest, f"unshare_bound_s: {why}", binds=binds)


async def _update(
    src: KnowledgeSource, input: KnowledgeSourceUpdateInput
) -> KnowledgeSourceUpdateOutput:
    # A dry run previews a `reads_as` mapping, a group evidence change or a profile
    # (`_set_profile`): no other change runs as one.
    if (
        input.reads_as is None
        and input.group_evidence is None
        and (input.dry_run or input.preview_sha256)
    ):
        raise BadConfigError(
            "dry_run previews a reads_as mapping, a group_evidence change or a profile, and "
            "preview_sha256 confirms a reads_as mapping or a group_evidence change: send "
            "them with reads_as, group_evidence or profile",
            reason="nothing_to_preview",
        )
    # First: the secret policy, of a source of any kind, set in a call of its own.
    if domain.changed_fields(input) & _SCREENING_FIELDS:
        return await _set_screening(src, input)
    # A source of any kind takes its card, and `paused` beside a card field is refused as
    # any other change is.
    if catalog_admin.card_fields_sent(input):
        return await catalog_admin.update_card(src, input)
    if (alone := await _set_alone(src, input)) is not None:
        return alone
    # Before `paused`, which a source assigned to a worker takes beside it.
    if (budget := _sent_rate_budget(input.rate_budget)) is not None:
        return await _set_rate_budget(src, input, budget)
    if input.paused is not None:
        # Before the mining check: `paused` beside any other change of a worker source,
        # mining turned on included, is refused as one (SOURCE_WORKER_OWNED), and of a
        # native source as a change of its own (`paused_alone`).
        return await _set_paused(src, input, input.paused)
    _require_mined(src, input.mine_decisions, input.kind_options)
    _require_native(src)
    if input.repo is not None and not domain.served(src):
        raise BadConfigError(_MIRRORED_REPO)
    # Before the crawl and connected branches, which take no such field.
    if input.recording_links is not None and src.kind != "recording":
        raise BadConfigError("recording_links applies to a recording source")
    if src.credential_mode == "crawl":
        from server.knowledge.app.crawl_sources import update

        return await update(src, input)
    if input.crawl_options is not None:
        raise BadConfigError("crawl_options requires crawl credential mode")
    if src.credential_mode == "connected":
        from server.knowledge.app.connected_sources import update

        return await update(src, input)
    await require_source_admin(input.org, input.namespace)
    _require_served(src)
    _require_supported_recording_provider(src)
    if src.kind == "slack":
        from server.knowledge.app import slack_sources

        return await slack_sources.update(src, input)
    config = await _config_change(src, input.config) if input.config is not None else None
    sent = sent_options(input.kind_options)
    options = _update_options(src, sent)
    if sent:
        await _require_kind_options_settable(src, sent, options)
    repo = await _source_repo(input.org, input.repo) if input.repo is not None else None
    if repo not in (None, src.repo):
        # The catalogue leg (a mirrored source's sync turn) retags the source's documents:
        # an agent may not close marks on protected ones that way.
        await document_rules.judge_scope_change(
            input.org,
            act="source_repo",
            actor=document_rules.review_actor(),
            namespaces=[input.namespace],
        )
    plan = None
    # A switch alone changes no item, so it is set on a source that has none.
    switches = (
        input.mine_decisions is not None
        or repo is not None
        or input.recording_links is not None
        or input.kind_options is not None
        or input.config is not None
    )
    # An attestation given probes every repository the source then holds.
    attesting = src.kind == "github" and github.PRIVATE_REPOSITORIES_ATTESTED.key in sent
    if not switches or _names_items(input):
        if src.kind not in domain.ITEM_FIELDS:
            raise ValidationError(f"a {src.kind} source has no items", code="BAD_KIND")
        plan = await _update_plan(src, input, probe_added=not attesting)
    completed, covered = (
        await _attested_update(src, sent, options, plan) if src.kind == "github" else ({}, None)
    )
    options |= completed
    links = await _recording_links_asked(src, input)
    if (
        plan is None
        and not links.write
        and input.mine_decisions in (None, src.mine_decisions)
        and repo in (None, src.repo)
        and options == src.kind_options
        and config is None
    ):
        return KnowledgeSourceUpdateOutput(name=src.name, **_registration_answer(src, links.value))
    updated, change = await _commit_update(
        src,
        input,
        plan,
        repo,
        links,
        sent,
        config.config if config is not None else None,
        completed,
    )
    if window := mode_advice.applied_window(src, updated):
        await mode_advice.clear(updated, window)  # a rolling source's window is its mode
    if covered is None:
        covered = plan.probe if plan is not None else KnowledgeSourceProbe()
    boards_added, boards_removed = _boards_change(src, updated)
    return KnowledgeSourceUpdateOutput(
        name=updated.name,
        added=change.added,
        removed=change.removed,
        probe=config.probe if config is not None else covered,
        notice=config.notice if config is not None else "",
        **_registration_answer(updated, links.value),
        boards_added=boards_added,
        boards_removed=boards_removed,
    )


async def _set_alone(
    src: KnowledgeSource, input: KnowledgeSourceUpdateInput
) -> KnowledgeSourceUpdateOutput | None:
    """The answer of a change set in a call of its own, beside only its dry run and its
    confirm: the `reads_as` mapping, the discovery switch, the recheck age or the group
    evidence. None when the call sends none of them."""
    if input.reads_as is not None:
        return await _set_reads_as(src, input, input.reads_as)
    if input.discover_org_wide is not None:
        return await _set_discovery(src, input, input.discover_org_wide)
    if input.recheck_after_s is not None:
        return await _set_recheck_age(src, input, input.recheck_after_s)
    if input.group_evidence is not None:
        return await _set_group_evidence(src, input)
    return None


class _ConfigChange(NamedTuple):
    config: dict[str, Any]  # as stored
    probe: KnowledgeSourceProbe
    notice: str  # '' unless the change widens the scope


async def _config_change(src: KnowledgeSource, sent: dict[str, Any]) -> _ConfigChange | None:
    """A recording source's replacement config `sent` (an update's `config`), parsed as add
    parses one; None when it stores what the source holds. Before anything is stored it
    waits for the fleet, needs the notice when it reads more people or days than the
    source does, and is probed with the source's credential."""
    config = domain.parse_config(src.kind, sent)
    if config == src.config:
        return None
    after, notified = recording_scope.parse(sent)
    before = recording_scope.stored_or_none(src.config)
    if after.audience != (before.audience if before is not None else "namespace"):
        # Its copies would have to move between the namespace and its mirror.
        raise BadConfigError(recording_scope.AUDIENCE_CHANGE_TEXT, reason="audience_change")
    if after.audience == "participants":
        _require_participants_mirror()
    await source_gates.require_fleet(source_gates.gate_of(src.kind, [], {}, config))
    notice = ""
    if after.scope != "ids" and recording_scope.widens(before, after):
        notice = await _recording_notice(src.org, src.namespace, after, notified, dry_run=False)
    # Probed as sent, as an add's is.
    probe, _ = await _probe_items(src.kind, [], sent, _stored_credential(src))
    if after.audience == "participants":
        _require_participants_readable(probe)
    return _ConfigChange(config, probe, notice)


_SCREENING_FIELDS = frozenset(
    {"secret_policy", "secret_allow_patterns", "exclude_authors", "bot_threads"}
)
# The screening fields only a chat source takes (`controls_domain.AUTHORED_KINDS`).
_AUTHORED_FIELDS = ("exclude_authors", "bot_threads")


async def _set_screening(
    src: KnowledgeSource, input: KnowledgeSourceUpdateInput
) -> KnowledgeSourceUpdateOutput:
    """Set the source's secret policy, allow patterns, excluded authors and bot thread rule
    (the last two a chat source's alone: 422 for another kind), for a namespace
    administrator, sent with no other change, once every live replica screens with them
    and, for the authors, stores author kinds, and for the bot thread rule, stores it (503
    `rollout_incomplete` before: an older build's controls write would drop them). Each
    pattern compiles under RE2's bound (422 naming what RE2 refused). Written into the
    source's controls under the sources lease, its other controls carried; a value the
    source already holds writes nothing."""
    from server.knowledge.app import source_controls  # it imports this module

    sent = domain.changed_fields(input)
    if other := sorted(sent - _SCREENING_FIELDS):
        raise ValidationError(
            "secret_policy, secret_allow_patterns, exclude_authors and bot_threads are set in "
            f"their own call: send them without {', '.join(other)}",
            reason="screening_alone",
        )
    await require_source_admin(input.org, input.namespace)
    # After the role check: the refusal names the source's kind.
    authored = [f for f in _AUTHORED_FIELDS if f in sent]
    if authored and src.kind not in controls_domain.AUTHORED_KINDS:
        raise BadConfigError(f"{authored[0]} applies to a chat source", reason=authored[0])
    await source_controls.require_controls_fleet()
    await screening.require_open()
    if input.exclude_authors is not None:
        await machines.require_fleet(ch.get_client(), ifc.PROVENANCE_MIGRATION)
    if input.bot_threads is not None:
        await machines.require_fleet(ch.get_client(), controls_domain.BOT_THREADS_MIGRATION)
    authors = None if input.exclude_authors is None else tuple(input.exclude_authors)
    patterns = None if input.secret_allow_patterns is None else tuple(input.secret_allow_patterns)
    for p in patterns or ():
        compile_caller_regex(p, match_only=True, max_mem=screening.ALLOW_PATTERN_MAX_MEM)
    async with sources_lease(input.org, input.namespace):
        fresh = await fresh_under_lease(src, "knowledge.source.update")
        stored = await source_controls.stored_controls(fresh)
        now = stored.controls
        after = dataclasses.replace(
            now,
            secret_policy=now.secret_policy if input.secret_policy is None else input.secret_policy,
            secret_allow_patterns=now.secret_allow_patterns if patterns is None else patterns,
            exclude_authors=now.exclude_authors if authors is None else authors,
            bot_threads=(
                now.bot_threads if input.bot_threads is None else _bot_threads(input.bot_threads)
            ),
        )
        if after != now:
            await source_controls.write_controls(
                fresh, after, actor=writer_actor(), raw_scope=stored.raw_scope
            )
    return KnowledgeSourceUpdateOutput(name=fresh.name, **await card_update_registration(fresh))


def _bot_threads(sent: KnowledgeSourceBotThreads) -> controls_domain.BotThreads:
    """The bot thread rule an update sent, as stored: each list without repeats, in the
    order sent."""
    return controls_domain.BotThreads(
        sent.exclude,
        tuple(dict.fromkeys(sent.keep_channels)),
        tuple(dict.fromkeys(sent.keep_authors)),
    )


async def _set_rate_budget(
    src: KnowledgeSource, input: KnowledgeSourceUpdateInput, budget: dict[str, Any]
) -> KnowledgeSourceUpdateOutput:
    """Set the source's declared upstream rate, `budget` as stored ({} clears it), for a
    namespace administrator, and for a connected source one who owns it, under the
    sources lease; a value it already holds writes nothing. A source Loom reads with its
    own client keeps it in its row, sent with no other change; a source assigned to a
    worker in its sync detail (`_set_worker_rate_budget`)."""
    if domain.is_assigned(src):
        return await _set_assigned_rate_budget(src, input, budget)
    if domain.is_worker_source(src):
        raise ValidationError(_RATE_WORKER, code="SOURCE_WORKER_OWNED")
    if src.credential_mode == "crawl":
        raise BadConfigError(_RATE_CRAWL, reason="rate_budget")
    if other := sorted(domain.changed_fields(input) - {"rate_budget"}):
        raise BadConfigError(
            f"rate_budget is set in its own call: send it without {', '.join(other)}",
            reason="rate_alone",
        )
    source_draw.check_rate_budget(src.kind, budget)
    if src.credential_mode == "connected":
        await _require_rate_owner(src)
    await require_source_admin(input.org, input.namespace, refused=_RATE_ADMIN)
    async with sources_lease(input.org, input.namespace):
        fresh = await fresh_under_lease(src, "knowledge.source.update")
        if fresh.rate_budget != budget:
            await store.insert_source(dataclasses.replace(fresh, rate_budget=budget))
    return KnowledgeSourceUpdateOutput(name=fresh.name, **await card_update_registration(fresh))


async def _set_discovery(
    src: KnowledgeSource, input: KnowledgeSourceUpdateInput, on: bool
) -> KnowledgeSourceUpdateOutput:
    """Set `discover_org_wide`, sent with no other change, for a namespace administrator,
    and for a crawl source its current operator, as every change of one needs; under the
    sources lease, and a value the source holds writes nothing. A source assigned to a
    worker keeps it in its stored options, changed only by the subject that assigned it
    (`assigned_sources.set_discovery`), and every other source in its row's. A source
    worker's own registration refuses it: its copies are its owner's."""
    if domain.is_worker_source(src) and not domain.is_assigned(src):
        raise ValidationError(_DISCOVERY_WORKER, code="SOURCE_WORKER_OWNED")
    if other := sorted(domain.changed_fields(input) - {"discover_org_wide"}):
        raise BadConfigError(
            f"discover_org_wide is set in its own call: send it without {', '.join(other)}",
            reason="discovery_alone",
        )
    if src.credential_mode == "crawl":
        from server.knowledge.app.crawl_sources import require_operator as crawl_operator

        await crawl_operator(src)
    if on:
        await _require_discovery(input.org, input.namespace)
    else:
        await require_source_admin(input.org, input.namespace, refused=_DISCOVERY_ADMIN)
    if domain.is_assigned(src):
        from server.knowledge.app.assigned_sources import set_discovery

        await set_discovery(src, on)
        return KnowledgeSourceUpdateOutput(name=src.name, **await card_update_registration(src))
    async with sources_lease(input.org, input.namespace):
        fresh = await fresh_under_lease(src, "knowledge.source.update")
        if fresh.discover_org_wide != on:
            await store.insert_source(dataclasses.replace(fresh, discover_org_wide=on))
    return KnowledgeSourceUpdateOutput(name=fresh.name, **await card_update_registration(fresh))


# What a `reads_as` change takes beside the mapping: its dry run and that dry run's hash.
_READS_AS_FIELDS = frozenset({"reads_as", "dry_run", "preview_sha256"})


async def _set_reads_as(
    src: KnowledgeSource, input: KnowledgeSourceUpdateInput, sent: Mapping[str, Sequence[str]]
) -> KnowledgeSourceUpdateOutput:
    """Set the source's `reads_as` mapping, sent with no other change, for a namespace
    administrator: on a mirrored source shared by the namespace or assigned to a worker
    subject, under the sources lease; a mapping the source holds writes nothing, but any
    mapping replaces a stored one that does not read, so `{}` clears it too. A source
    assigned to a worker keeps it in its stored options (`assigned_sources.set_reads_as`),
    a native one in its row's, journalled as a widening for each target added and as a
    restriction for each removed. A target the mapping adds names no person
    (`_refuse_persons`), and a mapping that adds one confirms its dry run
    (`_require_reads_as_confirmed`), which takes no lease and writes nothing. The answer
    names each label no active bot of the org declares, so a typo is told at once; the
    mapping is stored either way, since a bot may declare the label later."""
    if other := sorted(domain.changed_fields(input) - _READS_AS_FIELDS):
        raise BadConfigError(
            f"reads_as is changed on its own: send it without {', '.join(other)}",
            reason="reads_as_alone",
        )
    await require_source_admin(input.org, input.namespace)
    mapping = domain.parse_reads_as(sent)
    if input.dry_run:
        _require_mappable(src)
        added = domain.reads_as_added(mapping, src.reads_as)
        await _refuse_persons(input.org, added)
        return await _reads_as_preview(src, mapping, added)
    async with sources_lease(input.org, input.namespace):
        fresh = await fresh_under_lease(src, "knowledge.source.update")
        _require_mappable(fresh)
        added = domain.reads_as_added(mapping, fresh.reads_as)
        await _refuse_persons(input.org, added)
        _require_reads_as_confirmed(fresh, mapping, input.preview_sha256, widens=bool(added))
        if fresh.reads_as != mapping or fresh.reads_as_unread:
            if domain.is_assigned(fresh):
                from server.knowledge.app.assigned_sources import set_reads_as

                await set_reads_as(fresh, mapping)
            else:
                await store.insert_source(
                    dataclasses.replace(fresh, reads_as=mapping, reads_as_unread=False)
                )
    return KnowledgeSourceUpdateOutput(
        name=fresh.name,
        reads_as={label: list(named) for label, named in mapping.items()},
        labels_without_bot=await _labels_without_bot(input.org, mapping),
    )


async def _refuse_persons(org: str, added: Mapping[str, Sequence[str]]) -> None:
    """Refuse a mapping whose `added` targets name a person: a `user:` target that is an
    account's verified email or login handle, or a verified alias of one, read uncached;
    a directory that cannot be read refuses the call. A target the source already maps is
    not read again, so a change that only removes targets reads no directory. A bot reads
    as a person only through that person's consented delegation, which is rechecked on
    every request; a mapping is a standing grant nobody rechecks."""
    if persons := await refused_persons(org, domain.mapped_users(added)):
        targets = [f"user:{e}" for e in sorted(persons)]
        raise ValidationError(
            f"reads_as: {', '.join(targets)} names a person: use consented delegation for a "
            "person; map a service identity, shared identity or group",
            reason=READS_AS_PERSON,
            targets=targets,
        )


def _reads_as_hash(src: KnowledgeSource, mapping: Mapping[str, Sequence[str]]) -> str:
    """The `preview_sha256` of mapping `mapping` on `src`: the source, by its id, and the
    mapping; never the counts, which ingestion moves between the dry run and the
    confirm."""
    return widening.decision_hash(
        {
            "op": "knowledge.source.update",
            "org": src.org,
            "namespace": src.namespace,
            "name": src.name,
            "source_id": src.source_id,
            "reads_as": {label: list(named) for label, named in mapping.items()},
        },
        grants=(),
    )


def _require_reads_as_confirmed(
    held: KnowledgeSource, mapping: Mapping[str, Sequence[str]], sent: str, *, widens: bool
) -> None:
    """Refuse a mapping that `widens` what `held` maps, adding a target, sent without the
    `preview_sha256` of its dry run, and any mapping sent with a hash that is not this
    mapping's on this source. A mapping that only removes targets restricts, and needs
    none."""
    if not sent:
        if widens:
            raise PreconditionFailedError(
                "reads_as widens who reads the source's copies: send it with dry_run first "
                "and confirm the preview_sha256 it answers",
                reason="preview_required",
            )
        return
    # The field's pattern holds `sent` to lower-case hex, as the hash is written.
    if not hmac.compare_digest(sent, _reads_as_hash(held, mapping)):
        raise PreconditionFailedError(
            "the mapping or the source changed since its dry run; run it again and confirm "
            "the new preview_sha256",
            reason="preview_changed",
        )


async def _group_evidence_shown(
    src: KnowledgeSource, viewer: _WorkerViewer
) -> KnowledgeSourceGroupEvidenceShown | None:
    """A mirrored source's group evidence, and with `org`, to the namespace's admin, the
    designated identity source and when its last complete turn started: what its card
    shows. The designated source may sit in a namespace the reader cannot reach, so no
    other caller is told its name."""
    from server.knowledge.app import org_identity  # it imports this module

    if src.access != domain.MIRRORED_ACCESS:
        return None
    evidence = src.group_evidence
    shown = KnowledgeSourceGroupEvidenceShown(
        mode=evidence.mode,
        authoritative_directory=evidence.authoritative_directory,
    )
    if evidence.org and await viewer.admin(src):
        found = await org_identity.answer(src.org)
        if found.namespace is not None and found.name is not None:
            shown.identity_source = [found.namespace, found.name]
            at = found.last_complete_turn_at
            shown.identity_read_at = at.replace(microsecond=0).isoformat() if at else ""
    return shown


_EVIDENCE_CALL = frozenset({"group_evidence", "dry_run", "preview_sha256"})
_EVIDENCE_ADMIN = "group_evidence is set by a namespace administrator"
_EVIDENCE_PREVIEWED = 100  # not a setting: the groups a group_evidence dry run lists


def _evidence_widens(was: GroupEvidence, now: GroupEvidence) -> bool:
    """Whether a source going from `was` to `now` admits a member it did not: the org's
    directory where it read its own groups, or the directory's addresses where it did not
    match them."""
    return (now.org and not was.org) or (
        now.authoritative_directory and not was.authoritative_directory
    )


async def _set_group_evidence(
    src: KnowledgeSource, input: KnowledgeSourceUpdateInput
) -> KnowledgeSourceUpdateOutput:
    """Set where the source's group entries find their members, sent with no other change
    but `dry_run` and `preview_sha256`, for a namespace administrator, and for a crawl
    source its current operator, as every change of one needs; under the sources lease,
    and a value the source holds writes nothing. A source assigned to a worker keeps it in
    its stored options, changed only by the subject that assigned it
    (`assigned_sources.registrant_change`), as its access and `discover_org_wide` are. The
    dry run answers the most named of the matches between the group entries the source's
    copies name and the org identity source's groups, how many matches there are and the
    hash a confirm sends; a change that widens needs it (`preview_required`,
    `preview_changed`). A source worker's own registration refuses it: its copies are its
    owner's. A source whose copies are not mirrored, which no group entry admits to, is
    refused `org`: a preview of no group would otherwise confirm what a later switch to
    mirrored access admits."""
    from server.knowledge.app import org_identity  # it imports this module
    from server.knowledge.app.assigned_sources import registrant_change

    sent = input.group_evidence
    if sent is None:
        raise ValidationError("send group_evidence", field="group_evidence")
    if domain.is_worker_source(src) and not domain.is_assigned(src):
        raise ValidationError(_EVIDENCE_WORKER, code="SOURCE_WORKER_OWNED")
    if other := sorted(domain.changed_fields(input) - _EVIDENCE_CALL):
        raise BadConfigError(
            f"group_evidence is set in its own call: send it without {', '.join(other)}",
            reason="group_evidence_alone",
        )
    if src.credential_mode == "crawl":
        from server.knowledge.app.crawl_sources import require_operator as crawl_operator

        await crawl_operator(src)
    await require_source_admin(input.org, input.namespace, refused=_EVIDENCE_ADMIN)
    wanted = GroupEvidence(sent.mode, sent.mode == "org" and sent.authoritative_directory)
    if wanted.org:
        _require_mirrored_evidence(src)
        # An older build ignores the option and reads the source's own groups (narrower),
        # but a crawl source's options must parse there.
        await machines.require_fleet(ch.get_client(), ORG_IDENTITY_MIGRATION)
    if input.dry_run:
        shown = await org_identity.evidence_preview(src, wanted, limit=_EVIDENCE_PREVIEWED)
        designated = shown.designated
        preview = KnowledgeSourceGroupEvidencePreview(
            mode=wanted.mode,
            authoritative_directory=wanted.authoritative_directory,
            identity_source=None if designated is None else [designated.namespace, designated.name],
            groups=[KnowledgeSourceEvidenceGroup(**dataclasses.asdict(g)) for g in shown.groups],
            groups_matched=shown.matched,
            preview_sha256=shown.preview_sha256,
        )
        return KnowledgeSourceUpdateOutput(
            name=src.name, group_evidence=preview, **await card_update_registration(src)
        )
    async with sources_lease(input.org, input.namespace):
        fresh = await fresh_under_lease(src, "knowledge.source.update")
        if wanted.org:
            _require_mirrored_evidence(fresh)
        assigned = domain.is_assigned(fresh)
        row = (
            registrant_change(fresh, group_evidence=wanted)
            if assigned
            else dataclasses.replace(fresh, group_evidence=wanted)
        )
        if row is not None and fresh.group_evidence != wanted:
            if _evidence_widens(fresh.group_evidence, wanted):
                designated = await org_identity.source_of(fresh.org)
                widening.require_preview(
                    input.preview_sha256,
                    org_identity.evidence_hash(fresh, wanted, designated),
                    needs="trusting the org's directory for a source's groups needs the "
                    "preview_sha256 of the same call with dry_run",
                )
            if assigned:
                await store.insert_assigned_source(row)
            else:
                await store.insert_source(row)
    return KnowledgeSourceUpdateOutput(name=fresh.name, **await card_update_registration(fresh))


def _require_mirrored_evidence(src: KnowledgeSource) -> None:
    if src.access != domain.MIRRORED_ACCESS:
        raise ValidationError(
            f"source {src.name!r} does not mirror its copies' access lists, so no group entry "
            "admits to them; switch it to mirrored access first",
            reason="group_evidence_unmirrored",
        )


async def _reads_as_preview(
    src: KnowledgeSource, mapping: Mapping[str, Sequence[str]], added: Mapping[str, Sequence[str]]
) -> KnowledgeSourceUpdateOutput:
    """The dry run of `mapping` on `src`, which `added` widens: each label, each target with
    the source's copies whose list names it, and the hash that confirms the mapping. A
    user target the source already maps that Loom now knows as a person, or could not look
    up (`check_persons`, cached, as a read checks it), admits nothing, so it is marked with
    its `refusal` and not counted; one `added` names was just read as no person. The
    copies are counted on a request marked as reading a mirror (503 otherwise, which no op
    call meets); a mirror past what one count reads answers each count None, and the hash
    confirms the mapping all the same."""
    if not request_work.mark_mirrored():
        raise BackendUnavailableError("the source's copies cannot be counted here")
    kept = domain.mapped_users(mapping) - domain.mapped_users(added)
    checked = await check_persons(src.org, kept)
    targets = {t for named in mapping.values() for t in named if not refusal(t, checked)}
    key = (src.namespace, src.source_id)
    counts = (await items_named(src.org, {key: targets}))[key] if targets else {}
    return KnowledgeSourceUpdateOutput(
        name=src.name,
        reads_as={label: list(named) for label, named in mapping.items()},
        labels_without_bot=await _labels_without_bot(src.org, mapping),
        reads_as_preview=[
            ReadsAsLabel(
                label=label,
                targets=target_counts(named, checked, counts),
            )
            for label, named in mapping.items()
        ],
        preview_sha256=_reads_as_hash(src, mapping),
    )


def _require_mappable(src: KnowledgeSource) -> None:
    """A `reads_as` mapping belongs to a mirrored source whose copies a namespace shares or
    a worker subject uploads: a namespace-wide source is read by the namespace's readers,
    and a connected, crawl or source worker's own source through its owner."""
    if src.access != domain.MIRRORED_ACCESS:
        raise BadConfigError(
            "reads_as applies to a mirrored source: a namespace-wide source is read by the "
            "namespace's readers"
        )
    if not domain.is_assigned(src) and (
        src.credential_mode != "shared" or domain.is_worker_source(src)
    ):
        raise BadConfigError(
            "reads_as applies to a shared source or one assigned to a worker subject"
        )


async def _labels_without_bot(org: str, mapping: Mapping[str, Sequence[str]]) -> list[str] | None:
    """The labels of `mapping` no active bot of `org` declares, sorted; None when the bots
    cannot be read, which refuses nothing. It names labels the caller sent, never a bot."""
    if not mapping:
        return []
    try:
        declared = await machines.declared_labels(org)
    except Exception as e:  # noqa: BLE001 — a hint must not fail a stored mapping
        log.warning("reads_as: the bots could not be read for the label hint: %s", type(e).__name__)
        return None
    return sorted(set(mapping) - declared)


async def _set_recheck_age(
    src: KnowledgeSource, input: KnowledgeSourceUpdateInput, seconds: int
) -> KnowledgeSourceUpdateOutput:
    """Set the source's recheck age, sent with no other change, for a namespace
    administrator, under the sources lease; a value the source holds writes nothing. Only
    a shared or connected source whose copies are read per item takes one
    (`domain.takes_recheck`), at most the bound its copies' lists are read within
    (`knowledge_source_acl_stale_seconds`), past which a copy is withheld whatever a
    recheck would say. An age is stored only once every live process keeps it
    (`RECHECK_AGE_MIGRATION`); turning it off writes no new shape."""
    if domain.is_worker_source(src) and not domain.is_assigned(src):
        raise ValidationError(_RECHECK_WORKER, code="SOURCE_WORKER_OWNED")
    if other := sorted(domain.changed_fields(input) - {"recheck_after_s"}):
        raise BadConfigError(
            f"recheck_after_s is set in its own call: send it without {', '.join(other)}",
            reason="recheck_alone",
        )
    if not domain.takes_recheck(src):
        raise BadConfigError(_RECHECK_PER_ITEM, reason="recheck_after_s")
    bound = int(settings.knowledge_source_acl_stale_seconds)
    if seconds > bound:
        raise ValidationError(
            f"recheck_after_s is at most {bound} seconds, the bound a copy's access list "
            "is read within (knowledge_source_acl_stale_seconds)",
            reason="recheck_above_bound",
        )
    await require_source_admin(input.org, input.namespace, refused=_RECHECK_ADMIN)
    if seconds:
        await source_gates.require_fleet(domain.RECHECK_AGE_MIGRATION)
    async with sources_lease(input.org, input.namespace):
        fresh = await fresh_under_lease(src, "knowledge.source.update")
        if fresh.recheck_after_s != seconds:
            await store.insert_source(dataclasses.replace(fresh, recheck_after_s=seconds))
    return KnowledgeSourceUpdateOutput(name=fresh.name, **await card_update_registration(fresh))


async def _set_assigned_rate_budget(
    src: KnowledgeSource, input: KnowledgeSourceUpdateInput, budget: dict[str, Any]
) -> KnowledgeSourceUpdateOutput:
    """A source assigned to a worker takes its declared rate alone or beside `paused`,
    which runs first and whose answer stands; alone it answers its copies kept. The two
    writes take the sources lease one after the other, so a call that answers an error
    from the rate's write has stored the pause already; a retry converges, since a value
    the source already holds writes nothing."""
    if domain.changed_fields(input) - {"rate_budget", "paused"}:
        _require_native(src)
    if set(budget.get("classes", {})) - {"default"}:
        raise BadConfigError(_RATE_ASSIGNED_CLASSES, reason="rate_budget")
    source_draw.check_rate_budget(src.kind, budget)
    await require_source_admin(input.org, input.namespace, refused=_RATE_ADMIN)
    answer = (
        await _set_paused(src, input, input.paused)
        if input.paused is not None
        else KnowledgeSourceUpdateOutput(name=src.name, copies="kept")
    )
    await _set_worker_rate_budget(src, budget)
    return answer


async def _set_worker_rate_budget(src: KnowledgeSource, budget: dict[str, Any]) -> None:
    """Keep an assigned source's declared rate in its sync detail, whose other keys and
    stamp stay: its registration bytes are the worker format's, which takes no field this
    build adds. Written under the sources lease, as every write of that state; {} stores
    null, which reads as none, and an equal value writes nothing. A source with no state
    gets one holding the key alone, which reads as a source never turned."""
    async with sources_lease(src.org, src.namespace):
        fresh = await fresh_under_lease(src, "knowledge.source.update")
        state = await _read_state(fresh)
        detail = domain.json_object(state.get("detail", ""))
        if rate_budget.parsed(detail.get(rate_budget.DETAIL_KEY)) != budget:
            await _update_state(fresh, state, {rate_budget.DETAIL_KEY: budget or None})


def _registration_answer(src: KnowledgeSource, recording_links: bool) -> dict[str, Any]:
    """What an update answers of the registration it leaves `src` with."""
    return {
        "items": src.items,
        "include": _answered_include(src),
        "config": domain.answered_config(src),
        "repo": src.repo,
        **options_shown(src),
        "recording_links": recording_links,
    }


async def card_update_registration(src: KnowledgeSource) -> dict[str, Any]:
    """What a card update answers of the registration it leaves as it was: all of it for a
    shared source, whose details are the namespace's (`_source_access`), a chat source's
    channel items as list and inspect show them to the admin who sent it
    (`source_items_view.update_view`); and only the repository of a connected, crawl or
    worker source, whose details are its owner's, operator's or worker's."""
    if src.credential_mode != "shared" or domain.is_worker_source(src):
        return {"repo": src.repo}
    answer = _registration_answer(src, await recording_links_in_force(src))
    if src.kind == domain.CHAT_KIND:
        view = await source_items_view.update_view(src, source_items_view.item_channels(src.items))
        answer["items"] = source_items_view.apply_items(src.items, view)
    return answer


async def recording_links_in_force(src: KnowledgeSource) -> bool:
    """A recording source's switch as its controls hold it; off for another kind and for
    controls that cannot be read."""
    if src.kind != "recording":
        return False
    from server.knowledge.app import source_controls  # it imports this module

    try:
        return (await source_controls.controls_of(src)).recording_links
    except controls_domain.ControlsUnreadable:
        return False


class _LinksAsked(NamedTuple):
    """The `recording_links` an update answers, and whether `_commit_update` writes it."""

    value: bool
    write: bool


async def _recording_links_asked(
    src: KnowledgeSource, input: KnowledgeSourceUpdateInput
) -> _LinksAsked:
    """The `recording_links` an update sets, or the value in force when it sends none.
    Turning links on needs `confirm` equal to the source's name (CONFIRM_REQUIRED, with the
    transcripts that would carry one); turning them off needs nothing. Writes nothing:
    `_commit_update` writes a change after its own refusals, so a refused update leaves the
    switch as it was."""
    if input.recording_links is None:
        return _LinksAsked(await recording_links_in_force(src), write=False)
    if input.recording_links and domain.recording_mirrored(src):
        raise controls_domain.retention_not_governable(src)
    from server.knowledge.app import source_controls  # it imports this module

    await source_controls.require_controls_fleet()
    try:
        controls = await source_controls.controls_of(src)
    except controls_domain.ControlsUnreadable:
        raise PreconditionFailedError(
            "Loom couldn't read this source's controls: save its retention again with "
            "knowledge.source.set_retention, then change its recording links.",
            reason=controls_domain.RETENTION_UNREADABLE,
        ) from None
    asked = input.recording_links
    if asked == controls.recording_links:
        return _LinksAsked(asked, write=False)
    if asked and domain.normalize_name(input.confirm) != domain.normalize_name(src.name):
        n = await discussion_turns.source_document_count(
            src.org, src.namespace, domain.source_tag(src.name)
        )
        raise ValidationError(
            f"Citations of {n:,} transcripts will carry a Zoom link that agents may paste. "
            f"Type the source name ({domain.shown(src.name)}) in `confirm` to turn links on.",
            code="CONFIRM_REQUIRED",
            transcripts=n,
        )
    return _LinksAsked(asked, write=True)


async def _write_recording_links(fresh: KnowledgeSource, asked: bool) -> None:
    """Write `recording_links` into the source's controls as the store holds them now, its
    retention and scope carried forward; the caller holds the sources lease."""
    from server.knowledge.app import source_controls  # it imports this module

    stored = await source_controls.stored_controls(fresh)
    if stored.controls.recording_links != asked:
        await source_controls.write_controls(
            fresh,
            dataclasses.replace(stored.controls, recording_links=asked),
            actor=writer_actor(),
            raw_scope=stored.raw_scope,
        )


async def _commit_update(
    src: KnowledgeSource,
    input: KnowledgeSourceUpdateInput,
    plan: _UpdatePlan | None,
    repo: str | None,
    links: _LinksAsked,
    sent: Mapping[str, Any],
    config: dict[str, Any] | None = None,
    completed: Mapping[str, Any] | None = None,
) -> tuple[KnowledgeSource, _Change]:
    """Write an update under the namespace's sources lease, to the source as it is now:
    its items as `plan` changes them, a recording source's `config` when given, and its
    switches, the `sent` kind options among them, each one the handler `completed` after
    its probe as completed (an attestation with the hash of what it covers), a tracker
    source's lifecycle options refused on items that read no team. Returns the source as
    written and the items added and removed."""
    async with sources_lease(input.org, input.namespace):
        # The probe ran outside the lease: what it checked holds only for the source as
        # it was read, so a source another change moved meanwhile is retried.
        with sequential_reads():
            fresh = await _source_or_404(input.org, input.namespace, src.name)
            # A namespace that went, or an erasure that started, during the probe.
            await _require_source_namespace(input.org, input.namespace)
            await _require_no_erasure(input.org, input.namespace)
        if fresh.source_id != src.source_id:
            raise SourceReplacedError(
                f"source {src.name!r} was removed and added again during this update; "
                "update the current source"
            )
        _require_native(fresh)
        # A switch alone ran no probe: it is set on the source as it is now. An attestation
        # probed the repositories the source held: one another change added since is not
        # among those it covers.
        if (plan is not None or config is not None or completed) and _moved(fresh, src):
            raise OverloadedError("the source changed during the probe; retry", retry_after_s=1)
        change = (
            _updated(fresh, plan.added, plan.removed, plan.include)
            if plan is not None
            else _Change(fresh, [], [])
        )
        updated = change.source
        if fresh.kind == "linear":
            # On the items the update leaves, as the source is now: this update's own item
            # change, or another one since, may leave no team to read.
            _require_team_options(updated.items, sent)
        # After every refusal, so a refused update leaves the links switch as it was.
        if links.write:
            await _write_recording_links(fresh, links.value)
        if input.mine_decisions is not None:
            updated = dataclasses.replace(updated, mine_decisions=input.mine_decisions)
        if repo is not None:
            updated = dataclasses.replace(updated, repo=repo)
        if sent:
            # Set on the options as they are now, as a switch is.
            options = kinds.parse_kind_options(fresh.kind, sent, prior=fresh.kind_options)
            updated = dataclasses.replace(updated, kind_options=options | dict(completed or {}))
        if config is not None:
            updated = dataclasses.replace(updated, config=config)
        # The probe can name an added folder as a drive the source already holds. A changed
        # recording config starts a full listing of its own (`recording_discovery`).
        if (
            updated.items != fresh.items
            or updated.config != fresh.config
            or (plan is not None and plan.include is not None)
        ):
            from server.knowledge.app.source_push import retire

            await retire(fresh)
            # Sealed again: the change may move the credential to the other column.
            await store.insert_source(_with_credential(updated, _stored_credential(fresh)))
            # A fresh full request, so the next turn lists the added items' older files. A
            # recording source moved to meeting ids keeps no progress of its walk by scope. A
            # github turn lists an added repository from its first issue, and one whose
            # ignore lists changed whole, by itself: its request is a plain one, unless a
            # full one waits (`request_for_change`).
            state = await _read_state(updated)
            detail = domain.json_object(state.get("detail", ""))
            await _update_state(
                updated,
                state,
                request_for_change(detail, full=updated.kind != "github"),
                dropped=domain.stale_walk_keys(updated, was=fresh),
            )
            await start_soon(updated, state)
        elif _switches(updated) != _switches(fresh):
            # Only a switch changes: every other column is carried forward, and nothing is
            # listed again; the catalogue leg (a mirrored source's sync turn) retags the
            # documents of a changed repository or author choice.
            await store.insert_source(updated)
    return updated, change


def _switches(src: KnowledgeSource) -> tuple[Any, ...]:
    """The columns an update sets with no item change."""
    return (src.mine_decisions, src.repo, src.kind_options)


async def _source_to_update(input: KnowledgeSourceUpdateInput) -> KnowledgeSource:
    """The source an update names, refused first when it is sent an option of another
    kind, or kind options it does not take, whatever else it asks."""
    src = await _source_or_404(input.org, input.namespace, input.name)
    slack_only = (input.members_notified, input.optout_reaction, input.backfill_days)
    lists = (input.read_again, input.confirm_channels, input.expected_notice_sha256)
    if src.kind != "slack" and (any(v is not None for v in slack_only) or any(lists)):
        raise BadConfigError(
            "members_notified, read_again, confirm_channels, expected_notice_sha256, "
            "optout_reaction and backfill_days: options of a slack source"
        )
    if input.config is not None and src.kind != "recording":
        raise BadConfigError(
            "config: only a recording source's config can be replaced", reason="config"
        )
    worker = domain.is_worker_source(src)
    if sent_options(input.kind_options) and not kinds.takes_options(
        src.kind, src.credential_mode, worker=worker
    ):
        raise BadConfigError(_NO_KIND_OPTIONS, reason="kind_options")
    return src


async def _source_repo(org: str, ref: str) -> str:
    """The id of the repository a source's `repo` names, '' for none; one the caller cannot
    read is refused as an unknown one is."""
    if not ref.strip():
        return ""
    found = await readable_repo(org, ref)
    if found is None:
        named = written_ref(ref) or "the repository named"
        raise BadConfigError(
            f"repo: {named} is unknown to this server, or you cannot read it",
            reason="repository_unknown",
        )
    return found.repo_id


def _names_items(input: KnowledgeSourceUpdateInput) -> bool:
    """Whether an update names an item, a link or `include` to change."""
    named = (input.add_items, input.add_links, input.remove_items, input.remove_links)
    return any(named) or input.include is not None


async def _set_paused(
    src: KnowledgeSource, input: KnowledgeSourceUpdateInput, paused: bool
) -> KnowledgeSourceUpdateOutput:
    """Pause or resume a source. A native source: `_set_native_paused`. A worker source:
    beside this, `update` changes only its card (`catalog_admin.update_card`) and its
    secret policy and allow patterns (`_set_screening`), and of one assigned to a worker
    subject also its declared rate (`_set_assigned_rate_budget`, which calls this first
    for a `paused` sent beside it), `discover_org_wide` (`_set_discovery`),
    `group_evidence` (`_set_group_evidence`) and, where it is mirrored, `reads_as`
    (`_set_reads_as`). A source worker's registration: by its owner or a namespace
    administrator, as its removal; one new version of the row holds the flag, written
    under the sources lease, and a value it already holds writes nothing. No account fence
    is taken: the write changes no authority, generation or selection. A source assigned
    to a worker subject: by the subject that assigned it (`assigned_sources.set_paused`).
    The answer's `copies` says what the call does to the stored copies."""
    if not domain.is_worker_source(src):
        return await _set_native_paused(src, input, paused)
    other = (input.crawl_options, input.mine_decisions, input.repo, input.recording_links)
    if _names_items(input) or any(change is not None for change in other):
        _require_native(src)
    if domain.is_assigned(src):
        from server.knowledge.app.assigned_sources import set_paused

        return await set_paused(src, paused)
    from server.knowledge.app.connected_sources import require_operator

    await require_operator(src)
    async with sources_lease(src.org, src.namespace):
        fresh = await fresh_under_lease(src, "knowledge.source.update")
        await require_operator(fresh)
        config, selection = _registered(fresh)
        if config.paused != paused:
            row = encode_worker_source(
                org=fresh.org,
                namespace=fresh.namespace,
                name=fresh.name,
                source_id=uuid.UUID(fresh.source_id),
                owner=fresh.owner_subject,
                config=config.model_copy(update={"paused": paused}),
                selection=selection,
            )
            await store.insert_worker_registration(domain.same_registration(row, fresh))
    return KnowledgeSourceUpdateOutput(
        name=src.name, copies="none" if config.mode == "live" else "kept"
    )


async def _set_native_paused(
    src: KnowledgeSource, input: KnowledgeSourceUpdateInput, paused: bool
) -> KnowledgeSourceUpdateOutput:
    """Pause or resume a native source, sent with no other change, for a namespace
    administrator, and for a crawl source its current operator too, as every change of
    one needs; under the sources lease, and a value the source holds writes nothing. The
    flag is the row's options' (`domain.PAUSED`), whose governed write journals it. A
    pause is stored only once every live process honours it (`SOURCE_PAUSE_MIGRATION`); a
    resume writes no new shape. The sync state, its cursors and a request waiting on it
    are left as they are, so a resumed source's next turn goes on from where its last one
    stopped, and a resume marks a waiting request for the request worker as `start_soon`
    marks any request. Its copies follow their clocks: a pause of a mirrored
    source answers `copies` `withheld_after_acl_bound`, since its copies are withheld once
    its last listing is older than `knowledge_source_acl_stale_seconds`, and a namespace
    source's follow its card's `deletion_lag_action`."""
    if other := sorted(domain.changed_fields(input) - {"paused"}):
        raise BadConfigError(
            f"paused is set in its own call: send it without {', '.join(other)}",
            reason="paused_alone",
        )
    if src.credential_mode == "crawl":
        from server.knowledge.app.crawl_sources import require_operator as crawl_operator

        await crawl_operator(src)
    await require_source_admin(input.org, input.namespace, refused=_PAUSE_ADMIN)
    if paused:
        await source_gates.require_fleet(domain.SOURCE_PAUSE_MIGRATION)
    async with sources_lease(input.org, input.namespace):
        fresh = await fresh_under_lease(src, "knowledge.source.update")
        if fresh.paused != paused:
            await store.insert_source(dataclasses.replace(fresh, paused=paused))
            if not paused:
                state = await _read_state(fresh)
                if domain.json_object(state.get("detail", "")).get("requested_at"):
                    await start_soon(dataclasses.replace(fresh, paused=False), state)
    withheld = paused and fresh.access != domain.NAMESPACE_ACCESS
    return KnowledgeSourceUpdateOutput(
        name=fresh.name,
        copies="withheld_after_acl_bound" if withheld else "",
        **await card_update_registration(fresh),
    )


def _registered(
    src: KnowledgeSource,
) -> tuple[WorkerSourceConfig, tuple[ResourceIdentity, ...]]:
    """The registration of a source worker's row, config and selection; any other worker
    row is not one this build changes (SOURCE_WORKER_OWNED)."""
    try:
        return decode_worker_source(src)
    except WorkerSourceRefused:
        _require_native(src)
        raise


# Why a rolling source is not mined: a decision outlives the copy it was mined from.
_ROLLING_MINED = (
    "mine_decisions: a rolling Drive source's copies are derived again within its "
    "rolling_days window and a decision would outlive them, so its documents are not mined"
)


def _mined_on_add(input: KnowledgeSourceAddInput, kind: str, options: Mapping[str, Any]) -> bool:
    """Whether a source added with `options` is mined, as the add stores it and its audit
    row records it: as sent, and off for a rolling source, which refuses it sent on."""
    if rolling.window_of(kind, options) is None:
        return input.mine_decisions
    if input.mine_decisions and "mine_decisions" in input.model_fields_set:
        raise BadConfigError(_ROLLING_MINED, reason="mine_decisions")
    return False


def _require_mined(
    src: KnowledgeSource,
    mine_decisions: bool | None,
    kind_options: KnowledgeSourceKindOptions | None,
) -> None:
    """Refuse turning mining on for a source this build never mines (`domain.mines`),
    a rolling source among them, judged with the `kind_options` the call sends."""
    if not mine_decisions:
        return
    if domain.served(src):
        merged = {**src.kind_options, **sent_options(kind_options)}
        if rolling.rolling_of(dataclasses.replace(src, kind_options=merged)) is not None:
            raise BadConfigError(_ROLLING_MINED, reason="mine_decisions")
        return
    if domain.is_assigned(src):
        raise BadConfigError("A source filled by a document worker is never mined.")
    raise BadConfigError(
        "Decisions are mined only from a source shown to every reader of its namespace."
    )


# How an update removes a held project or team the tracker no longer resolves.
_REMOVE_PROJECT = "; remove a source's own project by its id"
_REMOVE_TEAM = "; remove a source's own team by the id knowledge.source.list shows"


class _UpdatePlan(NamedTuple):
    """An update's change, checked and probed before the lease."""

    added: list[dict[str, Any]]
    removed: list[dict[str, Any]]
    include: list[str] | None
    probe: KnowledgeSourceProbe


async def _update_plan(
    src: KnowledgeSource,
    input: KnowledgeSourceUpdateInput,
    *,
    credential: Credential | None = None,
    probe_added: bool = True,
) -> _UpdatePlan | None:
    """The change `input` asks of `src`, refused before any probe when it cannot be
    made, its added items (unless not `probe_added`: the caller probes every item after
    it) and, for a new `include`, the kept file items probed; None when it changes
    nothing (an `include` restated, items added as they are held)."""
    # A link sent again names what the source holds, so it changes nothing.
    added = _items_of(src.kind, input.add_items, input.add_links, "add_", held=src)
    # A folder entry and a drive entry of one id both name the held drive: once.
    removed = domain.unique_items(
        _as_held(src, _items_of(src.kind, input.remove_items, input.remove_links, "remove_"))
    )
    added_fields = [f for f in ("add_items", "add_links") if getattr(input, f)]
    _require_count(src.kind, added, added_fields)
    # Each removed entry must match a held item, so this bounds the short-id lookup.
    if domain.named_count(removed) > len(src.items):
        fields = " and ".join(f for f in ("remove_items", "remove_links") if getattr(input, f))
        raise BadConfigError(f"{fields}: names more items than the source holds")
    include = _include(input.include, src.kind)
    if include == domain.include_in(src.config):
        include = None  # restated as it is: no change to check or store
    if not added and not removed and input.include is None:
        # Only a source this build serves takes the switch with no item change.
        if domain.served(src):
            raise BadConfigError(
                "name an item, a link, include, mine_decisions or a kind option to change"
            )
        raise BadConfigError("name an item, a link or include to change")
    await _require_source_namespace(src.org, src.namespace)
    await _require_no_erasure(src.org, src.namespace)
    if not added and not removed and include is None:
        return None
    if credential is None:
        credential = _stored_credential(src)
    # Short ids and team keys to UUIDs, the added and the removed in one lookup; a held
    # project or team the tracker no longer resolves is removed by its id, as
    # knowledge.source.list shows.
    removing = {i["slug_id"]: _REMOVE_PROJECT for i in removed if "slug_id" in i}
    removing |= {i["key"]: _REMOVE_TEAM for i in removed if i["type"] == "team" and "key" in i}
    resolved = await _resolved(src.kind, added + removed, credential, removing)
    n = len(added)
    added, removed = domain.unique_items(resolved[:n]), domain.unique_items(resolved[n:])
    _require_count(src.kind, added, added_fields)
    # Refuses a change it cannot make, before the probe: a rollout one too.
    change = _updated(src, added, removed, include)
    pending, new = change.source, change.added
    if pending.items == src.items and include is None:
        return None  # every added item is held as it is, as a retried call sends them
    await _require_customer_requests(src.org, src.namespace, src.kind, new)
    await source_gates.require_fleet(
        source_gates.gate_of(pending.kind, pending.items, {}, pending.config)
    )
    probe = KnowledgeSourceProbe()
    # A board a held item selects, or a board rule, needs the projects read as an added
    # item's boards do, though the probe reads the added items alone.
    boards = bool(github_boards.selected(pending.items)) or bool(
        pending.kind_options.get(github.BOARD_RULES.key)
    )
    options = (
        {"include": include}
        if include is not None
        else _probe_options(
            src.kind, src.config, github.attested_ids(src.kind_options), projects_read=boards
        )
    )
    probed = new
    if new and probe_added:
        # The items as the probe names them (a recursive folder at a drive's root: the drive).
        probe, probed = await _probe_items(src.kind, new, options, credential)
    # A new `include` that names no kind of a file the source keeps would leave it
    # listing nothing: the kept files, not the added ones or the removed.
    kept = _kept_files(pending, probed) if include is not None else []
    if kept:
        kept_probe, _ = await _probe_items(
            src.kind, kept, options, credential, ", or remove it with remove_items"
        )
        if not probed:
            probe = kept_probe
    return _UpdatePlan(probed, removed, include, probe)


def _stored_credential(src: KnowledgeSource) -> str:
    credential = credential_of(src)
    if not credential:
        raise ValidationError(
            "the stored credential no longer opens; rotate it first", code="CREDENTIAL_REFUSED"
        )
    return credential


async def _resolved_new(
    input: KnowledgeSourceAddInput, kind: str, items: list[dict[str, Any]], sent: list[str]
) -> list[dict[str, Any]]:
    """An add's items as the store names them, each once and within its kind's bounds: a
    project may be named by its short id (a link's, or an item's `slug_id`), a team by its
    key, and the store's id is the UUID. Customer requests need a restricted namespace."""
    items = domain.unique_items(await _resolved(kind, items, input.credential))
    _require_count(kind, items, sent)
    await _require_customer_requests(input.org, input.namespace, kind, items)
    return items


async def _resolved(
    kind: str,
    items: list[dict[str, Any]],
    credential: Credential,
    about: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """`items` with each tracker project's short id and each team's key resolved, in the
    same order and number; the caller drops what then names the same project twice
    (`domain.unique_items`). A short id or key the tracker does not know ends its refusal
    with what `about` names for it."""
    with _store_refusals(about=about or {}):
        return await source_probes.resolve(kind, items, credential)


def _moved(fresh: KnowledgeSource, src: KnowledgeSource) -> bool:
    """Whether another write changed the source between `src`'s read and `fresh`'s:
    its items, config or sealed credential, which a write rewrites and nothing else."""
    return (fresh.items, fresh.config, fresh.credential_enc, fresh.secret_enc) != (
        src.items,
        src.config,
        src.credential_enc,
        src.secret_enc,
    )


def _kept_files(src: KnowledgeSource, added: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The file items `src` holds that `added` did not bring."""
    return [i for i in src.items if i["type"] == "file" and i not in added]


def _as_held(src: KnowledgeSource, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`items` as `src` holds them, so an answer and an audit row name the stored item:
    a folder link parses as `recursive: false`, so it takes the held folder's form, or
    the held drive's at a shared drive's root."""
    held = {domain.item_key(i): i for i in src.items}

    def held_form(item: dict[str, Any]) -> dict[str, Any]:
        key = domain.item_key(item)
        if key in held:
            return held[key]
        if item["type"] == "folder":
            return held.get(domain.item_key({"type": "shared_drive", "id": item["id"]}), item)
        return item

    return [held_form(i) for i in items]


class _Change(NamedTuple):
    """A source after an update, the items it added, and every held item it dropped."""

    source: KnowledgeSource
    added: list[dict[str, Any]]
    removed: list[dict[str, Any]]


def _updated(
    src: KnowledgeSource,
    added: list[dict[str, Any]],
    removed: list[dict[str, Any]],
    include: list[str] | None,
) -> _Change:
    """`src` changed: `removed` out and `added` in, answering every held item the change
    drops as removed. BAD_CONFIG for an item it does not hold, one both added and
    removed, no item left and too many."""
    held = {domain.item_key(i) for i in src.items}
    both = {domain.item_key(i) for i in added} & {domain.item_key(i) for i in removed}
    if both:
        raise BadConfigError(f"an item both added and removed: {sorted(both)[0]}")
    absent = [i for i in removed if domain.item_key(i) not in held]
    if absent:
        raise BadConfigError(f"not an item of the source: {domain.item_key(absent[0])}")
    # An added item held as it is changes nothing; one in another form (a folder made
    # recursive) replaces the held one, and a drive drops a folder of its id beside it.
    incoming = [i for i in added if i not in src.items]
    gone = {domain.item_key(i) for i in removed + incoming}
    kept = [i for i in src.items if domain.item_key(i) not in gone]
    items = _without_drive_folders(kept + incoming)
    added_now = [i for i in incoming if i in items]
    dropped = [i for i in src.items if i not in items]
    if not items:
        raise BadConfigError("that removes every item; knowledge.source.remove ends a source")
    domain.check_item_counts(src.kind, items, "items")
    _require_boards_within(src.kind, items, held=src.items)
    if src.kind == "linear":
        domain.check_tracker_items(items, credential_mode=src.credential_mode)
    elif src.kind == "notion":
        domain.notion_item_rules(items, credential_mode=src.credential_mode)
    config = _stored_options(src.kind, items, include or domain.include_in(src.config))
    return _Change(dataclasses.replace(src, items=items, config=config), added_now, dropped)


def _require_boards_within(
    kind: str, items: Sequence[Mapping[str, Any]], *, held: Sequence[Mapping[str, Any]] = ()
) -> None:
    """BOARDS_MAX when a github source's repository items select more boards than
    knowledge_boards_per_source_max, and more than its `held` items did, so a source over
    a limit lowered since can still drop boards; a board two items of its owner name
    counts once."""
    if kind != "github":
        return
    n, cap = len(github_boards.selected(items)), int(settings.knowledge_boards_per_source_max)
    if n > cap and n > len(github_boards.selected(held)):
        raise ValidationError(
            f"boards: {n} boards selected; knowledge_boards_per_source_max is {cap}",
            code="BOARDS_MAX",
            selected=n,
            limit=cap,
        )


def _boards_change(was: KnowledgeSource, now: KnowledgeSource) -> tuple[list[str], list[str]]:
    """The boards an update made a github source select, and those it no longer selects,
    each `<owner>/<number>` in board order: the update's answer and audit row name them."""
    if now.kind != "github":
        return [], []
    before, after = github_boards.selected(was.items), github_boards.selected(now.items)
    return [b.text() for b in after if b not in before], [
        b.text() for b in before if b not in after
    ]


async def handle_knowledge_source_parse_links(
    input: KnowledgeSourceParseLinksInput,
) -> KnowledgeSourceParseLinksOutput:
    return KnowledgeSourceParseLinksOutput(
        links=[
            KnowledgeSourceParsedLink(
                link=p.link, kind=p.kind, item=p.item, unreadable=p.unreadable
            )
            for p in parse_links(input.links)
        ]
    )


async def handle_knowledge_source_remove(
    input: KnowledgeSourceRemoveInput,
) -> KnowledgeSourceRemoveOutput:
    name = domain.normalize_name(input.name)
    if domain.normalize_name(input.confirm) != name:
        raise ValidationError(
            f"type the source name ({domain.shown(name)}) in `confirm` to retire it",
            code="CONFIRM_REQUIRED",
        )
    reason, requester = _removal_asked_by(input)
    if input.delete_documents:
        from server.knowledge.app import source_rules  # it imports this module

        await source_rules.require_privacy_fleet()
    # The links go first, outside the lease: a large source's retraction outlasts the
    # lease's bound on one write. It is idempotent, and a removal refused after it leaves
    # the items to the next sync turns the server runs for the source (`_links_left`), as
    # a failed retraction does.
    with sequential_reads():
        first = await _source_to_remove(input, name)
    async with (
        _links_retracted(first) as retract,
        sources_lease(input.org, input.namespace),
    ):
        with sequential_reads():
            src = await _source_to_remove(input, name)
            worker = domain.is_worker_source(src)
            # Copies kept in the namespace itself: a mirrored assignment's live in the
            # mirror and go as every mirrored source's do.
            assigned = domain.is_assigned(src) and src.access == domain.NAMESPACE_ACCESS
            pending = 0
            on_hold = (
                await legal_holds.held_count_of_source(src.org, src.namespace, src.name)
                if input.delete_documents
                else 0
            )
        if src.source_id != first.source_id:
            await retract(src)  # removed and added again since the first read
        async with governance_journal.removal(
            "knowledge.source.remove",
            org=src.org,
            namespace=src.namespace,
            body={"source_id": src.source_id, "documents": bool(input.delete_documents)},
            actor=writer_actor(),
        ):
            # The delete request rides on the inactive registry row, which no sync-state
            # write touches. It is recorded even with no documents counted now: a sync
            # turn running meanwhile may still write one, and the worker clears the
            # request once none is left.
            pending_delete = input.delete_documents
            queued = None
            # One time, to the millisecond its change row keeps, stamps the queue entry
            # and the change, which binds them: the worker reads a change at any other
            # time as an earlier request's that never retired the source.
            stamp = as_aware_utc(naive_utc_now_ms())
            if assigned or src.access == domain.MIRRORED_ACCESS:
                # A mirrored source's copies, an owner's worker copies among them, always
                # go, and so do an assigned source's: every reader of the namespace reads
                # those until they are tombstoned.
                queued = await _queue_removal(src, queued_at=stamp.isoformat())
                pending_delete = queued is not None
            change, at = None, None
            if input.delete_documents:
                # Before the retired row: the worker reads the change to remove every copy
                # for good, and reads none as a restorable retirement.
                at, change = await _write_removal_change(src, worker, reason, requester, stamp)
            copies = await _removed_copies(src, queued=pending_delete) if worker else ""
            retired = domain.retired(src, pending_delete)
            from server.knowledge.app.source_push import retire

            await retire(src)
            await _write_removed(retired, queued)
            await _mark_removed(src, stamp)
            await _drop_exclusions(src)
            await _drop_audits(src.org, src.namespace, [src])
            await catalog_admin.blank_card(src)
            unsettled = await _drop_governance(src.org, src.namespace, [src])
            if src.kind in ARCHIVE_KINDS:
                await _end_import_jobs(src)
            await _retract_late_links(src)  # last: a slow pass costs no other step
    # After the lease: candidates are paged, and a failure leaves them to governance.
    await _cancel_candidates(src, unsettled.get(src.name, []))
    catalog_admin.start_index(src)
    withheld = src.access == domain.MIRRORED_ACCESS
    if change is not None:
        # Outside the sources lease: the change is written and the row inactive, so the
        # worker removes whatever this request's bound leaves.
        pending = await _finish_for_good(src, at, change, assigned=assigned, held=on_hold)
    elif assigned:
        # Outside the sources lease: the entry is queued and the row inactive, so the
        # worker finishes whatever this request's bound leaves.
        from server.knowledge.app.source_retirements import retire_removed

        note_budget_shape("assigned")  # the request retires copies before it answers
        pending = await retire_removed(src)
    return KnowledgeSourceRemoveOutput(
        name=src.name,
        documents_pending=0 if withheld else pending,
        documents_on_hold=on_hold,
        copies=copies,
        documents_withheld=withheld and change is not None,
        change_id=change.change_id if change is not None else "",
    )


async def _source_to_remove(input: KnowledgeSourceRemoveInput, name: str) -> KnowledgeSource:
    """The source a removal names, once the caller may remove it: the active one, or
    with `delete_documents` the latest retired one, whose documents can still be removed
    for good. SOURCE_NOT_FOUND when there is none."""
    src = await store.get_source(input.org, input.namespace, name)
    if src is None and input.delete_documents:
        # A retired source (removed keeping its documents, or retired with its namespace).
        src = await store.latest_source(input.org, input.namespace, name)
    if src is None:
        raise domain.source_not_found(input.namespace, name)
    await require_manager(src)
    return src


@contextlib.asynccontextmanager
async def _links_retracted(
    src: KnowledgeSource,
) -> AsyncIterator[Callable[[KnowledgeSource], Awaitable[None]]]:
    """A removal's block once `src`'s links are retracted (`_retract_links`), given the
    call that retracts another source's the same way. When a retraction or the block
    raises, the `current` records of each source retracted are marked `pending` again
    (`_links_left`) before the error goes on."""
    reached: list[KnowledgeSource] = []

    async def retract(other: KnowledgeSource) -> None:
        reached.append(other)
        await _retract_links(other)

    try:
        await retract(src)
        yield retract
    except Exception:  # re-raised: a refused or failed removal leaves its items to derive again
        await _links_left(reached)
        raise


async def _retract_links(src: KnowledgeSource) -> None:
    """Before anything of a removal is written: the links and aliases the source's items
    own, tombstoned. A failure a retry may pass (`retry_may_pass`) answers 503 and
    leaves the source active; the pages of items the retraction finished read
    `retracted` and the rest `pending`, so the retry starts where it stopped. Until then
    every sync turn the server runs for the source takes up the `pending` records left
    (`item_links_write.catch_up`); a source assigned to a worker subject runs none, and
    its items wait for their next write. Any other error, such as a refused statement,
    raises as it is: no retry would pass it."""
    try:
        await item_links_write.retract_source(src)
    except Exception as e:  # re-raised unless a retry may pass it; the source stays active
        if not retry_may_pass(e):
            raise
        log.warning("links of a removed source in %s not retracted: %s", src.org, type(e).__name__)
        raise BackendUnavailableError(
            "the source's links could not be retracted, so the source was not removed. "
            "Retry the call.",
            retry_after_s=5,
        ) from e


async def _links_left(reached: Sequence[KnowledgeSource]) -> None:
    """A removal refused or failed once its retraction may have run: every `current`
    record of each source it reached marked `pending`
    (`item_links_write.mark_source_pending`). A wave that wrote one while the retraction
    ran may hold it over tombstoned rows, and a pending record reads behind, so the next
    sync turns the server runs for the source derive the item again; a source assigned
    to a worker subject runs none, and its items wait for their next write. A failure is
    logged: the removal's own error answers."""
    for src in reached:
        try:
            await item_links_write.mark_source_pending(src)
        except Exception as e:  # noqa: BLE001 — the removal's own error answers; an item left current is derived again when it changes upstream
            log.warning(
                "links of a source left in %s not marked pending: %s", src.org, type(e).__name__
            )


# The share of what is left of the sources lease's block the removal's late retraction
# takes: it is the block's last step, so only the block's exit needs the rest.
LATE_RETRACT_SHARE = 0.9  # not a setting: a bound inside one write


async def _mark_removed(src: KnowledgeSource, at: datetime) -> None:
    """Once the registry row is retired: the removal's mark in the source's sync state
    (`domain.REMOVAL_MARK`, its id and `at`), the only cause the governance pass's link
    repair reads, and a github source's board state emptied (`source_boards.forget`).
    Under the sources lease, as every sync-state write: a turn writes no state for a
    source no longer registered, and an add of the name starts a new one. A failure is
    logged: the source is removed, the repair leaves it alone, and a source added again
    under the name reads none of its board state, which names the source by id."""
    mark = {"source_id": src.source_id, "at": at.isoformat()}
    try:
        await _update_state(src, await _read_state(src), {domain.REMOVAL_MARK: mark})
        if src.kind == "github":
            await source_boards.forget(src.org, src.namespace, src.name)
    except Exception as e:  # noqa: BLE001 — the source is retired; unmarked, the repair leaves what a late wave wrote
        log.warning("a removed source in %s not marked: %s", src.org, type(e).__name__)


async def mark_removal_done(src: KnowledgeSource, at: datetime, *, wait_s: float) -> None:
    """The governance pass's link repair left removed `src` holding no item, under its
    turn lease: `done_at` on the removal's mark, so later passes skip it. Under the
    namespace's sources lease, as every sync-state write, waiting up to `wait_s` for it
    (OVERLOADED past that); nothing when the state no longer carries this source's
    mark."""
    async with sources_lease(src.org, src.namespace, wait_s=wait_s):
        state = await _read_state(src)
        detail = domain.json_object(state.get("detail", ""))
        if domain.removal_mark(detail.get(domain.REMOVAL_MARK), src.source_id) is None:
            return
        mark = detail[domain.REMOVAL_MARK]
        await _update_state(src, state, {domain.REMOVAL_MARK: {**mark, "done_at": at.isoformat()}})


async def _retract_late_links(src: KnowledgeSource) -> None:
    """Once the registry row is retired: what a sync turn still running wrote after the
    first retraction, tombstoned, within `LATE_RETRACT_SHARE` of what is left of the
    lease's block (`item_links_write.retract_late`). A derive that writes after this reads
    the source retired and retracts its own rows. A failure, a cut pass included, is
    logged: the source is removed, and for a day after the governance pass retracts what
    it left (`source_governance._retired_links`)."""
    try:
        await item_links_write.retract_late(src, share=LATE_RETRACT_SHARE)
    except Exception as e:  # noqa: BLE001 — the source is retired; a derive's own check retracts what a late wave wrote
        log.warning(
            "late links of a removed source in %s not retracted: %s", src.org, type(e).__name__
        )


async def _finish_for_good(
    src: KnowledgeSource,
    at: KnowledgeSource | None,
    change: controls_domain.Change,
    *,
    assigned: bool,
    held: int,
) -> int:
    """A removal for good's part after the sources lease: the copies where `at` holds them
    removed for up to the request's bound, then the source's admins told as the answer
    counts them, `held` of them kept by a legal hold. How many live copies are left."""
    from server.identity.app.admin_mail import tell_source_admins
    from server.knowledge.app.source_retirements import remove_removed

    note_budget_shape("for_good")  # the request removes copies before it answers
    pending = await remove_removed(at, change, assigned=assigned) if at is not None else 0
    await tell_source_admins(
        src.org,
        src.namespace,
        source=src.name,
        documents=change.documents,
        held=held,
        pending=pending,
        withheld=src.access == domain.MIRRORED_ACCESS,
        reason=change.reason,
    )
    return pending


async def _end_import_jobs(src: KnowledgeSource) -> None:
    """End the open archive import jobs of a removed chat source. The caller holds the
    sources lease."""
    from server.knowledge.app import archive_import  # it imports this module

    try:
        await archive_import.end_jobs(src)
    # A job left open stalls after a week, and then frees its parts.
    except Exception as e:  # noqa: BLE001 — a removal must not wait on its import jobs
        log.warning("source %s: archive import jobs not ended: %s", src.source_id, type(e).__name__)


async def _cancel_candidates(src: KnowledgeSource, change_ids: list[str]) -> None:
    """Cancel the candidates of a removed source's unsettled changes; one that fails is
    left to governance's next pass."""
    from server.knowledge.app import document_removals  # it builds on the write path

    for change_id in change_ids:
        try:
            await document_removals.cancel_candidates(src.org, src.namespace, change_id)
        except Exception as e:  # noqa: BLE001 — governance cancels what is left at its next pass
            log.warning(
                "source %s: candidates of %s not cancelled: %s", src.source_id, change_id, e
            )


def _removal_asked_by(input: KnowledgeSourceRemoveInput) -> tuple[str, str]:
    """The reason and requester of a removal with its documents: privacy and the caller
    when not given. Both are refused (422) on a removal that keeps its documents, and a
    requester that is neither an email address nor a principal is refused."""
    if not input.delete_documents:
        if input.reason is not None or input.requester.strip():
            raise BadConfigError(
                "reason and requester record a removal for good: send them with "
                "delete_documents, or leave them out",
                reason="needs_delete_documents",
            )
        return "", ""
    return input.reason or "privacy", requester_of(input.requester, writer_actor())


async def _write_removal_change(
    src: KnowledgeSource, worker: bool, reason: str, requester: str, now: datetime
) -> tuple[KnowledgeSource | None, controls_domain.Change]:
    """The applied change of a removal of `src` with its documents, written at `now`, the
    time its queue entry holds, and where its copies are (`_copies_for_good`). The caller
    holds the sources lease."""
    at, found = await _copies_for_good(src, worker=worker)
    change = controls_domain.removal_change(
        src.source_id,
        f"pc_{await controls_store.next_change_no(src.org, src.namespace)}",
        documents=found,
        reason=reason,
        requester=requester,
        confirmed_by=writer_actor(),
        now=now,
    )
    version = await controls_store.change_next_version(
        src.org, src.namespace, src.name, change.change_id
    )
    await controls_store.insert_changes([controls_store.change_row(src, change, version=version)])
    return at, change


async def _copies_for_good(
    src: KnowledgeSource, *, worker: bool
) -> tuple[KnowledgeSource | None, int]:
    """Where a removal of `src` with its documents finds its copies, as the source whose
    `home` is that place, and how many live ones are there. An assigned source is itself,
    its copies in its own key range at each of its homes (`mirrors.assigned_homes`), the
    previous one of a switch included. None and 0 for a mirrored source whose namespace
    has no mirror, a worker source that is neither assigned nor mirrored, or an `access`
    this build does not know, whose copies this build does not reach. The caller holds the
    sources lease."""
    from server.knowledge.app.mirrors import assigned_homes, homed  # it imports this module

    with sequential_reads():
        if domain.is_assigned(src):
            homes = await assigned_homes(src)
            counts = [await store.count_assigned_copies(src.org, at, src.source_id) for at in homes]
            return src, sum(counts)
        at = await homed(src)
        if not domain.has_home(at) or (worker and src.access != domain.MIRRORED_ACCESS):
            return None, 0
        return at, await store.count_documents(src.org, *domain.home(at))


async def _removed_copies(src: KnowledgeSource, *, queued: bool) -> str:
    """`copies` of a removed worker source: `retiring` when it holds a stored copy,
    `none` otherwise. The caller holds the sources lease and reads this before the
    retirement runs. An assigned source's copies are counted in its namespace; a mirrored
    one's, and a source worker's registration's, in the mirror its retirement was queued
    under (`queued`), and a `live` one or a namespace without a mirror stores none."""
    from server.knowledge.app.mirrors import live_mirror

    with sequential_reads():
        if domain.is_assigned(src) and src.access == domain.NAMESPACE_ACCESS:
            held = await store.count_assigned_copies(src.org, src.namespace, src.source_id)
        elif queued and (mirror := await live_mirror(src.org, src.namespace)):
            held = await store.count_documents(src.org, mirror, domain.source_id_tag(src.source_id))
        else:
            held = 0
    return "retiring" if held else "none"


async def _drop_exclusions(src: KnowledgeSource) -> None:
    """The exclusion list of a source that was removed, or retired with its namespace,
    goes with it: the row that holds one is written empty. After the row went inactive,
    so a write that fails leaves a list that names the retired source's id and is
    nobody's (`exclusions.of_source`). The caller holds the sources lease."""
    with sequential_reads():
        stored = (await exclusion_store.read(src.org, src.namespace, [src.name])).get(src.name)
    if stored is not None and stored.detail:
        await exclusion_store.write(src.org, src.namespace, src.name, source_id="", detail="")


async def _drop_audits(org: str, namespace: str, srcs: Sequence[KnowledgeSource]) -> None:
    """The extractor audits of sources that were removed or retired go with them, after
    their rows went inactive: the samples and labels are keyed by the source's name, so a
    source added again under it would otherwise take on labels of rules its profile never
    ran. The caller holds the sources lease."""
    await audit_store.retire_sources(org, namespace, [s.name for s in srcs])


async def _drop_governance(
    org: str, namespace: str, srcs: list[KnowledgeSource]
) -> dict[str, list[str]]:
    """The retention controls, exclusion rules and pending changes of sources that were
    removed or retired with their namespace go with them, in keyed statements only,
    whatever the count: one read per table, each pending change written `cancelled`, each
    controls row of the live id written back to the defaults under the nil id (which
    stops a running governance leg before its next batch), each active rule and profile
    row written `removed` and blanked, and the governance rows reset keeping their
    `unsettled` ids plus the changes just cancelled. A recording source's store check row
    is written empty, and its follow-mode id, its check's id and the id of the check that
    one replaced join those ids. Answers {name: ids cancelled}, whose candidates the
    caller cancels after the lease. The caller holds the sources lease."""
    # A mirrored source's rules go too, and an assigned source's retention.
    governed = [s for s in srcs if domain.governed(s) or domain.retention_governed(s)]
    if not governed:
        return {}
    names = [s.name for s in governed]
    recordings = [s.name for s in governed if s.kind == "recording"]
    with sequential_reads():
        controls = await controls_store.read_controls(org, namespace, names)
        pending = await controls_store.read_changes(org, namespace, names, states=("pending",))
        states = await gov_store.read_states(org, namespace, names)
        rules = await rules_store.read_active(org, namespace, names, with_profile=True)
        checks = await check_store.read_checks(org, namespace, recordings) if recordings else {}
    by_name = {s.name: s for s in governed}
    cancelled: dict[str, list[str]] = {}
    change_rows: list[dict[str, Any]] = []
    for row in pending:
        src = by_name.get(str(row["source_name"]))
        if src is None or str(row.get("source_id")) != src.source_id:
            continue
        cancelled.setdefault(src.name, []).append(str(row["change_id"]))
        change_rows.append(
            {
                **row,
                "org": org,
                "namespace": namespace,
                "state": "cancelled",
                "changed_at": utc_now(),
                "agent": "-",
                "user_id": "-",
                "session_id": "-",
            }
        )
    blanks = [
        s
        for s in governed
        if (kept := controls.get(s.name)) is not None and str(kept.get("source_id")) == s.source_id
    ]
    emptied: dict[str, check_store.StoredCheck] = {}
    for s in governed:
        own, stored = controls.get(s.name), checks.get(s.name)
        if own is not None and str(own.get("source_id")) == s.source_id and own.get("follow_store"):
            cancelled.setdefault(s.name, []).append(check_domain.follow_change_id(s.source_id))
        if stored is not None and stored.source_id == s.source_id:
            emptied[s.name] = check_store.StoredCheck("", "")
            ran = check_domain.decode(stored.source_id, stored.detail, source_id=s.source_id)
            if ids := [i for i in (ran.check_id, ran.replaces) if i]:
                cancelled.setdefault(s.name, []).extend(ids)
    stateful = {s.name for s in blanks} | set(cancelled) | set(states)
    if emptied:
        await check_store.write_checks(org, namespace, emptied)
    if change_rows:
        version = await controls_store.change_next_version(org, namespace)
        await controls_store.insert_changes([{**r, "version": version} for r in change_rows])
    if blanks:
        version = await controls_store.controls_next_version(org, namespace)
        await controls_store.insert_controls(
            [
                controls_store.controls_row(
                    s, controls_domain.defaults(s.kind, ""), "", actor="", version=version
                )
                for s in blanks
            ]
        )
    await _drop_rules(org, namespace, by_name, rules)
    deltas = {
        s.name: (
            s.source_id,
            controls_domain.StateDelta(reset=True, add_unsettled=tuple(cancelled.get(s.name, ()))),
        )
        for s in governed
        if s.name in stateful
    }
    await gov_store.update_states(org, namespace, deltas)
    return cancelled


async def _drop_rules(
    org: str,
    namespace: str,
    by_name: dict[str, KnowledgeSource],
    rows: Sequence[dict[str, Any]],
) -> None:
    """Each active rule and profile row of a dropped source id written `removed` and
    blanked, in one insert at one version past every rule row of the namespace."""
    mine = [
        (src, r)
        for r in rows
        if (src := by_name.get(str(r["source_name"]))) is not None
        and str(r.get("source_id")) == src.source_id
    ]
    if not mine:
        return
    version = await rules_store.rules_next_version(org, namespace)
    await rules_store.insert(
        [rules_store.removed_from_read(src, r, actor="", version=version) for src, r in mine]
    )


async def require_manager(src: KnowledgeSource) -> None:
    """Who removes a source, and who changes its exclusion list: the subject that
    assigned an assigned source or the deployment's operator; the owner or a namespace
    administrator for any other worker source and a connected one; a current operator
    for a crawl source; a namespace administrator for the rest."""
    if domain.is_assigned(src):
        _require_registrant_or_operator(src)
    elif domain.is_worker_source(src) or src.credential_mode == "connected":
        from server.knowledge.app.connected_sources import require_operator

        await require_operator(src)
    elif src.credential_mode == "crawl":
        from server.knowledge.app.crawl_sources import require_operator as crawl_operator

        await crawl_operator(src)
    else:
        await require_source_admin(src.org, src.namespace)


def _require_registrant_or_operator(src: KnowledgeSource, does: str = "removes it") -> None:
    """An assigned source is removed only by the subject that assigned it, which
    `managed_by` shows every reader of the namespace. The deployment's operator, a
    token that wields `platform_admin`, removes it too, which is how a rollback takes
    the copies away. Anyone else, a namespace or org administrator included, is
    refused. With sign-in off no transport asks for a token, so there is no caller to
    refuse. The same callers accept a retirement its turn held; `does` ends the refusal
    with what the two alone do."""
    auth = current_auth()
    if auth is None:
        if not settings.auth_actually_required():
            return
    elif auth.subject == src.registrant_subject or auth.has_role(Role.PLATFORM_ADMIN):
        return
    refused = (
        f"source {src.name!r} is managed by {src.registrant_subject}; only that subject "
        f"or a platform administrator {does}"
    )
    raise AuthInsufficientError(
        authz.unwielded_note(refused, authz.wielding_admits(auth), auth),
        code="SOURCE_MANAGED_BY_REGISTRANT",
    )


async def _require_syncable(src: KnowledgeSource) -> None:
    """A native source the caller may ask a sync of, and one not paused (SOURCE_PAUSED)."""
    _require_native(src)
    if src.credential_mode == "connected":
        from server.knowledge.app.connected_sources import require_operator

        await require_operator(src)
    elif src.credential_mode == "crawl":
        from server.knowledge.app.crawl_sources import require_operator as crawl_operator

        await crawl_operator(src)
    else:
        await require_source_admin(src.org, src.namespace)
        _require_served(src)
    if src.paused:
        raise _paused(src)


async def handle_knowledge_source_sync_now(
    input: KnowledgeSourceSyncNowInput,
) -> KnowledgeSourceSyncNowOutput:
    if input.profile_digest and not input.qualify:
        raise BadConfigError(
            "profile_digest names the revision of a spec to qualify: send it with qualify",
            reason="profile_digest_needs_qualify",
        )
    src = await _source_or_404(input.org, input.namespace, input.name)
    if input.retry:
        await _require_retry(src, input)
    if input.qualify:
        return await _request_qualification(input, src)
    if domain.is_assigned(src):
        return await _request_assigned_sync(input, src)
    if domain.is_worker_source(src):
        return await _request_worker_refresh(src)
    await _require_syncable(src)
    _require_supported_recording_provider(src)
    await _require_source_namespace(input.org, input.namespace)
    async with sources_lease(input.org, input.namespace):
        # A request meant for the source this call read must not be recorded on another
        # source added under the name meanwhile.
        fresh = await fresh_under_lease(src, "knowledge.source.sync_now")
        await _require_syncable(fresh)
        # Only an assigned source holds a retirement, so here `accept_absent` asks for a
        # full pass.
        full = bool(input.full or input.accept_absent)
        starts_after, detail = await _ask(fresh, full=full, retry=input.retry or ())
        requeued = _requeued(detail, input.retry) if input.retry and domain.served(fresh) else None
    return KnowledgeSourceSyncNowOutput(
        name=src.name,
        enabled=bool(settings.knowledge_source_sync_enabled),
        starts_after=starts_after,
        requeued=requeued,
    )


async def _require_retry(src: KnowledgeSource, input: KnowledgeSourceSyncNowInput) -> None:
    """`retry` is a namespace administrator's, for a source this server syncs (a worker
    keeps no failed items on the server), and never rides with `full`, which already
    tries every failed item again."""
    await require_source_admin(
        input.org, input.namespace, "a namespace administrator re-queues a source's failed items"
    )
    if domain.is_assigned(src) or domain.is_worker_source(src):
        raise ValidationError(
            "retry applies to sources this server syncs; a worker source's items are tried "
            "again by its worker's turns",
            field="retry",
        )
    if input.full or input.accept_absent:
        raise ValidationError(
            "full already tries every failed item again; send full or retry", field="retry"
        )


def _requeued(detail: dict[str, Any], retry: Sequence[str]) -> dict[str, int]:
    """A served source's items given up with each class of `retry`, which its next full
    listing tries again: counted from the waits its sync state `detail` holds now. A
    mirrored source answers none, as its `sync` shows no `failed_counts`: its waits are
    kept under its mirror and describe what the mirror holds (`domain.sync_shown`)."""
    waits = detail.get("file_waits")
    counts = failures.failed_counts(waits if isinstance(waits, dict) else {})
    return {c: counts[c] for c in retry}


async def ask_turn(src: KnowledgeSource, *, full: bool = False) -> str:
    """Record a person's sync request for `src` and mark it for the request worker; the
    earliest time its turn starts, ISO UTC, or '' (`start_soon`). The caller holds
    `sources_lease`, under which the sync state is read with its maps."""
    starts_after, _ = await _ask(src, full=full)
    return starts_after


async def _ask(
    src: KnowledgeSource, *, full: bool, retry: Sequence[str] = ()
) -> tuple[str, dict[str, Any]]:
    """`ask_turn` with a retry request's classes, answering the sync state's detail it read
    too. A full request starts over, as an update's does; any other goes through the
    merge rule (`_person_request`), so a request waiting that asks for more is neither
    narrowed nor started over. One a running recording walk took is served by that walk,
    which a plain request recorded over it does not narrow."""
    state = await _read_state(src)
    detail = domain.json_object(state.get("detail", ""))
    change = _asked(full=True) if full else _person_request(detail, full=False, retry=retry)
    if change is not None:
        await _update_state(src, state, change)
    return await start_soon(src, state), detail


async def start_soon(src: KnowledgeSource, state: dict[str, str]) -> str:
    """Mark the sync request recorded for `src` for the request worker, which starts its
    turn within a minute, and answer the earliest time that turn starts, ISO UTC. The
    caller holds `sources_lease` and passes the sync state it read under it. A marker
    that already reads pending is left as it is. No marker and '' for a request the
    sync worker's next pass serves instead: a source that is not shown to every reader
    of its namespace, one whose last turn did not end ok (a failing source gets no more
    turns than polling gives it), an inactive namespace, and a namespace an erasure
    will still run on. A paused source's request waits in its sync state for the first
    pass after its resume, with no marker."""
    detail = domain.json_object(state.get("detail", ""))
    if not domain.served(src) or src.paused or str(detail.get("status") or "ok") != "ok":
        return ""
    with sequential_reads():
        if await store.inactive_namespaces([(src.org, src.namespace)]):
            return ""
        if await erasure_open(src.org, src.namespace):
            return ""
        marked = await request_markers.read(src.org, src.namespace, src.name)
    if not marked:
        await request_markers.write(src.org, src.namespace, src.name, pending=True)
    now = utc_now()
    gap_s = settings.knowledge_source_sync_request_gap_seconds
    # `sync_now` alone reads the answer, and its request is never held: the gap only.
    not_before = domain.prompt_not_before(detail, gap_s=gap_s, hold_s=0.0)
    return max(now, not_before or now).isoformat(timespec="seconds")


async def erasure_open(org: str, namespace: str) -> bool:
    """Whether an erasure of the namespace will still run. No request marker is written
    or cleared meanwhile: the erasure purges the table once, and a row written after
    that would outlast it."""
    try:
        await _require_no_erasure(org, namespace)
    except ErasureRunningError:
        return True
    return False


async def _request_assigned_sync(
    input: KnowledgeSourceSyncNowInput, src: KnowledgeSource
) -> KnowledgeSourceSyncNowOutput:
    """Record a sync request for a source assigned to a worker subject, from any writer
    of the namespace: the worker's next claim starts the turn. One request waits at a
    time, so a turn that started with it can tell it from a later one. A paused source
    takes none and refuses by name (SOURCE_PAUSED).
    With `accept_absent`, from the subject that assigned the source or the deployment's
    operator alone, the request is a full one that accepts the retirement a turn held.
    It is always written, with a stamp of its own in place of a request that waits: a
    turn already running started before that stamp, so only a turn claimed after the
    acceptance retires under it, and it ends with that turn (`schedule.ended`).
    A full request over a plain one that waits asks for more, as an update's does
    (`request_full_turn`): it replaces that request, or waits beside it while a turn that
    started with it runs, so a plain request never answers a full one."""
    async with sources_lease(input.org, input.namespace):
        fresh = await fresh_under_lease(src, "knowledge.source.sync_now")
        if input.accept_absent:
            _require_registrant_or_operator(fresh, "accepts its held retirement")
        try:
            config, _items = decode_assigned_source(fresh)
        except AssignedSourceRefused:
            _require_native(fresh)
            raise
        if config.paused:
            raise _paused(src)
        state = await _read_state(fresh)
        waiting = domain.json_object(state.get("detail", ""))
        # A turn compares the stamp with when its lease was taken.
        stamp = _request_stamp()
        if input.accept_absent:
            # The acceptance is stored as the stamp of its own request, so it is read
            # with that request alone. A full request kept beside the one that waited
            # (`full_again`) is answered by this one.
            asked = {"requested_at": stamp, "full": True, "accept_absent": stamp}
            await _update_state(fresh, state, {**asked, "full_again": False})
        elif not waiting.get("requested_at"):
            await _update_state(fresh, state, {"requested_at": stamp, "full": bool(input.full)})
        elif input.full and waiting.get("full") is not True:
            await request_full_turn(fresh, state=state)
    return KnowledgeSourceSyncNowOutput(name=src.name, enabled=True, starts_after="", copies="kept")


_QUALIFY_NOT_APPLICABLE = (
    "only a source assigned to a worker runs a qualification turn; a native kind is "
    "qualified by its release's conformance run; read its words with "
    "knowledge.source.inspect"
)


async def _request_qualification(
    input: KnowledgeSourceSyncNowInput, src: KnowledgeSource
) -> KnowledgeSourceSyncNowOutput:
    """Record a namespace admin's request that the worker's next turn of `src`, a source
    assigned to a worker subject, qualify its spec (`schedule.QUALIFY_REQUESTED_KEY`): it
    waits until a turn claimed after it reports on the assigned digest. A plain sync
    request is recorded beside it when none waits, and a turn that ends with the one that
    waits records another (`schedule.ended`), so the worker's next claim starts that
    turn. It clears the count of probed turns that sent no report
    (`conformance.UNREPORTED_KEY`), so the turns it asks name the access probe again, as
    many as that count allows. A resend records the qualification again. With a
    `profile_digest` other than the assigned one it records instead the revision of the
    spec to qualify, in place of any asked for before (`conformance.revision_request`),
    which a turn of a worker that holds both digests qualifies, before a request for the
    assigned spec made earlier (`conformance.revision_due`). Refused for anyone but a
    namespace admin, for any other source, which no qualification turn reaches, beside
    `full` or `accept_absent`, and for a paused source, which no turn reaches."""
    await require_source_admin(
        input.org, input.namespace, "a namespace administrator asks for a qualification"
    )
    if not domain.is_assigned(src):
        raise BadConfigError(_QUALIFY_NOT_APPLICABLE, reason="qualify_not_applicable")
    if input.full or input.accept_absent:
        raise BadConfigError(
            "qualify goes alone: ask for a full sync pass in a request of its own",
            reason="qualify_alone",
        )
    async with sources_lease(input.org, input.namespace):
        fresh = await fresh_under_lease(src, "knowledge.source.sync_now")
        try:
            config, _items = decode_assigned_source(fresh)
        except AssignedSourceRefused:
            raise BadConfigError(_QUALIFY_NOT_APPLICABLE, reason="qualify_not_applicable") from None
        if config.paused:
            raise _paused(fresh)
        state = await _read_state(fresh)
        stamp = _request_stamp()
        asked: dict[str, Any]
        dropped: tuple[str, ...] = ()
        if input.profile_digest in ("", config.profile_digest):
            asked = {schedule.QUALIFY_REQUESTED_KEY: stamp}
            dropped = (conformance.UNREPORTED_KEY,)
        else:
            asked = conformance.revision_request(input.profile_digest, stamp)
        if not domain.json_object(state.get("detail", "")).get("requested_at"):
            asked |= {"requested_at": stamp, "full": False}
        await _update_state(fresh, state, asked, dropped=dropped)
    return KnowledgeSourceSyncNowOutput(name=src.name, enabled=True, starts_after="", copies="kept")


def _paused(src: KnowledgeSource) -> SourcePausedError:
    return SourcePausedError(
        f"source {src.name!r} is paused; resume it with knowledge.source.update "
        "(paused: false), then ask again"
    )


def _refreshable(src: KnowledgeSource) -> None:
    """Refuse a refresh of a source worker's registration that stores nothing (`live`,
    BAD_CONFIG) or is paused (SOURCE_PAUSED)."""
    config, _selection = _registered(src)
    if config.mode == "live":
        raise BadConfigError("a live source stores nothing to refresh")
    if config.paused:
        raise _paused(src)


async def _request_worker_refresh(src: KnowledgeSource) -> KnowledgeSourceSyncNowOutput:
    """Record a refresh request for a source worker's registration, from its owner or a
    namespace administrator, as its removal: the source's next turn in the sync worker's
    pass reads every selected resource once (`source_sync_worker`). One request waits at
    a time, and it waits for the source's turn in the pass. A registration has no
    listing, so no request is a full one."""
    from server.knowledge.app.connected_sources import require_operator

    await require_operator(src)
    await _require_source_namespace(src.org, src.namespace)
    _refreshable(src)
    async with sources_lease(src.org, src.namespace):
        fresh = await fresh_under_lease(src, "knowledge.source.sync_now")
        await require_operator(fresh)
        _refreshable(fresh)
        state = await _read_state(fresh)
        if not domain.json_object(state.get("detail", "")).get("requested_at"):
            await _update_state(fresh, state, {"requested_at": _request_stamp(), "full": False})
    return KnowledgeSourceSyncNowOutput(
        name=src.name,
        enabled=bool(
            settings.knowledge_source_sync_enabled
            and settings.knowledge_source_worker_copies_enabled
        ),
        starts_after="",
        copies="kept",
    )


async def current_native_source(src: KnowledgeSource) -> KnowledgeSource | None:
    """Read the active native registration before writing for a source read earlier."""
    fresh = await store.get_source(src.org, src.namespace, src.name)
    if fresh is None or fresh.source_id != src.source_id or domain.is_worker_source(fresh):
        return None
    return fresh


async def request_full_sync(src: KnowledgeSource) -> None:
    """Record a full sync request for `src`, as `sync_now(full=true)` does, unless one
    is already waiting: `loom knowledge sync --full` run again while a turn has not
    finished the request goes on with it rather than starting over. A retry request
    waiting is replaced, since it resets only its classes, and one waiting on a source
    whose upstream API is turned off is stamped again (`_person_request`). A recording
    walk by scope takes the requests made before it began: one made while it runs is
    recorded and waits for the next walk, which starts where the running one ends. It
    records nothing when the source is gone, replaced or a worker source. Like every
    person's request it clears the hold an empty turn left: a plain `sync_now` over a
    waiting full request writes no state, so it could not clear the hold itself."""
    async with sources_lease(src.org, src.namespace):
        with sequential_reads():
            fresh = await current_native_source(src)
        if fresh is None:
            return
        state = await _read_state(fresh)
        change = _person_request(domain.json_object(state.get("detail", "")), full=True)
        if change is not None:
            await _update_state(fresh, state, change)


async def save_sync_detail(src: KnowledgeSource, changes: dict[str, Any]) -> bool:
    """Merge `changes` into the source's sync state now (`edit_sync_detail`). False,
    writing nothing, when the source is gone, replaced or a worker source; a failed write
    raises."""

    def merge(detail: dict[str, Any]) -> bool:
        detail.update(changes)
        return True

    return await edit_sync_detail(src, merge)


async def edit_sync_detail(src: KnowledgeSource, edit: Callable[[dict[str, Any]], bool]) -> bool:
    """Apply `edit` to the source's sync state detail, re-read under the sources lease as
    every write of it, keeping its stamp and every other key, and write it when `edit`
    returns True. False when nothing was written: the source is gone, replaced or a
    worker source, or `edit` declined. A failed write raises."""
    async with sources_lease(src.org, src.namespace):
        with sequential_reads():
            fresh = await current_native_source(src)
        if fresh is None:
            return False
        state = await _read_state(fresh)
        detail = domain.json_object(state.get("detail", ""))
        if not edit(detail):
            return False
        await _write_detail(fresh, state, detail)
    return True


async def request_full_turn(src: KnowledgeSource, *, state: dict[str, str] | None = None) -> None:
    """Record a full sync request for `src`, read under the sources lease the caller
    holds, on its sync state `state` when the caller read it under that lease.
    An assigned source's is a new request, stamped now: a turn already running
    listed under the state it claimed with, so only a turn claimed after this stamp
    answers it. A waiting request the running turn started with keeps its stamp, by
    which that turn's commits know the request, and with it whether the turn is full,
    as their own (`schedule.own_request`); the new request is kept beside it as
    `full_again`, and the turn's end makes it the waiting one (`schedule.ended`).
    Any other source keeps a plain full request that already waits; a retry request
    waiting is replaced, since it resets only its classes (`request_over`)."""
    if state is None:
        state = await _read_state(src)
    if not domain.is_assigned(src):
        change = request_over(domain.json_object(state.get("detail", "")), full=True)
        if change is not None:
            await _update_state(src, state, change)
        return
    detail = domain.json_object(state.get("detail", ""))
    # A lease row that cannot be read fails the call before anything is written.
    turn = await store.turn_holder(domain.turn_lease_name(src.org, src.namespace, src.name))
    if (
        turn is not None
        and not turn.stale
        and schedule.own_request(schedule.turn_state(detail), turn.acquired_at)
    ):
        detail["full_again"] = True
    else:
        # A turn claimed after this stamp lists after every request made so far. An
        # acceptance that waits with the request it replaces stays with this one.
        accepted = schedule.turn_state(detail).request_accept_absent
        detail.pop("full_again", None)
        detail.update(requested_at=_request_stamp(), full=True)
        if accepted:
            detail["accept_absent"] = detail["requested_at"]
    await _write_detail(src, state, detail)


async def _read_state(src: KnowledgeSource) -> dict[str, str]:
    """The source's stored sync state, {} when it has none, with its maps: every caller
    writes it back."""
    with sequential_reads():
        states = await store.read_states(
            src.org, src.namespace, {src.name: src.source_id}, maps=True
        )
    return states.get(src.name) or {}


async def _update_state(
    src: KnowledgeSource,
    state: dict[str, str],
    changes: dict[str, Any],
    *,
    dropped: Iterable[str] = (),
) -> None:
    """Merge `changes` into the sync state `state` read under the lease, without the keys
    `dropped`, keeping its stamp."""
    detail = domain.json_object(state.get("detail", ""))
    for key in dropped:
        detail.pop(key, None)
    detail.update(changes)
    for key in dropped:
        detail.pop(key, None)
    await _write_detail(src, state, detail)


async def _write_detail(
    src: KnowledgeSource, state: dict[str, str], detail: dict[str, Any]
) -> None:
    """Write `detail`, decoded from the sync state `state` read under the lease and
    changed, back over that state, keeping its stamp."""
    await store.write_state(
        src.org,
        src.namespace,
        src.name,
        source_id=src.source_id,
        state_value=state.get("state_value", ""),
        detail=detail,
    )


async def deactivate_namespace_sources(org: str, namespace: str) -> list[str]:
    """Retire every active source of a namespace that is going away (its repository
    removed, the namespace deleted or erased): an inactive row with the credential
    cleared, so nothing reads or opens it again. A worker source goes inactive with its
    config and items unchanged and its credentials cleared (and a crawl row's selected
    addresses, approval and registrant); a mirrored one, worker sources included, and one
    assigned to a worker subject have their copies queued for retirement, and a source's
    exclusion list and extractor audits go with it. The caller holds `sources_lease`. The
    names retired."""
    with sequential_reads():
        found = await store.list_sources(org, namespace)
    from server.knowledge.app.source_push import retire

    for src in found:
        owns_copies = src.access == domain.MIRRORED_ACCESS or domain.is_assigned(src)
        queued = await _queue_removal(src) if owns_copies else None
        await retire(src)
        await _write_removed(domain.retired(src, queued is not None or src.pending_delete), queued)
        await _drop_exclusions(src)
    await _drop_audits(org, namespace, found)
    # Once for every source: the orphan rows' ids are cancelled by governance's next pass.
    await _drop_governance(org, namespace, found)
    return sorted(src.name for src in found)


async def retire_owner_inactive(src: KnowledgeSource) -> None:
    """Retire a source whose owner's authority is gone for good, as a removal does, its
    state reading `owner_inactive`. The caller holds `sources_lease` and read `src` under it."""
    queued = await _queue_removal(src)
    from server.knowledge.app.source_push import retire

    await retire(src)
    await _write_removed(domain.retired(src, queued is not None or src.pending_delete), queued)
    await _drop_audits(src.org, src.namespace, [src])
    await store.write_state(
        src.org,
        src.namespace,
        src.name,
        source_id=src.source_id,
        state_value="",
        detail={"status": "owner_inactive"},
    )


async def _retirement_entry(
    src: KnowledgeSource, *, reason: str = REMOVED, queued_at: str = ""
) -> Retirement | None:
    """The entry that queues the retirement of `src`'s copies, filed under its home: the
    namespace itself for an assigned source (`mirrors.assigned_home`), its mirror for any
    other; None when the namespace has no mirror. Never creates one. `reason`: why the
    copies go (`store.source_retirements`); `queued_at`: its time, now when not given."""
    from server.knowledge.app.mirrors import assigned_home, live_mirror

    home = (
        await assigned_home(src)
        if domain.is_assigned(src)
        else await live_mirror(src.org, src.namespace)
    )
    if not home:
        return None  # inactivation fences the first mirror's creation under this lease
    return Retirement(
        src.org,
        src.namespace,
        src.name,
        src.source_id,
        src.kind,
        home,
        reason=reason,
        queued_at=queued_at or _now_iso(),
    )


async def _queue_retirement(src: KnowledgeSource, *, reason: str = REMOVED) -> bool:
    """Called under the sources lease, before inactivation: queue the retirement of
    `src`'s copies (`_retirement_entry`). Whether an entry was queued."""
    from server.knowledge.store.source_retirements import write

    item = await _retirement_entry(src, reason=reason)
    if item is None:
        return False
    await write(item, pending=True)
    return True


async def _queue_removal(src: KnowledgeSource, *, queued_at: str = "") -> Retirement | None:
    """The entry a removal of `src` queues for its copies (`_retirement_entry`, at
    `queued_at`), None when it queues none. The caller must then write the source's
    inactive row with `_write_removed`, never `store.insert_source`: on ClickHouse the
    entry is written here, before that row, but under the Postgres authority nothing is
    written here, and `_write_removed` writes the entry and the row in one transaction, so
    the removal and its entry commit together."""
    from server.knowledge.store.source_retirements import write

    item = await _retirement_entry(src, queued_at=queued_at)
    if item is not None and not pg.enabled():
        await write(item, pending=True)
    return item


async def _write_removed(row: KnowledgeSource, queued: Retirement | None) -> None:
    """The inactive row of a removed source, after `_queue_removal` gave `queued`. Under
    the Postgres authority the entry is written here, with the row in one transaction,
    since `_queue_removal` wrote nothing there."""
    if queued is not None and pg.enabled():
        await store.insert_retired(row, queued)
    else:
        await store.insert_source(row)


async def _retirement_pending(src: KnowledgeSource) -> bool:
    """Whether an assigned source's copies are still queued for retirement, in the
    namespace or in its mirror, whatever its access now: an entry is filed under the home
    it retires (`_retirement_entry`), and a switch of the source's access leaves its
    entry at the previous home. The mirror's name, then each home's entry, each read in
    that home's own key range."""
    from server.knowledge.app.mirrors import live_mirror
    from server.knowledge.store.source_retirements import Retirement, pending

    homes = [src.namespace]
    if mirror := await live_mirror(src.org, src.namespace):
        homes.append(mirror)
    for home in homes:
        if await pending(
            Retirement(src.org, src.namespace, src.name, src.source_id, src.kind, home)
        ):
            return True
    return False


async def retire_sources_of(org: str, namespaces: list[str], *, wait_s: float) -> int:
    """Retire the sources of `namespaces` (an erasure's), and on ClickHouse each inactive
    row that still holds a reads_as mapping (`store.retire_mapped`), and wait for every
    sync turn of theirs still running; every lease wait (an add's, the retirement's, each
    sync turn's) shares one `wait_s` deadline. A source add while the saga runs is refused
    (`ERASURE_RUNNING`) under the namespace's lease, so once no add holds that lease, one
    sequential read finds every source an add wrote."""
    deadline = time.monotonic() + wait_s
    with sequential_reads():
        for namespace in sorted(set(namespaces)):
            await _wait_until_free(
                _sources_lease_name(org, namespace),
                deadline,
                f"a change to the document sources of {namespace!r} is running; retry",
            )
        found = await store.sources_in(org, namespaces)
    waits = set(found)
    retired = 0
    for namespace in sorted({ns for ns, _ in found}):
        async with sources_lease(org, namespace, wait_s=max(0.0, deadline - time.monotonic())):
            names = await deactivate_namespace_sources(org, namespace)
            if not pg.enabled():
                # The Postgres leg's own statement clears these (`pg_knowledge_sources.retire`).
                retired += await store.retire_mapped(org, [namespace])
        retired += len(names)
        waits.update((namespace, name) for name in names)
    # Wait out turns that read their source before the retirement: inactive names too,
    # since a retried step finds none active.
    for namespace, name in sorted(waits):
        await _wait_until_free(
            domain.turn_lease_name(org, namespace, name),
            deadline,
            f"a sync turn of {name!r} in {namespace!r} is running; retry",
        )
    # The retention controls, changes, kept items, exclusion rules and cards of every
    # source of the namespaces, once no turn or governance visit (both under the turn
    # lease) can write them again.
    await controls_store.delete_namespaces(org, namespaces)
    await rules_store.delete_namespaces(org, namespaces)
    await catalog_store.delete_namespaces(org, namespaces)
    await unread_store.delete_namespaces(org, namespaces)
    return retired


async def retire_frozen_sources(org: str, namespaces: list[str]) -> int:
    """Under the Postgres authority, the namespace erasure's ClickHouse leg, once
    `retire_sources_of` has retired the Postgres rows: the registry rows the first boot
    copied and left in ClickHouse retired (`store.retire_frozen`), then the retention
    controls, changes, kept items, exclusion rules and cards of the namespaces' sources,
    which a ClickHouse restore would bring back. How many rows were retired."""
    retired = await store.retire_frozen(org, namespaces)
    await controls_store.delete_namespaces(org, namespaces)
    await rules_store.delete_namespaces(org, namespaces)
    await catalog_store.delete_namespaces(org, namespaces)
    await unread_store.delete_namespaces(org, namespaces)
    return retired


async def _wait_until_free(lease_name: str, deadline: float, busy: str) -> None:
    """Return once no live holder keeps `lease_name`; past `deadline`, OVERLOADED."""
    while await leases.has_live_holder(lease_name):
        if time.monotonic() >= deadline:
            raise OverloadedError(busy)
        await asyncio.sleep(0.5)


def _card_audit(input: KnowledgeSourceAddInput | KnowledgeSourceUpdateInput) -> dict[str, Any]:
    """The card fields a call sent and the grade it set; the texts are on the card."""
    card = catalog_admin.card_fields_sent(input)
    if not card:
        return {}
    sent: dict[str, Any] = {"card": sorted(card)}
    if "authority" in card:
        sent["authority"] = card["authority"]
    if "archived_on" in card:
        sent["archived_on"] = str(card["archived_on"])  # '' clears it
    if "preferred_sources" in card:
        sent["preferred_sources"] = list(card["preferred_sources"])
    return sent | contract_admin.audited(card)


def _screening_audit(input: KnowledgeSourceUpdateInput) -> dict[str, Any]:
    """The secret policy a call set and how many allow patterns and excluded authors, and
    its bot thread switch with how many channels and authors the stored rule keeps, never
    the patterns or the ids: an identifier a pattern names may be one the source's
    documents hold, and an author id names a person."""
    out: dict[str, Any] = {}
    if input.secret_policy is not None:
        out["secret_policy"] = input.secret_policy
    if input.secret_allow_patterns is not None:
        out["secret_allow_pattern_count"] = len(input.secret_allow_patterns)
    if input.exclude_authors is not None:
        out["exclude_author_count"] = len(input.exclude_authors)
    if input.bot_threads is not None:
        rule = _bot_threads(input.bot_threads)  # the stored rule, repeats dropped
        out["bot_threads_exclude"] = rule.exclude
        out["bot_threads_keep_channel_count"] = len(rule.keep_channels)
        out["bot_threads_keep_author_count"] = len(rule.keep_authors)
    return out


def _reads_as_audit(mapping: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """A stored `reads_as` mapping as its audit row records it: each label with how many
    principals it maps, and a hash of the whole that tells two mappings apart; never a
    principal, since the audit log outlives the people the principals name."""
    canonical = json.dumps(mapping, sort_keys=True, separators=(",", ":"))
    return {
        "reads_as": {label: len(named) for label, named in mapping.items()},
        "reads_as_sha256": sha256_text(canonical),
    }


def _option_audit(input: KnowledgeSourceAddInput | KnowledgeSourceUpdateInput) -> dict[str, Any]:
    """The declared rate and the discovery switch a call sent, as stored: a limit and a
    flag, never content."""
    budget = _sent_rate_budget(input.rate_budget)
    found: dict[str, Any] = {} if budget is None else {"rate_budget": budget}
    if input.discover_org_wide is not None:
        found["discover_org_wide"] = input.discover_org_wide
    return found


def _override_audit() -> dict[str, Any]:
    """The tier override the call granted (`environment_tier.override_audit`: its reason
    as a digest, never the text); {} for none."""
    granted = request_work.audit_notes().get("tier_override")
    return {} if granted is None else {"tier_override": granted}


def _update_tier_audit(input: KnowledgeSourceUpdateInput, response: Any) -> dict[str, Any]:
    """An update's tier change: the stored tier before and after, the check it left and
    the override it granted; {} for an update of anything else."""
    if input.tier is None and input.tier_override_reason is None:
        return {}
    notes = request_work.audit_notes()
    return {
        "tier": {"before": notes.get("tier_before"), "after": notes.get("tier_after")},
        "tier_check": (response.get("tier_check") or {}).get("state"),
        **_override_audit(),
    }


def source_add_audit_subject(input: KnowledgeSourceAddInput, response: Any) -> dict[str, Any]:
    """What an add's audit row records: the source as stored, never the
    credential. `loom.audit_log` outlives the source and must hold no secret."""
    tier = {**({} if input.tier is None else {"tier": input.tier}), **_override_audit()}
    if input.credential_mode == "crawl":
        return {
            "org": input.org,
            "namespace": input.namespace,
            "name": response["name"],
            "kind": response["kind"],
            "credential_mode": "crawl",
            "dry_run": input.dry_run,
            "delegation": response["crawl_proof"],
            **_option_audit(input),
            **tier,
        }
    if input.credential_mode == "connected":
        return {
            "org": input.org,
            "namespace": input.namespace,
            "name": response["name"],
            "kind": response["kind"],
            "credential_mode": "connected",
            "dry_run": input.dry_run,
            **_option_audit(input),
            **tier,
        }
    subject = {
        "org": input.org,
        "namespace": input.namespace,
        "name": response["name"],
        "kind": response["kind"],
        "items": response["items"],
        "include": response["include"],
        "config": response["config"],
        # As stored: the add passed `_mined_on_add`'s check.
        "mine_decisions": _mined_on_add(input, response["kind"], sent_options(input.kind_options)),
        "dry_run": input.dry_run,
        **_card_audit(input),
        **_option_audit(input),
        **tier,
    }
    if input.retention is not None:
        subject["retention"] = {
            "retention_days": input.retention.retention_days,
            "retention_scope": input.retention.retention_scope,
        }
    if input.rules:
        subject["rules"] = [{"kind": r.kind} for r in input.rules]
    if options := sent_options(input.kind_options):
        subject["kind_options"] = options
    if response["kind"] == "recording":
        subject["recording_links"] = input.recording_links
        # The people a scope reads by count and digest, never an id or an email; and the
        # attestation by the hash of the notice it was given for.
        subject["config"] = recording_scope.audit_config(response["config"])
        if response["notice"]:
            subject["participants_notified"] = bool(
                (input.config or {}).get("participants_notified")
            )
            subject["notice_sha256"] = source_notices.notice_sha256(response["notice"])
    if response["kind"] == "slack":
        # The attestation, and which notice it was given for: the server's text for these
        # options, by its hash. Never the text or a person's name.
        subject["members_notified"] = input.members_notified
        subject["backfill_days"] = response["backfill_days"]
        # A dry run's notice is '' when the namespace title was not read: no hash then,
        # so a recorded one always names a text the caller was shown.
        if response["notice"]:
            subject["notice_sha256"] = sha256_text(response["notice"])
        if input.kind_options is not None and input.kind_options.audience_attested:
            # Which statement the person attested, by its hash; the row's time is when.
            subject["audience_attestation"] = {"sha256": sha256_text(AUDIENCE_ATTESTATION)}
    if (
        response["kind"] == "linear"
        and input.kind_options is not None
        and input.kind_options.private_teams_attested
    ):
        # Which statement the person attested, by its hash; the row's time is when.
        sha = sha256_text(linear_kind.PRIVATE_TEAMS_ATTESTATION)
        subject["private_teams_attestation"] = {"sha256": sha}
    subject |= _attestation_audit(input.kind_options, response)
    return subject


def source_update_audit_subject(input: KnowledgeSourceUpdateInput, response: Any) -> dict[str, Any]:
    """Which source changed and the items added and removed, never the credential."""
    if input.derivation is not None:  # sent alone (`_require_derivation_alone`)
        return {
            "org": input.org,
            "namespace": input.namespace,
            "name": response["name"],
            "derivation": input.derivation,
        }
    if response.get("crawl_proof") is not None:
        return {
            "org": input.org,
            "namespace": input.namespace,
            "name": response["name"],
            "delegation": response["crawl_proof"],
            "items_added": len(response.get("added") or []),
            "items_removed": len(response.get("removed") or []),
        }
    if card := _card_audit(input):
        return {"org": input.org, "namespace": input.namespace, "name": response["name"], **card}
    if policy := _screening_audit(input):
        return {"org": input.org, "namespace": input.namespace, "name": response["name"], **policy}
    if (mapping := response.get("reads_as")) is not None:
        return {
            "org": input.org,
            "namespace": input.namespace,
            "name": response["name"],
            **_reads_as_audit(mapping),
            "dry_run": input.dry_run,
        }
    # `paused`, `discover_org_wide` and a tier are flags, a tier override's reason a
    # digest, and a declared rate and a recheck age limits, not content: a marked
    # request's row names them too.
    paused: dict[str, Any] = {} if input.paused is None else {"paused": input.paused}
    paused |= _option_audit(input) | _update_tier_audit(input, response)
    if input.unfurl is not None:  # how many hosts, never which or the key patterns
        paused["unfurl_hosts"] = len(input.unfurl.hosts)
    if input.recheck_after_s is not None:
        paused["recheck_after_s"] = input.recheck_after_s
    if request_work.mirror_marked():
        return {"org": input.org, "namespace": input.namespace, "name": response["name"], **paused}
    attested: dict[str, Any] = {}
    if input.members_notified is not None:
        attested["members_notified"] = input.members_notified
        if input.members_notified:
            attested["notice_sha256"] = sha256_text(response["notice"])
    if input.config is not None:
        attested["config"] = recording_scope.audit_config(response["config"])
        if response.get("notice"):
            attested["participants_notified"] = True
            attested["notice_sha256"] = source_notices.notice_sha256(response["notice"])
    if input.read_again:
        attested["read_again"] = domain.channel_ids(input.read_again)  # as the update applied them
    if confirmed := response.get("confirmed"):
        # The channels a person confirmed the notice of: ids only, never a name.
        attested["confirmed_channels"] = confirmed
    if proposed := response.get("proposed_channels"):
        # The ones of them a propose item offered, read once a person adds the app.
        attested["proposed_channels"] = proposed
    if input.backfill_days is not None:
        attested["backfill_days"] = response.get("backfill_days")  # the window in force after it
    if (optout := response.get("optout_reaction")) is not None:
        # The reaction the call stored, '' when cleared; none when it changed nothing. An
        # emoji name, never a person.
        attested["optout_reaction"] = optout
    options = sent_options(input.kind_options)  # the options the call set, with their values
    return {
        "org": input.org,
        "namespace": input.namespace,
        "name": response["name"],
        "added": response["added"],
        "removed": response["removed"],
        "include": response["include"] if input.include is not None else None,
        "mine_decisions": input.mine_decisions,
        **({} if input.recording_links is None else {"recording_links": input.recording_links}),
        **({"kind_options": options} if options else {}),
        **_attestation_audit(input.kind_options, response),
        **{k: v for k in ("boards_added", "boards_removed") if (v := response.get(k))},
        **paused,
        **attested,
    }


def source_remove_audit_subject(input: KnowledgeSourceRemoveInput, response: Any) -> dict[str, Any]:
    """Which source was removed and, for a removal with its documents, why, the requester
    sent (`audit_requester`: a principal, or an email address's keyed hash), what is left
    and the change that records it, which holds the requester in full. A mirrored source's
    count is withheld."""
    subject: dict[str, Any] = {
        "org": input.org,
        "namespace": input.namespace,
        "name": response["name"],
        "delete_documents": input.delete_documents,
    }
    if not input.delete_documents:
        return subject
    withheld = bool(response.get("documents_withheld"))
    return subject | {
        "reason": input.reason or "privacy",
        **audit_requester(input.org, input.namespace, input.requester),
        "documents_pending": None if withheld else response.get("documents_pending", 0),
        "documents_on_hold": response.get("documents_on_hold", 0),
        "change_id": response.get("change_id", ""),
    }


def source_rotate_audit_subject(input: KnowledgeSourceRotateInput, response: Any) -> dict[str, Any]:
    """Which source's credential was replaced, never the credential."""
    subject = {"org": input.org, "namespace": input.namespace, "name": response["name"]}
    if response.get("crawl_proof") is not None:
        subject["delegation"] = response["crawl_proof"]
    return subject


__all__ = [
    "credential_of",
    "deactivate_namespace_sources",
    "document_address",
    "document_addresses_in",
    "failing_sources",
    "mark_removal_done",
    "notice_waiting_sources",
    "retire_sources_of",
    "request_full_sync",
    "save_sync_detail",
    "sync_detail",
    "assigned_interval",
    "erasure_open",
    "slack_team_ids",
    "options_shown",
    "sent_options",
    "sources_lease",
    "start_soon",
    "mirror_figures_shown",
    "sync_blocks_shown",
    "handle_knowledge_source_add",
    "handle_knowledge_source_check",
    "handle_knowledge_source_inspect",
    "handle_knowledge_source_list",
    "handle_knowledge_source_parse_links",
    "handle_knowledge_source_remove",
    "handle_knowledge_source_rotate",
    "handle_knowledge_source_sync_now",
    "handle_knowledge_source_update",
    "source_add_audit_subject",
    "source_remove_audit_subject",
    "source_rotate_audit_subject",
    "source_update_audit_subject",
]
