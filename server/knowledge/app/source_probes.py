"""The probe of a document source: an authenticated check and listing with the
credential, before anything is stored (add, update, rotate), on request (check), or on
the probe schedule for a failing source (`scheduled_probes`). A request's probe is
bounded as a whole by LOOM_KNOWLEDGE_SOURCE_PROBE_TIMEOUT_S, a scheduled one by
LOOM_SOURCE_PROBE_TIMEOUT_S.

Each kind has one probe function, over the items its caller checks (`sample` picks
them). It answers a `Probe` or raises `SourceUnreachable` / `CredentialRefused`; the
credential is held only for the call. A tracker project named by its short id is
resolved to its UUID first (`resolve`). A slack probe reads no message: it checks the
token's scopes and each channel's state, which it answers rather than raising. A github
probe refuses an installation that could write, and answers which repositories are
private, which a person attests before they are read.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import itertools
import math
import time
from collections.abc import Awaitable, Callable, Collection, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

from server.clients import upstream_draw
from server.clients._checked_access import CheckedAccess, Credential
from server.core.errors import BadConfigError, cut_text
from server.knowledge.api.models_sources import CHECK_DETAIL_MAX
from server.knowledge.domain import failures, recording_scope
from server.knowledge.domain import slack as slack_domain
from server.knowledge.domain.kinds import github
from server.knowledge.domain.kinds.notion import reads_workspace
from server.knowledge.domain.sources import (
    SAMPLE_ITEMS,
    include_in,
    include_media_prefixes,
    include_mime_types,
    item_ids,
    probed_items,
    reads_mime,
)
from server.settings import settings

if TYPE_CHECKING:
    from server.clients.github_feed import Application
    from server.clients.github_issues import Installation, InstalledRepo, IssuePage
    from server.clients.recording import Listing

# Titles a probe returns, at most.
SAMPLE_TITLES = 5
# Concurrent item checks of one probe: a slack probe's conversations.info calls, a github
# probe's lookups of repositories; and user lookups of a recording probe.
_PROBE_AT_ONCE = 8  # not a setting: a bound on one probe's requests at once
# The users a recording probe looks up, the first named.
PROBE_USERS = 20  # not a setting: three rounds of lookups within the probe's time bound
# The people of a recording scope the probe hands to the transcription projection
# (`Probe.scope_users`), which lists each but the first.
PROJECTION_USERS = 20  # not a setting: the projection's listings within the probe's bound
# The documents a probe counts, at most.
PROBE_DOCUMENTS = 1000  # not a setting: the probe's listing bound
# The pages of a GitHub installation's list of repositories one probe reads, each after the
# one before at the documented rate; the repositories they do not name are looked up
# together instead.
_PROBE_REPOSITORY_PAGES = 3  # not a setting: a bound on one probe's requests in a row
# A github probe's config key: the private repositories a person attested, GitHub's ids a
# stored attestation covers, or True where the call attests every one it holds. Its
# sample is read from the first repository that is public or attested, as a turn reads
# them, so it shows no title of a private repository no attestation covers.
GITHUB_ATTESTED = "attested"
# A github probe's config key: whether the installation's organization projects read is
# needed beyond the items the probe reads, for the source's board rules or for boards on
# items the probe does not read.
GITHUB_PROJECTS_READ = "projects_read"
# The optional scopes a slack token needs to name members and match them by email.
_PARTICIPANT_SCOPES = ("users:read", "users:read.email")


# The steps of a github probe's checklist, each named once and in the order they run;
# the source's mode is the last, added by the op that knows the source.
CheckName = Literal[
    "credential", "permissions", "repositories", "private_repositories", "issues", "mode"
]
# Repositories one checklist line names, then how many more.
_LINE_NAMES = 5  # not a setting: a line stays short enough to read


@dataclass(frozen=True, slots=True)
class CheckLine:
    """One line of a probe's checklist: a step, how it ended, and what it found, in plain
    text that names no key, token or issue text."""

    name: CheckName
    outcome: Literal["passed", "refused", "attention"]
    detail: str = ""

    def as_dict(self) -> dict[str, str]:
        return {"name": self.name, "outcome": self.outcome, "detail": self.detail}


@dataclass(frozen=True)
class Probe:
    # Documents the source lists now: the first page, 1000 at most, of the folders, of
    # each shared drive and of each filter, and each file item (gdrive); at most 1000
    # (recording); each project's first page (linear); the listed pages and the first
    # 100 pages of each of up to three databases, or the first 100 pages shared with the
    # integration for a workspace item (notion).
    documents: int
    # Up to five of their titles, most recently changed first.
    sample: list[str] = field(default_factory=list)
    # True when more match than were listed, so `documents` is a lower bound.
    more: bool = False
    # The items checked, as the store named them: a recursive `folder` item that is a
    # shared drive's root comes back as a `shared_drive` one. [] from a kind without items.
    items: list[dict[str, Any]] = field(default_factory=list)
    # The file items checked whose kind the source's `include` does not name, by id,
    # with the store's type of each.
    foreign: dict[str, str] = field(default_factory=dict)
    # The file items checked that are in the trash.
    trashed: list[str] = field(default_factory=list)
    # What the credential says of the source's own config (slack: the workspace's
    # `team_id`).
    found_config: dict[str, Any] = field(default_factory=dict)
    # Slack: each channel checked, by id, with the name and the status Slack answered.
    names: dict[str, str] = field(default_factory=dict)
    statuses: dict[str, str] = field(default_factory=dict)
    # Slack: the app's bot user, as `/invite @<bot_name>` names it.
    bot_name: str = ""
    # Slack: `available` when the token reads members' names and emails, else
    # `unavailable` with the first scope of the two it lacks. Recording: `available` when
    # the token reads past meetings' participants, else `unavailable` with the scope.
    participants: Literal["", "available", "unavailable"] = ""
    missing_scope: str = ""
    # Recording: each option the source was given that the token cannot serve, as
    # `{feature, scope}` (`source_sync_recording.missing_scopes`); the participant scope
    # stays in `missing_scope`.
    missing_scopes: list[dict[str, str]] = field(default_factory=list)
    # Recording read by scope: the people whose meetings it reads, exclusions removed;
    # None otherwise. An account's past its first users page may count excluded people
    # (`users_estimated`).
    users: int | None = None
    # Recording account scope: True when `users` may count excluded people past the
    # first page of the account's users, which the probe did not read.
    users_estimated: bool = False
    # Recording account scope: the bound (`knowledge_recording_account_max_users`) its
    # active users are over; None within it (`too_many_users_refusal`).
    over_bound: int | None = None
    # Recording account scope: the user-listing scope the token lacks, '' when it holds
    # one (`users_scope_refusal`).
    users_scope: str = ""
    # Recording read by scope: the index in `config.users` of the first person looked up
    # whom the store does not know; None when it knows each (`unknown_user_refusal`).
    unknown_user: int | None = None
    # GitHub: each repository item checked, in item order: `repository` (owner/name),
    # GitHub's `id`, whether it is `private` and whether it is the installation's
    # (`installed`: named by the pages of the installation's list the probe read, or
    # private; a public one the list does not name is read too).
    repositories: list[dict[str, Any]] = field(default_factory=list)
    # A tracker source of team or workspace items: the private teams it withholds.
    withheld: int = 0
    # GitHub: the checklist of the steps the probe ran, in order; [] for another kind.
    checks: list[CheckLine] = field(default_factory=list)
    # What the dry run's transcription projection reads instead of asking again, never
    # answered: for a recording source read by scope the meetings of the newest window it
    # listed, as the store listed them, and whether its page bound cut that listing, and
    # up to `PROJECTION_USERS` of the people it reads, in the order the probe read them,
    # the first the one `listed` is of; for an id list the ids of the instances it listed,
    # the newest first.
    listed: list[dict[str, Any]] = field(default_factory=list)
    listed_cut: bool = False
    scope_users: list[str] = field(default_factory=list)
    listed_ids: list[str] = field(default_factory=list)
    # The event-loop time the probe's bound ends (`probe`): what is left of it bounds the
    # projection. 0, already past, for a probe made another way.
    deadline: float = 0.0


class SourceUnreachable(Exception):
    def __init__(
        self,
        message: str,
        item_id: str = "",
        detail: dict[str, Any] | None = None,
        *,
        unanswered: bool = False,
    ) -> None:
        super().__init__(message)
        # The id the refusal names, when it is about one: an item's, or a filter's `in`
        # folder.
        self.item_id = item_id
        # What the refusal carries besides its message (`reason`, `retry_after_s`).
        self.detail = detail or {}
        # Whether the upstream did not answer (`_no_answer`), set by `probe`'s kinds where
        # they catch the failure; the outage check reads it (`dependency_checks.down`).
        # `resolve` never sets it: nothing reads its refusals' flag.
        self.unanswered = unanswered


def _no_answer(failure: Exception) -> bool:
    """Whether a client's `failure`, which a probe answers with its refusal, says the
    upstream did not answer: a 5xx, or no answer at all, which the clients raise for a
    timeout or a failed connection too (`failures.dependency_of`)."""
    return failures.dependency_of(failure) == "upstream"


class SourceTimedOut(SourceUnreachable):
    """The probe ran past its time bound."""


class CredentialRefused(Exception):
    def __init__(self, message: str, detail: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        # What the refusal carries besides its message (`reason`, `scope`).
        self.detail = detail or {}


class PermissionMissing(CredentialRefused):
    """The credential answers but lacks a read an option of the source needs (a github
    installation's `organization_projects`): an add, update or rotation refuses it
    BAD_CONFIG with reason `permission_missing`, and a stored source's check and
    scheduled probe answer it as the refused credential it is for that source."""


def sample(items: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    """The items a probe checks, of those it samples from (`probed_items`): all of them,
    or the SAMPLE_ITEMS added last. Every channel item of a slack source (at most 50):
    whether each may be read at all is the probe's answer. Every repository of a github
    source: which of them are private is what a person attests, and a repository the
    installation lists costs no request."""
    items = probed_items(kind, items)
    return items if kind in ("slack", "github") else items[-SAMPLE_ITEMS:]


async def _check_gdrive_item(
    gdrive: Any, token: Credential, item: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Check one item is one the account sees: the item as the store names it, and a
    file item's metadata (so the listing reads it once), else None."""
    try:
        if item["type"] == "folder":
            folder = await gdrive.require_folder(token, item["id"])
            # A recursive walk of a drive's root reads the drive: stored as the drive, it
            # is listed in one query. A folder that is not recursive reads the root's own
            # files.
            if item.get("recursive") and folder.get("driveId") == item["id"]:
                return {"type": "shared_drive", "id": item["id"]}, None
        elif item["type"] == "shared_drive":
            await gdrive.require_drive(token, item["id"])
        elif item["type"] == "file":
            return item, await gdrive.file_meta(token, item["id"])
        elif item["type"] == "filter" and "in" in item:
            await gdrive.require_folder(token, item["in"])
    except gdrive.NotFound as e:
        # A filter's `in` folder is what was checked.
        seen = item["in"] if item["type"] == "filter" else item["id"]
        what = {"shared_drive": "shared drive", "file": "file"}.get(item["type"], "folder")
        # A 404 is a missing share (a drive's: no membership); an id the store answered is
        # no folder, or trashed.
        why = "not found; share it with the service account"
        if item["type"] == "shared_drive":
            why = "not found; add the service account as a member of the drive"
        elif e.status != 404:
            why = "not a folder, or in the trash"
        raise SourceUnreachable(f"{what} {seen}: {why}", seen) from None
    return item, None


async def _check_items(
    gdrive: Any, token: Credential, items: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Check every item at once: the items as the store names them, and the file items'
    metadata by id. The first failure cancels the rest and is raised."""
    try:
        async with asyncio.TaskGroup() as group:
            checks = [group.create_task(_check_gdrive_item(gdrive, token, i)) for i in items]
    except ExceptionGroup as failed:
        raise failed.exceptions[0] from None
    results = [c.result() for c in checks]
    files = {item["id"]: meta for item, meta in results if meta is not None}
    return [item for item, _ in results], files


async def _probe_gdrive(
    items: list[dict[str, Any]], config: dict[str, Any], credential: Credential
) -> Probe:
    from server.clients import gdrive

    include = include_in(config)
    mime_types, prefixes = include_mime_types(include), include_media_prefixes(include)
    try:
        token: Credential
        if isinstance(credential, CheckedAccess):
            if credential.kind != "gdrive":
                raise CredentialRefused("the connection is not a folder-store account")
            token = credential
        else:
            account = gdrive.parse_service_account(credential)
            token = await gdrive.access_token(account)
        # Every item must be one the account sees (an unshared folder lists empty,
        # not refused); the checks run together, then one listing page per query.
        checked, files = await _check_items(gdrive, token, items)
        found, more = await _gdrive_first_pages(
            gdrive, token, checked, files, mime_types, prefixes, include
        )
    except gdrive.CredentialRefused as e:
        raise CredentialRefused(str(e)) from None
    except gdrive.NotFound as e:
        raise SourceUnreachable(f"{e}; share it with the service account") from None
    except gdrive.VendorError as e:
        raise SourceUnreachable(str(e), unanswered=_no_answer(e)) from None
    found.sort(key=lambda f: str(f.get("modifiedTime") or ""), reverse=True)
    titles = [str(f.get("name") or "") for f in found[:SAMPLE_TITLES]]
    # A trashed file, or one of a kind the source does not read, lists nothing: add and
    # update refuse it; check and rotate, which test the credential, do not.
    trashed = sorted(i for i, meta in files.items() if meta.get("trashed"))
    foreign = {
        i: str(meta.get("mimeType") or "")
        for i, meta in sorted(files.items())
        if not reads_mime(str(meta.get("mimeType") or ""), mime_types, prefixes)
        and not meta.get("trashed")
    }
    # The first page reads a recursive folder's own files, not its subfolders'.
    more = more or any(i["type"] == "folder" and i.get("recursive") for i in checked)
    return Probe(
        documents=len(found),
        sample=titles,
        more=more,
        items=checked,
        foreign=foreign,
        trashed=trashed,
    )


async def _gdrive_first_pages(
    gdrive: Any,
    token: Credential,
    items: list[dict[str, Any]],
    files: dict[str, dict[str, Any]],
    mime_types: list[str],
    prefixes: list[str],
    include: list[str],
) -> tuple[list[dict[str, Any]], bool]:
    """The first listing page of the items' folders, of each shared drive and of
    each filter, and each file item (its metadata in `files`, read by the check): the
    files found, each once, and whether more follow. `mime_types` and `prefixes` are what
    `include` reads, which a filter's `kinds` narrows."""
    # (query, drive id) for each first page, read together as the checks are.
    queries: list[tuple[str, str]] = []
    folders = [i["id"] for i in items if i["type"] == "folder"]
    if folders:
        queries.append((gdrive.folder_query(folders, mime_types, prefixes), ""))
    pages: list[tuple[list[dict[str, Any]], bool]] = []
    for item in items:
        if item["type"] == "shared_drive":
            queries.append((gdrive.drive_query(mime_types, prefixes), item["id"]))
        elif item["type"] == "filter":
            # Add and update refuse a filter whose kinds share none with include.
            kinds = item.get("kinds")
            filter_types = include_mime_types(include, kinds)
            filter_prefixes = include_media_prefixes(include, kinds)
            queries.append((gdrive.filter_query(item, filter_types, filter_prefixes), ""))
        elif item["type"] == "file":
            meta = files[item["id"]]
            mime = str(meta.get("mimeType") or "")
            readable = reads_mime(mime, mime_types, prefixes) and not meta.get("trashed")
            pages.append(([meta] if readable else [], False))
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(gdrive.list_files(token, q, drive_id=d)) for q, d in queries]
    except ExceptionGroup as failed:
        raise failed.exceptions[0] from None
    pages += [t.result() for t in tasks]
    found = {str(f.get("id")): f for page, _ in pages for f in page}
    return list(found.values()), any(more for _, more in pages)


async def _probe_linear(
    items: list[dict[str, Any]], config: dict[str, Any], credential: Credential
) -> Probe:
    from server.clients import linear

    if any(i["type"] in ("team", "workspace") for i in items):
        return await _probe_linear_teams(items, credential)
    try:
        # One page of each project: every project must be one the key sees.
        async with asyncio.TaskGroup() as group:
            pages = [
                group.create_task(linear.documents_page(credential, project_id))
                for project_id in item_ids(items, "project")
            ]
    except ExceptionGroup as failed:
        e = failed.exceptions[0]
        if isinstance(e, linear.CredentialRefused):
            raise CredentialRefused(str(e)) from None
        if isinstance(e, linear.NotFound):
            raise SourceUnreachable(f"{e}; the key's account must see the project") from None
        if isinstance(e, linear.LinearError):
            raise SourceUnreachable(str(e), unanswered=_no_answer(e)) from None
        raise e from None
    found = [node for page in pages for node in page.result()[0]]
    found.sort(key=lambda node: str(node.get("updatedAt") or ""), reverse=True)
    titles = [str(node.get("title") or "") for node in found[:SAMPLE_TITLES]]
    more = any(page.result()[1] for page in pages)
    return Probe(documents=len(found), sample=titles, more=more, items=items)


async def _probe_linear_teams(items: list[dict[str, Any]], credential: Credential) -> Probe:
    """Every team item must be one the key sees; one page of issues is read over the public
    teams named (or the workspace's), and private teams are counted, never sampled."""
    from server.clients import linear
    from server.knowledge.domain.kinds import linear as tracker

    ids = [str(i["id"]) for i in items if i["type"] == "team"]
    workspace = any(i["type"] == "workspace" for i in items)
    try:
        listed = await linear.teams(credential, None if workspace else ids)
    except linear.LinearError as e:
        raise _tracker_refusal(e) from None
    teams = {str(t["id"]): t for t in listed}
    if lost := [i for i in ids if i not in teams]:
        raise SourceUnreachable(f"team {lost[0]}: not visible to the credential", lost[0])
    public = [i for i, t in teams.items() if not tracker.team_private(t.get("visibility"))]
    found: list[dict[str, Any]] = []
    more = ""
    if public:
        try:
            # Newest change first: the page's first titles are the sample.
            found, more = await linear.issue_page(credential, tracker.issue_filter(public))
        except linear.LinearError as e:
            raise _tracker_refusal(e) from None
    titles = [
        f"{node.get('identifier') or ''} {node.get('title') or ''}".strip()
        for node in found[:SAMPLE_TITLES]
    ]
    return Probe(
        documents=len(found),
        sample=titles,
        more=bool(more),
        items=items,
        withheld=len(teams) - len(public),
    )


def _tracker_refusal(e: Exception) -> Exception:
    """A tracker read's failure as a probe's refusal; any other error as it is."""
    from server.clients import linear

    if isinstance(e, linear.CredentialRefused):
        return CredentialRefused(str(e))
    if isinstance(e, linear.LinearError):
        return SourceUnreachable(str(e))
    return e


# Databases whose pages a page-store probe samples. Every listed id is read; only
# this many first data sources are queried, so a probe of 20 ids stays well inside
# its time bound at the store's pace of about three requests a second.
_SAMPLED_DATABASES = 3  # not a setting: a bound on one probe's requests


async def _probe_notion(
    items: list[dict[str, Any]], config: dict[str, Any], credential: Credential
) -> Probe:
    from server.clients import notion

    if not notion.valid_token(credential):
        raise CredentialRefused("the credential is not an integration token")
    found: list[dict[str, Any]] = []
    more = False
    sampled = 0
    with _page_store_errors():
        if reads_workspace(items):
            # One page of what is shared with the integration, the latest edit first.
            shared = await notion.search(credential, object_type="page")
            found.extend(shared.results)
            more = bool(shared.next_cursor)
        # Every listed page and database must be one the integration sees: one
        # shared with it answers, one that is not answers 404.
        for page_id in item_ids(items, "page"):
            page = await notion.page(credential, page_id)
            if page.get("in_trash"):
                raise SourceUnreachable(f"page {page_id}: in the trash")
            found.append(page)
        for database_id in item_ids(items, "database"):
            db = await notion.database(credential, database_id)
            if db.get("in_trash"):
                raise SourceUnreachable(f"database {database_id}: in the trash")
            sources = notion.data_source_ids(db)
            if sources and sampled < _SAMPLED_DATABASES:
                sampled += 1
                pages, has_more = await notion.first_pages(credential, sources[0])
                found.extend(pages)
                more = more or has_more or len(sources) > 1
            elif sources:
                more = True  # not sampled: its pages are not counted
    # A listed page may also be a listed database's.
    found = list({str(p.get("id")): p for p in found}.values())
    found.sort(key=lambda p: str(p.get("last_edited_time") or ""), reverse=True)
    titles = [notion.title_of(p) for p in found[:SAMPLE_TITLES]]
    # The items are kept as sent: the probe names none otherwise.
    return Probe(documents=len(found), sample=titles, more=more)


@contextlib.contextmanager
def _page_store_errors() -> Iterator[None]:
    """A page store request's failure as a probe's: a refused token, an id the integration
    does not see, or a store that refused or failed the request."""
    from server.clients import notion

    try:
        yield
    except notion.CredentialRefused as e:
        raise CredentialRefused(str(e)) from None
    except notion.NotFound as e:
        raise SourceUnreachable(f"{e}; share it with the integration") from None
    except notion.VendorError as e:
        raise SourceUnreachable(str(e), unanswered=_no_answer(e)) from None


async def _check_exclusions(excluded: Sequence[str], credential: Credential) -> None:
    """The SAMPLE_ITEMS last of the data sources a page store source's add or update
    excludes, each one the integration sees: BAD_CONFIG for one it does not see, and with
    reason `database_not_data_source` for a database's id, naming its data sources
    (`data_sources`) to exclude instead. A database's id stored past them still keeps its
    rows out (`kinds.notion.excluded`). `exclude_creator` ids are only checked for their
    form: reading people takes a capability an integration may lack."""
    with _page_store_errors():
        for data_source_id in excluded[-SAMPLE_ITEMS:]:
            await _excluded_data_source(credential, data_source_id)


async def _excluded_data_source(credential: Credential, data_source_id: str) -> None:
    from server.clients import notion

    try:
        await notion.data_source(credential, data_source_id)
        return
    except notion.NotFound:
        pass
    try:
        db = await notion.database(credential, data_source_id)
    except notion.NotFound:
        raise BadConfigError(
            f"exclude_data_source {data_source_id}: not shared with the integration"
        ) from None
    sources = notion.data_source_ids(db)
    raise BadConfigError(
        f"exclude_data_source {data_source_id}: a database's id; exclude its data sources: "
        + ", ".join(sources),
        reason="database_not_data_source",
        database=data_source_id,
        data_sources=sources,
    )


async def _probe_recording(
    items: list[dict[str, Any]], config: dict[str, Any], credential: Credential
) -> Probe:
    from server.clients import recording
    from server.knowledge.app import source_sync_recording

    if not isinstance(credential, str):
        raise CredentialRefused("a recording source requires its shared credential")
    try:
        # A stored provider this build no longer reads is refused by name before any request.
        session = await source_sync_recording.open_session(str(config.get("provider")), credential)
        # From the token's scopes: no request reads a participant.
        people = source_sync_recording.participants_state(session)
        rs = recording_scope.parse(config)[0]
        read = recording_scope.first_named(config, rs)
        unknown, account = None, None
        lost: list[str] = []
        if rs.scope == "ids":
            found, lost = await source_sync_recording.list_recordings(session, list(rs.ids))
            listed = recording.Listing([], cut=False)  # its items are `found`, read whole
        elif rs.scope == "users":
            unknown = await _look_up(session.token, read[:PROBE_USERS])
            found, listed = await _probe_users(session.token, read, rs.backfill_days)
        else:
            if lacking := recording.lacking(session.scopes, recording.USER_LIST_SCOPES):
                # Named before the users listing, whose 403 reads as a refused credential.
                return Probe(
                    documents=0,
                    participants=people.state,
                    missing_scope=people.missing_scope,
                    users_scope=lacking,
                )
            account = await _probe_account(session.token, rs)
            if account.over_bound is not None:
                return Probe(
                    documents=0,
                    participants=people.state,
                    missing_scope=people.missing_scope,
                    over_bound=account.over_bound,
                )
            read = [(0, u) for u in account.kept]
            found, listed = await _probe_users(session.token, read, rs.backfill_days)
    except recording.CredentialRefused as e:
        raise CredentialRefused(str(e)) from None
    except recording.VendorError as e:
        raise SourceUnreachable(str(e), unanswered=_no_answer(e)) from None
    if lost:
        raise SourceUnreachable(f"{lost[0]}; check the id and that the account can see it")
    found.sort(key=lambda r: r["modifiedTime"], reverse=True)
    titles = [r["name"] for r in found[:SAMPLE_TITLES]]
    users = len(read) if account is None else account.users
    scoped = rs.scope != "ids"
    return Probe(
        documents=min(len(found), PROBE_DOCUMENTS),
        sample=titles,
        more=len(found) > PROBE_DOCUMENTS,
        participants=people.state,
        missing_scope=people.missing_scope,
        missing_scopes=source_sync_recording.missing_scopes(session.scopes, rs),
        users=users if scoped else None,
        users_estimated=account is not None and account.estimated,
        unknown_user=unknown,
        listed=listed.meetings,
        listed_cut=listed.cut,
        scope_users=[u for _, u in read[:PROJECTION_USERS]] if scoped else [],
        listed_ids=[] if scoped else [str(r["id"]) for r in found],
    )


@dataclass(frozen=True, slots=True)
class _Account:
    """What a probe reads of an account scope's users."""

    # The active users read, exclusions removed; at most `len(exclude_users)` high for an
    # account the probe did not read whole (`estimated`).
    users: int
    estimated: bool
    # The users of the first page who are not excluded, in the store's order: the first is
    # the one `_probe_users` lists.
    kept: list[str] = field(default_factory=list)
    over_bound: int | None = None


async def _probe_account(token: str, rs: recording_scope.RecordingScope) -> _Account:
    """An account scope's users as a probe counts them, within the probe's time bound: the
    first users page, its total the count; the users listing walked on from it, capped one
    past the bound, only when the store answers no total and has more than one page. An
    account over `knowledge_recording_account_max_users` answers the bound."""
    from server.clients import recording

    bound = int(settings.knowledge_recording_account_max_users)
    try:
        found = await recording.list_users(token, max_users=bound + 1, count_only=True)
    except recording.PageTokenExpired:
        raise SourceUnreachable("the store refused a page token; retry") from None
    count = found.total if found.total is not None else len(found.users)
    if count > bound:
        return _Account(count, False, over_bound=bound)
    ex = rs.exclude_users
    kept = [u.id for u in found.users if u.id and not {u.id, u.email} & ex]
    excluded = sum(1 for u in found.users if {u.id, u.email} & ex)
    return _Account(count - excluded, not found.complete and bool(ex), kept)


async def _look_up(token: str, looked: list[tuple[int, str]]) -> int | None:
    """The index in `config.users` of the first of `looked` whom the store does not know,
    None when it knows each: every one looked up, _PROBE_AT_ONCE at a time."""
    from server.clients import recording

    gate = asyncio.Semaphore(_PROBE_AT_ONCE)

    async def known(user: str) -> bool:
        async with gate:
            return await recording.get_user(token, user) is not None

    try:
        with upstream_draw.step(batch=len(looked)):
            async with asyncio.TaskGroup() as group:
                lookups = [group.create_task(known(u)) for _, u in looked]
    except ExceptionGroup as failed:
        raise failed.exceptions[0] from None
    return next((n for (n, _), t in zip(looked, lookups, strict=True) if not t.result()), None)


async def _probe_users(
    token: str, read: list[tuple[int, str]], backfill_days: int
) -> tuple[list[dict[str, Any]], Listing]:
    """The listing items of the newest window of the first of the users a scope reads
    (`recording_scope.first_named`), and that listing as the store answered it."""
    from server.clients import recording
    from server.knowledge.app.recording_discovery import listing_entry

    none = recording.Listing([], cut=False)
    if not read:
        return [], none
    window = recording_scope.plan_windows(datetime.now(UTC), backfill_days)[0]
    try:
        listing = await recording.user_recordings(
            token,
            read[0][1],
            start=window[0],
            end=window[1],
            max_pages=recording.recordings_pages(PROBE_DOCUMENTS),
        )
    except recording.UserGone:
        return [], none  # unknown to the store: each sync pass counts the user
    except recording.PageTokenExpired:
        raise SourceUnreachable("the store refused a page token; retry") from None
    entries = [f for e in listing.meetings if (f := listing_entry(e, user_key="")) is not None]
    return entries, listing


def unknown_user_refusal(found: Probe) -> BadConfigError | None:
    """The refusal of a probe that found a person the store does not know, naming their
    index in `config.users`, never their value; None when it found none. An add and an
    update refuse with it, a check answers it as unreachable, and a scheduled probe
    records it as failed (`unknown_user`). A rotation goes on: the walk counts such a
    person (`users_gone`), who must not hold back the credential that replaces a revoked
    one."""
    if found.unknown_user is None:
        return None
    return BadConfigError(
        f"config.users[{found.unknown_user}] is not a user of this account",
        reason="unknown_user",
        index=found.unknown_user,
    )


def users_scope_refusal(found: Probe) -> BadConfigError | None:
    """The refusal of a probe that found an account scope's credential unable to list the
    account's users, which every turn of it reads first; None when it can. An add, an
    update and a rotation refuse with it and a check answers it as unreachable, before
    anything is stored or listed."""
    if not found.users_scope:
        return None
    return BadConfigError(
        recording_scope.USERS_SCOPE_TEXT.format(scope=found.users_scope),
        reason="users_scope_required",
    )


def too_many_users_refusal(found: Probe) -> BadConfigError | None:
    """The refusal of a probe that found an account scope with more active users than
    `knowledge_recording_account_max_users`, which every turn of it would end on; None
    when it found none. An add and an update refuse with it, a check answers it as
    unreachable and a scheduled probe records it unreachable, before anything is stored
    or listed."""
    if found.over_bound is None:
        return None
    return BadConfigError(
        recording_scope.TOO_MANY_USERS_TEXT.format(bound=found.over_bound),
        reason="too_many_users",
    )


async def _probe_github(
    items: list[dict[str, Any]], config: dict[str, Any], credential: Credential
) -> Probe:
    """Mint the installation's token, refusing any permission beyond read, a missing read
    of issues or metadata, a missing `pull_requests` read when an item sets `pulls`, and a
    missing `organization_projects` read when an item names `boards` or the config asks for
    it (`GITHUB_PROJECTS_READ`), check each item is one the installation reads, and
    sample the first item a turn reads (`GITHUB_ATTESTED`): a page of its SAMPLE_TITLES
    issues and pull requests changed last, the pull requests left out. The installation's
    list is read as far as it names the items, a few pages at most; each repository it
    does not name is looked up: one GitHub answers the token is read, and a private one is
    the installation's, since the token reads no other. Each step adds its line to the
    checklist (`Probe.checks`), and a refusal carries the lines reached so far in its
    `checks`."""
    from server.clients import github_issues

    checks: list[CheckLine] = []
    app = _github_app(credential, checks)
    keys = item_ids(items, "repository")
    attested: bool | Collection[int] = config.get(GITHUB_ATTESTED) or ()
    gate = asyncio.Semaphore(_PROBE_AT_ONCE)

    async def look_up(key: str) -> InstalledRepo | None:
        async with gate:
            return await _github_repository(inst, key)

    try:
        inst = await _github_installation(
            app,
            checks,
            pulls=any(map(github.takes_pulls, items)),
            boards=bool(config.get(GITHUB_PROJECTS_READ)) or any(i.get("boards") for i in items),
        )
        listed, _complete = await github_issues.installed_repositories(
            inst, keys, pages=_PROBE_REPOSITORY_PAGES
        )
        by_name = {r.full_name: r for r in listed}
        missed = [k for k in keys if k not in by_name]
        # The lookups and the sample go out together, as one request's checks, so the probe
        # answers within its bound however many repositories the list did not name; the
        # source's later calls wait until the rate has paid them back.
        with upstream_draw.step(batch=len(missed) + 1):
            async with asyncio.TaskGroup() as group:
                lookups = {k: group.create_task(look_up(k)) for k in missed}
            found = {k: by_name.get(k) or lookups[k].result() for k in keys}
            repos = {k: r for k, r in found.items() if r is not None}
            _require_repositories(keys, repos, checks)
            checks.append(_private_line(repos, attested))
            read = next((k for k, r in repos.items() if _turn_reads(r, attested)), None)
            page = (
                await github_issues.issue_page(
                    inst, read, since="", newest_first=True, per_page=SAMPLE_TITLES
                )
                if read is not None
                else None
            )
    except ExceptionGroup as failed:
        raise _github_refusal(failed.exceptions[0], checks) from None
    except github_issues.VendorError as e:
        raise _github_refusal(e, checks) from None
    issues = page.issues if page is not None else []
    checks.append(CheckLine("issues", "passed", _issues_line(len(issues), page)))
    return Probe(
        documents=len(issues),
        sample=[f"#{i['number']} {i.get('title') or ''}" for i in issues[:SAMPLE_TITLES]],
        more=bool(page and page.next_url),
        repositories=[
            {
                "repository": k,
                "id": r.repo_id,
                "private": r.private,
                "installed": k in by_name or r.private,
            }
            for k, r in repos.items()
        ],
        checks=checks,
    )


def _github_app(credential: Credential, checks: list[CheckLine]) -> Application:
    """What mints the source's installation token (`github_feed.Application`); a credential
    in any other form is refused with the form's own text, which echoes no value, and its
    checklist's one refused line."""
    from server.knowledge.app import source_sync_github

    try:
        return source_sync_github.application(credential if isinstance(credential, str) else "")
    except ValueError:
        # Nothing of the caught error's text, which may hold the credential's.
        checks.append(CheckLine("credential", "refused", _CREDENTIAL_FORM_LINE))
        raise CredentialRefused(
            github.CREDENTIAL_FORM, detail={"reason": "credential_form", "checks": _wire(checks)}
        ) from None


async def _github_installation(
    app: Application, checks: list[CheckLine], *, pulls: bool, boards: bool = False
) -> Installation:
    """The installation's token, minted, with the credential's and the permissions' lines;
    a refused mint adds the line it failed at and raises as the client does. With `pulls`
    (an item sets it), an installation that does not read pull requests is refused
    (`permission_refused`, naming that read); with `boards` (an item names one, or the
    source has board rules), one that does not read the owners' boards is refused
    (PermissionMissing, naming that read)."""
    from server.clients import github_issues

    answers = f"The App key signs and installation {app.installation_id} answers"
    try:
        inst = await github_issues.installation(app)
    except (github_issues.PermissionRefused, github_issues.MissingPermission) as e:
        missing = isinstance(e, github_issues.MissingPermission)
        checks.append(CheckLine("credential", "passed", answers))
        checks.append(CheckLine("permissions", "refused", _permissions_line(e.names, missing)))
        raise
    except github_issues.CredentialRefused as e:
        checks.append(
            CheckLine("credential", "refused", _credential_line(app.installation_id, e.status))
        )
        raise
    checks.append(CheckLine("credential", "passed", answers))
    if pulls and not github.pulls_readable(inst.permissions):
        needed = f"{github.PULLS_PERMISSION}:read"
        checks.append(CheckLine("permissions", "refused", _PULLS_LINE))
        raise CredentialRefused(
            f"the installation must read pull requests for an item that sets pulls: {needed}",
            detail={
                "reason": "permission_refused",
                "permissions": [needed],
                "checks": _wire(checks),
            },
        )
    if boards and not github.boards_readable(inst.permissions):
        checks.append(CheckLine("permissions", "refused", _BOARDS_LINE))
        raise PermissionMissing(
            f"the installation lacks {github.BOARDS_PERMISSION}:read, which boards need: grant "
            "the application Organization projects read, or remove the boards and board rules",
            detail={
                "reason": "permission_missing",
                "permissions": [f"{github.BOARDS_PERMISSION}:read"],
                "checks": _wire(checks),
            },
        )
    held = ", ".join(f"{k}: {v}" for k, v in sorted(inst.permissions.items()))
    checks.append(CheckLine("permissions", "passed", cut_text(held, CHECK_DETAIL_MAX)))
    return inst


async def require_boards_readable(credential: Credential) -> None:
    """Mint a github source's installation token and refuse, as its probe does, an
    installation that does not read the owners' boards: an update that sets board rules
    and probes no item. Inside the caller's `upstream_draw` scope."""
    from server.clients import github_issues

    checks: list[CheckLine] = []
    app = _github_app(credential, checks)
    try:
        await _github_installation(app, checks, pulls=False, boards=True)
    except github_issues.VendorError as e:
        raise _github_refusal(e, checks) from None


def _require_repositories(
    keys: list[str], repos: dict[str, InstalledRepo], checks: list[CheckLine]
) -> None:
    """The repositories' line: passed when each item answered, else refused naming the ones
    that did not, with SOURCE_UNREACHABLE (reason repository_unreadable)."""
    if unreadable := [k for k in keys if k not in repos]:
        line = f"{_names(unreadable)} {_verb(unreadable, 'does', 'do')} not answer"
        checks.append(CheckLine("repositories", "refused", cut_text(line, CHECK_DETAIL_MAX)))
        raise SourceUnreachable(
            "repositories not readable with this installation: " + ", ".join(unreadable),
            detail={
                "reason": "repository_unreadable",
                "repositories": unreadable,
                "checks": _wire(checks),
            },
        )
    n = len(keys)
    answered = f"{n} of {n} " + ("repository answers" if n == 1 else "repositories answer")
    checks.append(CheckLine("repositories", "passed", answered))


_CREDENTIAL_FORM_LINE = "The credential is not a GitHub App's id, installation id and private key"
_PULLS_LINE = "pull_requests: read is missing: an item that sets pulls reads pull requests"
_BOARDS_LINE = (
    "organization_projects: read is missing: an item's boards and the board rules read "
    "the owners' boards"
)
# What a private repository's checklist line asks for, refused on an add or update that
# reads one without the attestation.
PRIVATE_LINE = "a person states the namespace's readers are their audience"


def _wire(checks: list[CheckLine]) -> list[dict[str, str]]:
    return [c.as_dict() for c in checks]


def _verb(names: Collection[str], one: str, more: str) -> str:
    return one if len(names) == 1 else more


def _names(names: list[str]) -> str:
    """At most _LINE_NAMES of `names`, then how many more."""
    shown = ", ".join(names[:_LINE_NAMES])
    left = len(names) - _LINE_NAMES
    return f"{shown} and {left} more" if left > 0 else shown


def _credential_line(installation_id: int, status: int) -> str:
    """Why the installation's mint was refused (`status`, 0 when the key could not sign):
    a key GitHub does not accept, or an installation it does not answer the App for."""
    if status in (0, 401):
        return "The App key cannot sign an assertion GitHub accepts"
    return f"Installation {installation_id} does not answer"


def _permissions_line(names: Collection[str], missing: bool) -> str:
    """The permissions a mint refused, each `name: level`, sorted: `missing` reads, or
    ones beyond read."""
    shown = ", ".join(n.replace(":", ": ", 1) for n in sorted(names))
    verb = _verb(names, "is", "are")
    if missing:
        return cut_text(f"{shown} {verb} missing: Loom reads issues and metadata", CHECK_DETAIL_MAX)
    return cut_text(
        f"{shown} {verb} refused: Loom reads with a read-only installation", CHECK_DETAIL_MAX
    )


def _private_line(repos: dict[str, InstalledRepo], attested: bool | Collection[int]) -> CheckLine:
    """The private repositories' line: passed when none is private or every private one
    is attested, else `attention`, naming those a person still has to attest."""
    private = [k for k, r in repos.items() if r.private]
    if not private:
        return CheckLine("private_repositories", "passed", "No repository is private")
    unattested = [k for k, r in repos.items() if r.private and not _turn_reads(r, attested)]
    if not unattested:
        return CheckLine("private_repositories", "passed", "Attested")
    return CheckLine("private_repositories", "attention", private_detail(unattested))


def private_detail(names: list[str]) -> str:
    """The private repositories' line for `names`, the ones still to attest."""
    return cut_text(
        f"{_names(names)} {_verb(names, 'is', 'are')} private: {PRIVATE_LINE}", CHECK_DETAIL_MAX
    )


def _issues_line(count: int, page: IssuePage | None) -> str:
    if page is None:
        return "None read until a person attests the private repositories"
    more = ", and more" if page.next_url else ""
    return f"{count} {'issue' if count == 1 else 'issues'} listed on the first page{more}"


def _turn_reads(repo: InstalledRepo, attested: bool | Collection[int]) -> bool:
    """Whether a turn reads the repository: a public one, or a private one `attested`
    covers (`GITHUB_ATTESTED`)."""
    if not repo.private:
        return True
    return attested if isinstance(attested, bool) else repo.repo_id in attested


async def _github_repository(inst: Installation, key: str) -> InstalledRepo | None:
    """The repository as the installation's token sees it; None when GitHub refuses it or
    names it moved, as it answers one the token cannot read or one renamed since the item
    named it. A rate limit, a refused token and a failure to answer raise."""
    from server.clients import github_issues

    try:
        return await github_issues.repository(inst, key)
    except (github_issues.RateLimited, github_issues.CredentialRefused):
        raise
    except github_issues.VendorError as e:
        if isinstance(e, github_issues.Redirected) or e.refused:
            return None
        raise


def _github_refusal(e: Exception, checks: list[CheckLine]) -> Exception:
    """A GitHub client error as a probe refusal, with the checklist lines reached so far;
    an installation holding more than reads of issues and metadata, or lacking one of
    them, names every permission at fault."""
    from server.clients import github_issues

    lines = {"checks": _wire(checks)}
    if isinstance(e, github_issues.PermissionRefused | github_issues.MissingPermission):
        names = list(e.names)
        return CredentialRefused(
            "the installation must hold read-only access to issues and metadata, and "
            "nothing more: " + ", ".join(names),
            detail={"reason": "permission_refused", "permissions": names, **lines},
        )
    if isinstance(e, github_issues.RateLimited):
        wait = max(1, math.ceil(e.retry_after_s))
        return SourceUnreachable(
            f"GitHub limited the requests; retry in {wait} s",
            detail={"reason": "rate_limited", "retry_after_s": wait, **lines},
        )
    if isinstance(e, github_issues.CredentialRefused):
        return CredentialRefused(str(e), detail={"reason": "refused", **lines})
    if isinstance(e, github_issues.VendorError):
        return SourceUnreachable(str(e), detail=lines)
    return e


def _slack_refusal(e: Exception) -> Exception:
    """A Slack client error as a probe refusal, with what a client words it by."""
    from server.clients import slack

    if isinstance(e, slack.TokenRefused):
        return CredentialRefused(str(e), detail={"reason": e.reason, "scope": e.scope})
    if isinstance(e, slack.Throttled):
        return SourceUnreachable(
            f"Slack limited the requests; retry in {e.retry_after_s} s",
            detail={"reason": "rate_limited", "retry_after_s": e.retry_after_s},
        )
    if isinstance(e, slack.CredentialRefused):
        return CredentialRefused(str(e), detail={"reason": "refused"})
    if isinstance(e, slack.VendorError):
        return SourceUnreachable(str(e), unanswered=_no_answer(e))
    return e


async def _slack_status(token: str, channel: str, *, private: bool) -> tuple[str, str]:
    """One channel's name and status; a channel Slack does not show the app, or shows
    only as a private one, is a status, never a refusal. `private`: the source reads
    private channels, whose token holds their scopes; Slack answers a private channel the
    app is not in as one that does not exist, so there that answer asks for the app."""
    from server.clients import slack

    try:
        info = await slack.channel_info(token, channel)
    except slack.ChannelNotFound:
        return "", "not_in_channel" if private else "channel_not_found"
    except slack.MissingScope as e:
        if private or not e.needed.startswith("groups:"):
            raise
        return "", "channel_private"
    status = slack_domain.channel_status(
        private=info.is_private,
        external=info.is_external,
        archived=info.is_archived,
        member=info.is_member,
        private_source=private,
        mpim=info.is_mpim,
    )
    return info.name, status


async def _probe_slack(
    items: list[dict[str, Any]],
    config: dict[str, Any],
    credential: Credential,
    *,
    private: bool = False,
) -> Probe:
    """A slack source's probe; `private`: a source of private channels, whose token's
    private scopes are checked, and its channels as private ones."""
    from server.clients import slack

    if not isinstance(credential, str):
        raise CredentialRefused("a slack source takes its shared credential")
    gate = asyncio.Semaphore(_PROBE_AT_ONCE)

    async def status_of(channel: str) -> tuple[str, str]:
        async with gate:
            return await _slack_status(token, channel, private=private)

    try:
        token = slack.parse_credential(credential)
        auth = await slack.auth_test(token, private=private)
        team = str(config.get("team_id") or "")
        if team and team != auth.team_id:
            raise CredentialRefused(
                f"the token belongs to workspace {auth.team_id}; this source reads {team}",
                detail={"reason": "other_workspace"},
            )
        ids = [str(i["id"]) for i in items]
        # The channel checks go out together, as one request's, so a check of every
        # channel answers within the probe's bound; the source's later calls of the
        # method wait until the rate has paid them back.
        with upstream_draw.step(batch=len(ids)):
            async with asyncio.TaskGroup() as group:
                checks = [group.create_task(status_of(i)) for i in ids]
    except ExceptionGroup as failed:
        raise _slack_refusal(failed.exceptions[0]) from None
    except slack.VendorError as e:
        raise _slack_refusal(e) from None
    found = dict(zip(ids, (c.result() for c in checks), strict=True))
    missing = [s for s in _PARTICIPANT_SCOPES if s not in auth.scopes]
    return Probe(
        documents=0,
        items=items,
        found_config={"team_id": auth.team_id},
        names={i: name for i, (name, _) in found.items()},
        statuses={i: status for i, (_, status) in found.items()},
        bot_name=auth.bot_name,
        participants="unavailable" if missing else "available",
        missing_scope=missing[0] if missing else "",
    )


PROBES: dict[
    str, Callable[[list[dict[str, Any]], dict[str, Any], Credential], Awaitable[Probe]]
] = {
    "gdrive": _probe_gdrive,
    "github": _probe_github,
    "linear": _probe_linear,
    "notion": _probe_notion,
    "recording": _probe_recording,
    "slack": _probe_slack,
}


async def probe(
    kind: str,
    config: dict[str, Any],
    credential: Credential,
    *,
    items: list[dict[str, Any]],
    private: bool = False,
    excluded: Sequence[str] = (),
    limit_s: float | None = None,
) -> Probe:
    """The kind's probe of `items`, with the options `config` holds (`include`, a
    recording's provider and ids, a github source's `GITHUB_ATTESTED`), bounded as a whole,
    its waits for the upstream budget included, by `limit_s`, else
    LOOM_KNOWLEDGE_SOURCE_PROBE_TIMEOUT_S, whose end it answers in `Probe.deadline`.
    SourceTimedOut past it. `private`: a slack source of private channels
    (`_probe_slack`); no other kind takes it. `excluded`: the data sources a page store
    source's add or update keeps out, checked after the probe within its bound
    (`_check_exclusions`)."""
    if private and kind != "slack":
        raise ValueError(f"a {kind} source has no private channels to probe")
    limit = float(settings.knowledge_source_probe_timeout_s if limit_s is None else limit_s)
    deadline = asyncio.get_running_loop().time() + limit
    try:
        async with asyncio.timeout_at(deadline):
            with upstream_draw.step(deadline=time.monotonic() + limit):
                if private:
                    found = await _probe_slack(items, config, credential, private=True)
                else:
                    found = await PROBES[kind](items, config, credential)
                    if excluded:
                        await _check_exclusions(excluded, credential)
    except TimeoutError:
        raise SourceTimedOut(
            f"the source did not answer within {limit:g} s", unanswered=True
        ) from None
    return dataclasses.replace(found, deadline=deadline)


async def resolve(
    kind: str, items: list[dict[str, Any]], credential: Credential
) -> list[dict[str, Any]]:
    """`items` with each tracker project named by its short id (a link's) named by
    its UUID, and each tracker team named by its key named by its id with its `include`,
    bounded by LOOM_KNOWLEDGE_SOURCE_PROBE_TIMEOUT_S; SourceUnreachable names a short id
    or a key the tracker does not know, or a key more than one team holds."""
    slugs = [i["slug_id"] for i in items if "slug_id" in i]
    keys = [i["key"] for i in items if i["type"] == "team" and "key" in i]
    if kind != "linear" or not (slugs or keys):
        return items
    from server.clients import linear

    limit = float(settings.knowledge_source_probe_timeout_s)
    what = "projects" if slugs else "teams"
    try:
        async with asyncio.timeout(limit):
            with upstream_draw.step(deadline=time.monotonic() + limit):
                found = await linear.project_ids(credential, slugs) if slugs else {}
                what = "teams"
                teams: dict[str, list[dict[str, Any]]] = {}
                for batch in itertools.batched(keys, linear.PAGE_SIZE):
                    teams |= await linear.teams_by_key(credential, batch)
    except TimeoutError:
        raise SourceUnreachable(f"the tracker did not answer within {limit:g} s") from None
    except linear.CredentialRefused:
        raise CredentialRefused("the tracker refused the key") from None
    except linear.LinearError:
        raise SourceUnreachable(f"the tracker could not look the {what} up") from None
    lost = [s for s in slugs if s not in found]
    if lost:
        raise SourceUnreachable(
            f"project {lost[0]}: not found; the key's account must see it", lost[0]
        )
    if unknown := [k for k in keys if len(teams.get(k, ())) != 1]:
        raise SourceUnreachable(
            f"team {unknown[0]}: not found; the credential's account must see it", unknown[0]
        )

    def resolved(item: dict[str, Any]) -> dict[str, Any]:
        if "slug_id" in item:
            return {"type": "project", "id": found[item["slug_id"]]}
        if item["type"] == "team" and "key" in item:
            team = {"type": "team", "id": str(teams[item["key"]][0]["id"])}
            return team | ({"include": item["include"]} if "include" in item else {})
        return item

    return [resolved(i) for i in items]


__all__ = [
    "PROBES",
    "CredentialRefused",
    "PermissionMissing",
    "Probe",
    "SourceTimedOut",
    "SourceUnreachable",
    "probe",
    "require_boards_readable",
    "resolve",
    "sample",
    "too_many_users_refusal",
    "unknown_user_refusal",
    "users_scope_refusal",
]
