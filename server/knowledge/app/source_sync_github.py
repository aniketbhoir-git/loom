"""One sync turn of a `github` source: the issues of its repositories, and the pull requests
of those whose item sets `pulls`, read through a GitHub App installation
(`server.clients.github_issues`). The pass, its bounds, the waits and the state it records
are `server.knowledge.app.source_sync`'s; this module lists, fetches and writes the issues
and pull requests of one source.

Each turn mints an installation token, reads the installation's list of repositories as
far as it names the source's, then lists each repository's issues changed since its own
stamp, oldest change first. GitHub lists pull requests as issues: one is handled as an
issue is when its repository's item sets `pulls` and the installation reads pull
requests, and passed over otherwise. Each page after the first is asked
from the change time the page before reached, so an issue changed between two requests,
which moves to the end of the order, shifts no other past the listing; the turn's
document bound and the pass's time bound are checked before each page. An issue whose
stored copy has the listed revision is skipped without a fetch; a changed one has its
comments read (only when it has any), is composed with them as its turns and written
through `native_write`, so the namespace's speaker suppression and keep-out apply to
every write. The stamp moves after each page whose issues were all handled, to the
page's latest change less a margin and never past the listing's start less the same
margin, so a turn that stops resumes from the last whole page; once an issue of the
listing waits, the stamp stays below that issue's change, so the next listing names it
again. A wait or a held write recorded at a change the listing passed without naming its
issue is dropped: the issue is gone, or listed again at its new change. The repositories
are read in turn order, the next turn starting after the last one this turn began; after
a turn that read every one, it starts after the first one a page stuck in, so a page that
stays stuck is asked after the others' and leaves them their step-down.

A repository whose last full listing is older than the full interval, whose ignore lists
changed, or that a full sync request or a released held issue names, is then listed
whole, from its own cursor (`full_since`), so an issue that did not change is named too.
A full listing stays due until it reaches its end, so one the turn's listing of changes or
the pass cut short runs at a later turn, from that cursor, and counts from its own start
(`full_started_at`); a full sync asked for after that start lists the repository again
from its first issue. Each full listing that starts after another completed gives the
repository's given-up issues one more try. A listing from no stamp, which may take several
turns, counts as a full one once it ends, unless a full sync was asked for after it began.

A repository the installation lists, or one GitHub answers the token for (a list that
stopped early can miss one), is read, unless it is private and no person attested that
the namespace's readers are its audience. A rate limit and a refused credential end the
turn; a repository the turn cannot read, or whose listing fails, is `no_access` with the
reason in its state, fails the turn and keeps its stamp, and the others are read; one the
turn reads is `ok` again. A page past the client's byte bound is asked again in smaller
pages first, and the page after it in a full one. A page of issues, comments or the
installation's list that fails with a server error or no answer is asked again at half the
size, down to the operator's floor and a few times at most, with no try starting once the
pass starts no more work (`server.clients.page_step`); once a page of issues or comments
is stuck, the turn asks each later one once, so an outage costs it one step-down. A
listing keeps the size that answered, while an issue's next comment page is asked at the
full size again. A page of issues still failing leaves its repository `no_access`, `stuck`
since the first turn that stuck there, with its stamp at the last whole page, so the next
turn asks the page again; the first page of that listing that answers ends that, and so
does a turn whose listings of it fail otherwise. A comment page still failing
makes its issue wait unwritten, so a copy with fewer comments never replaces the stored
one, and an installation's list still failing is incomplete. The installation's whole list
is read at most once a full interval; the turns between read it as far as it names the
source's.

A stored issue is retired only on evidence of its own. A full listing that reaches its end
is followed by a sweep of the repository's stored issues the turn did not list: GitHub is
asked whether they still exist, a batch at a time from the sweep's cursor (`swept_after`),
and one it answers missing for is looked up by itself, its redirect never followed. Only a
lookup that answers deleted (404, 410) or moved to another repository (a redirect to
another repository's id) retires it; a rename of its own repository keeps it, and a
failing batch or lookup retires nothing. An issue an ignore list now leaves out is retired
by that rule and written again once the list no longer does. The issues of a repository no
longer an item are retired, and its entry goes once none is left; so are those of a
repository the installation no longer lists, or that GitHub no longer answers for, once two
complete whole lists of the installation lacked it (`withdrawn_pending` until then). The
retirements run once a turn, after every repository was read, through
`sync.retire_absent`, so one under legal hold is deferred and every removal records how it
was decided; a rule's and a scope's go before any lookup's. A rate limit or a refused
credential drops the turn's lookups. A turn the pass bound cut before its retirements
retires nothing, and one it cut during them keeps the retirements judged before the cut;
the sweep's cursor moves past an issue only once the turn decided it, and an issue an ignore
list left out that the turn did not retire, or whose repository it could not read, is kept
in its repository's state (`ruled`, with its copy's revision) for a later turn, since the
listing that named it moved on. A later turn retires it only once a listing of the
repository reached its end without naming it again, and only while its copy is unchanged,
so a label removed since, or a copy written again since, keeps it. A deferred issue the
turn listed again has its deferral cancelled.

A pull request is read by itself (`github_issues.pull_detail`) and composed with its
reviews among its comments (`kinds.github_pulls`); the sweep never asks for one, since
GitHub neither deletes nor transfers a pull request. The first turn that reads a
repository's pull requests lists it whole again, so the earlier ones are written too
(`pulls_status` `backfilling`, `deferred` while a rate limit holds that listing, then
`ok`); an installation that does not read pull requests keeps the stored ones and reads
`missing_permission`, and an item that no longer sets `pulls` retires them by rule. A pull
request's read takes the issues it closes and its commits, and an issue's comment query
asks its duplicate marks while its state reason is `duplicate` and, in a repository whose
pull requests are read, the pull requests that close it; an issue with none of these and
no comment costs no query (`github.issue_facts`, `github_pulls.change_facts`). An
issue stored before documents carried GitHub's node id is fetched again whenever a listing
names it, and a repository with one is listed whole again once (`ids_status`), so its
copies keep their id across a transfer. Once the repositories are read, the boards the
items select are listed and their members linked (`github_boards.step`), unless a rate
limit or a refused credential ended the turn. A turn of an earlier build, during a rolling
upgrade, writes neither pull requests nor node ids, and moves a repository's listing
cursors and records its ignore lists without the record of them each turn of this build
leaves (`cursors_left`): the next turn of this build lists the changes since the stamp it
left again, and the repository whole again when such a turn took up a change of its
ignore lists, or moved a full listing while the repository reads pull requests or a
backfill runs. A change of the ignore lists such a turn took up also drops `ruled`, which
names the issues the lists before it left out.
"""

from __future__ import annotations

import functools
import itertools
import logging
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Final, Literal

from server.clients import github_feed, github_issues, page_step, upstream_draw
from server.clients.github_issues import Installation, InstalledRepo
from server.core import leases
from server.core.datetimes import parse_iso_aware, utc_now
from server.core.errors import ChecksRequiredError, ValidationError
from server.knowledge.app import github_boards, native_write, source_unread, sync_health
from server.knowledge.app import source_sync as sync
from server.knowledge.app import sources as source_ops
from server.knowledge.domain.discussion import DOCUMENT_MAX_BYTES, ItemMeta
from server.knowledge.domain.kinds import github, github_pulls
from server.knowledge.domain.kinds.base import NativeDocument
from server.knowledge.domain.kinds.issues import ComposedIssue, compose_issue
from server.knowledge.domain.removals import Mechanism
from server.knowledge.domain.sources import (
    BACKFILL_STATUSES,
    NO_ACCESS_KEY,
    KnowledgeSource,
    json_object,
)
from server.observability.metrics import record_change_request_written
from server.settings import settings

log = logging.getLogger("loom.knowledge.source_sync")

REPOSITORIES = "github_repositories"  # the sync-state key of each repository's own state
NEXT = "github_next"  # the sync-state key of the repository the next turn starts with
# The sync-state key of when the turns last read the installation's whole list.
INSTALLATION_LISTED = "github_installation_listed_at"
# The turns keep the repositories they could not read under NO_ACCESS_KEY, by name, for
# the incident that names them (`ops.incidents`); NO_ACCESS_SHOWN of them at most.
NO_ACCESS_SHOWN = 20  # not a setting: an incident names a few, the sync block every one
LISTING = "list"  # a repository's `phase` while a full listing of it is under way
SWEEP = "sweep"  # its `phase` from the end of a full listing until the sweep's end
WITHDRAWN = "withdrawn_pending"  # its status once a complete list lacks it
# Not a setting: the complete whole lists of the installation, a full interval apart, that
# must lack a repository before its issues are retired, so one left out for a moment keeps
# them.
WITHDRAWN_AFTER = 2
# Why a stored issue is a retirement candidate: its sweep found it missing (its own lookup
# decides), an ignore list leaves it out, or its repository left the source's scope.
Why = Literal["lookup", "rule", "scope"]
_MECHANISM: Final[Mapping[Why, Mechanism]] = {
    "lookup": "lookup",
    "rule": "rule",
    "scope": "scope_change",
}
# How far before the latest change of a page the next page is asked from: GitHub's times
# are to the second, and the issues of that second the page held are passed over.
_PAGE_OVERLAP = timedelta(seconds=1)
# The state keys of a repository's backfills, each one of BACKFILL_STATUSES while it runs.
_BACKFILL_KEYS: Final = ("pulls_status", "ids_status")
# A repository's listing cursors and the digest of the ignore lists they list under, which
# its state records as this build's last turn of it left them (`cursors_left`): a turn of an
# earlier build during a rolling upgrade, which writes no pull request and no node id,
# moves them without changing that record.
_CURSORS: Final = ("stamp", "full_since", "full_listed_at", "ignore_digest")
CURSORS_LEFT = "cursors_left"
# The turn statuses that end every read of the turn: its board step reads nothing then.
_TURN_ENDED: Final = frozenset({"rate_limited", "credential_invalid"})


def application(credential: str) -> github_feed.Application:
    """What mints the source's installation token, from its stored credential; ValueError
    with `github.CREDENTIAL_FORM` for any other text."""
    app = github.parse_credential(credential)
    return github_feed.Application(app.app_id, app.installation_id, app.private_key)


@dataclass
class _Repository:
    """What one turn did in one repository, for its state and its log line."""

    key: str
    item: Mapping[str, Any]
    state: dict[str, Any]
    digest: str = ""
    # Each issue the turn's listings handled, by file id, at the revision listed: a full
    # listing passes over those the listing of changes handled.
    handled: dict[str, str] = field(default_factory=dict)
    written: set[str] = field(default_factory=set)  # the file ids the turn wrote
    # The change time of the listing's first issue that waits: its cursor stays below it.
    held_at: str = ""
    counts: Counter[str] = field(default_factory=Counter)
    # The repository's stored copies as the turn read them, by file id.
    copies: Mapping[str, dict[str, str]] = field(default_factory=dict)
    # Its stored issues an ignore list leaves out, as the turn's listings named them.
    ruled: set[str] = field(default_factory=set)
    # Those an earlier turn's listing named so that no turn retired yet, whose copy is
    # unchanged since and that no listing of this turn named again (`_ruled_before`).
    ruled_before: set[str] = field(default_factory=set)
    # A listing of it reached its end on this turn: it named every issue changed since the
    # earlier turns', so one of `ruled_before` is left out still.
    caught_up: bool = False
    lookups: list[str] = field(default_factory=list)  # stored issues its sweep found missing
    sweep: _Swept | None = None  # how far its sweep got on this turn
    stuck: bool = False  # a page of one of its listings kept failing on this turn
    pulls: bool = False  # the turn reads its pull requests
    pull_ids: frozenset[str] = frozenset()  # the file ids of its stored pull requests
    # Its stored pull requests while its item does not set `pulls`: retired by rule.
    unwanted: frozenset[str] = frozenset()
    written_pulls: set[str] = field(default_factory=set)  # the pull requests the turn wrote
    # The start of the turn's listing of changes, once it reached its end.
    listed_at: str = ""


@dataclass
class _Swept:
    """How far a repository's sweep got on one turn: the last number asked (`reached`), the
    last before its first candidate (`clean`), and whether it reached its last batch."""

    clean: int
    reached: int
    ended: bool = False


@dataclass(frozen=True, slots=True)
class _Installed:
    """The installation's list as the turn read it, by name and by GitHub's id; whether it
    reached its end (`complete`), so a repository it lacks is not in it; and whether it was
    the whole list of a full interval (`counting`), which counts a withdrawn repository."""

    by_name: Mapping[str, InstalledRepo]
    by_id: Mapping[int, InstalledRepo]
    complete: bool
    counting: bool


async def turn(src: KnowledgeSource, state: dict[str, str], run: sync.Pass) -> sync.TurnResult:
    """List each repository's changed issues and write them, then retire the stored issues
    the turn found evidence against; the repositories' states go into the sync state
    whatever the turn's ending."""
    detail = json_object(state.get("detail", ""))
    result = sync.TurnResult()
    sync.start_waits(result, detail)
    kept = _states_of(detail)
    items = github.repositories_of(src)
    keys = list(items)
    whole = sync.full_due({"full_listed_at": detail.get(INSTALLATION_LISTED, "")})
    opened = await _installation(src, run, result, keys, whole=whole)
    if opened is None:
        # The repositories' states stand as recorded, and so does the list that names them.
        result.kind_state[NO_ACCESS_KEY] = _unreadable(keys, kept)
        return result
    inst, installed = opened
    # With no repository's stamp, the turn begins the source's first listing, from its start.
    result.walk_began = bool(keys) and not any(
        sync.valid_stamp(str((kept.get(k) or {}).get("stamp") or "")) for k in keys
    )
    if whole:
        # Complete or not: a list that never completes (a page that keeps failing, or one
        # past `github_issues.MAX_REPOSITORY_PAGES`) is read whole once a full interval, not
        # every turn. An incomplete one counts no withdrawal, so it only delays one.
        result.kind_state[INSTALLATION_LISTED] = utc_now().isoformat()
    stored = await sync.stored_copies_with_room(src, result)
    by_repo = _by_repository(result.copies or ())
    # A held issue a required suite released is named by a full listing alone.
    released = {_repository_of(k) for k in result.checks_released}
    named = set(keys)
    _forget_unnamed(result, kept, named, by_repo)
    start = keys.index(detail[NEXT]) if detail.get(NEXT) in keys else 0
    ended = False  # a repository's full listing ended on this turn
    go_on = True
    read: list[_Repository] = []
    stuck_after = 0  # repositories read by the time a page first stuck; 0 while none has
    for key in keys[start:] + keys[:start]:
        repo = _Repository(
            key, items[key], dict(kept.get(key) or {}), github.ignore_digest(items[key])
        )
        repo.copies = by_repo.get(key, {})
        kept[key] = repo.state
        if bound := run.cut_by():
            result.mark(sync.TurnMark.PASS_BOUND, bound=bound)
            break
        read.append(repo)
        _follow(repo, pulls_readable=github.pulls_readable(inst.permissions))
        unchanged, listed = result.unchanged, repo.state.get("full_listed_at")
        go_on = await _repository(
            src, inst, installed, repo, stored, run, result, detail=detail, released=key in released
        )
        ended = ended or repo.state.get("full_listed_at") != listed
        if result.unchanged > unchanged:
            repo.counts["unchanged"] = result.unchanged - unchanged
        if result.page_stuck and not stuck_after:
            stuck_after = len(read)
        if not go_on:
            break
    candidates = _candidates(read, kept, named, by_repo, lookups=go_on)
    decided = await _retire(src, run, result, candidates, read, by_repo, inst=inst, states=kept)
    retired = _retired(candidates, by_repo, result.addresses_touched)
    for repo in read:
        _settled(src, repo, decided, retired, stored)
    _unnamed_left(kept, named, by_repo, stored, retired)
    result.kind_state |= {
        REPOSITORIES: kept,
        NEXT: _next_key(keys, start, len(read), stuck_after),
        NO_ACCESS_KEY: _unreadable(keys, kept),
    }
    await _boards(src, inst, installed, kept, detail, run, result)
    # The copies then hold every repository's issues as a full listing named them.
    result.listed_whole = ended and all((kept.get(k) or {}).get("full_listed_at") for k in keys)
    return result


def _next_key(keys: list[str], start: int, read: int, stuck_after: int) -> str:
    """The repository the next turn starts with: the one after the last of the `read` this
    turn read from `start`. Each keeps its own cursor, so one the turn stopped in resumes
    from it when the rotation reaches it again, and the ones after it are not held back.
    After a turn that read every one, it is the one after the first a page stuck in
    (`stuck_after` read by then, 0 for none): one whose page stays stuck is read last, so
    the pages of the others are not each asked once (`_step_policy`) on every turn."""
    if not keys:
        return ""
    if read == len(keys) and stuck_after:
        read = stuck_after
    return keys[(start + read) % len(keys)]


async def _boards(
    src: KnowledgeSource,
    inst: Installation,
    installed: _Installed,
    states: Mapping[str, Any],
    detail: Mapping[str, Any],
    run: sync.Pass,
    result: sync.TurnResult,
) -> None:
    """The turn's board step (`github_boards.step`), unless a rate limit or a refused
    credential ended the turn. Inside the installation are the repositories its list
    named and each of the source's own not withdrawn from it, whatever this turn's read of
    it answered, so a page that failed once withholds none of its board items and removes
    no link; a list that stopped once it named the source's own leaves the rest unknown.
    A step that fails is noted and logged, and the turn's repository state stands: the
    next turn lists the boards again."""
    if result.status in _TURN_ENDED:
        return
    held = {
        k for k in github.repositories_of(src) if (states.get(k) or {}).get("status") != WITHDRAWN
    }
    inside = frozenset(installed.by_name) | held
    try:
        await github_boards.step(
            src, inst, inside, detail, run, result, complete=installed.complete
        )
    except (sync.SourceGone, leases.LeaseLost):
        raise
    except Exception as e:  # noqa: BLE001 — the repositories' cursors must survive a board failure
        log.warning(
            "github source %s/%s: board step failed: %s", src.namespace, src.name, type(e).__name__
        )
        result.note = "; ".join(filter(None, [result.note, f"boards: {type(e).__name__}"]))


async def _installation(
    src: KnowledgeSource,
    run: sync.Pass,
    result: sync.TurnResult,
    keys: Collection[str],
    *,
    whole: bool,
) -> tuple[Installation, _Installed] | None:
    """The installation's token and the repositories its list names: the whole list when
    `whole`, else as far as it names the source's `keys`; None when the credential or a
    rate limit ends the turn, with the reason in `result`. The installation goes into
    `result` too, which the turn's revalidation pass reads through
    (`revalidation_github`)."""
    try:
        credential = await source_ops.credential_for(src, deadline=run.budget.stop_after)
    except (ValidationError, TimeoutError):
        result.fail("credential_invalid", "the source connection is unavailable")
        return None
    try:
        app = application(credential if isinstance(credential, str) else "")
    except ValueError:
        # Fail closed: a credential that no longer opens is never read as "no auth".
        result.fail("credential_invalid", "the stored credential no longer opens; rotate it")
        return None
    try:
        inst = await github_issues.installation(app)
        # A list that stopped early is no evidence: `_access` asks GitHub of one it misses.
        found, complete = await github_issues.installed_repositories(
            inst, None if whole else keys, policy=_step_policy(run, result)
        )
    except github_issues.PermissionRefused as e:
        # Cut like every turn failure built from a client error (`client_error`).
        named = ("write permission: " + ", ".join(e.names))[:200]
        result.fail("credential_invalid", named)
        return None
    except github_issues.RateLimited:
        _limited(result)
        return None
    except github_issues.VendorError as e:
        status = (
            "credential_invalid" if isinstance(e, github_issues.CredentialRefused) else "failed"
        )
        result.fail(status, sync.client_error(e))
        return None
    by_name = {r.full_name: r for r in found}
    by_id = {r.repo_id: r for r in found}
    result.upstream = inst
    return inst, _Installed(by_name, by_id, complete, counting=whole and complete)


def _states_of(detail: Mapping[str, Any]) -> dict[str, Any]:
    """Each repository's state as the sync state records it, by `owner/name`."""
    stored = detail.get(REPOSITORIES)
    return (
        {k: v for k, v in stored.items() if isinstance(v, dict)} if isinstance(stored, dict) else {}
    )


def _forget_unnamed(
    result: sync.TurnResult,
    states: dict[str, Any],
    named: Collection[str],
    by_repo: Mapping[str, Mapping[str, dict[str, str]]],
) -> None:
    """No listing names an issue of a repository no longer an item (`named`): its waits
    and held writes say nothing any more, and its entry goes once none of its copies is
    left."""
    recorded = (*result.waits, *result.checks_held)
    sync.forget_files(result, [k for k in recorded if _repository_of(k) not in named])
    for key in [k for k in states if k not in named and k not in by_repo]:
        del states[key]


def _by_repository(copies: Iterable[dict[str, str]]) -> dict[str, dict[str, dict[str, str]]]:
    """The turn's read of every stored copy, by repository and file id."""
    found: defaultdict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for copy in copies:
        file_id = str(copy.get("file_id") or "")
        if key := _repository_of(file_id):
            found[key][file_id] = copy
    return dict(found)


def _follow(repo: _Repository, *, pulls_readable: bool) -> None:
    """Take up what changed since the repository's last turn: what a turn of an earlier
    build listed, its ignore lists, whether it reads pull requests, and whether its copies
    carry node ids. Which of its copies are pull requests is read here, once a turn."""
    repo.pulls = pulls_readable and github.takes_pulls(repo.item)
    repo.pull_ids = _pulls_of(repo.copies)
    _follow_earlier(repo)
    _follow_lists(repo)
    _follow_pulls(repo)
    _follow_ids(repo)


def _cursors(state: Mapping[str, Any]) -> dict[str, str]:
    """The repository's listing cursors and ignore digest (`_CURSORS`), by name."""
    return {k: str(state.get(k) or "") for k in _CURSORS}


def _follow_earlier(repo: _Repository) -> None:
    """Take up what turns of an earlier build listed since this build's last turn of the
    repository (`CURSORS_LEFT`), writing no pull request and no node id: the listing of
    changes starts again from the stamp this build left, so it names their changes again.
    The repository is listed whole again when they took up a change of its ignore lists,
    which wrote its issues again without their node ids and left its pull requests
    composed under the old lists, or moved a full listing, which passed over its pull
    requests and the issues a backfill fetches again. A change of the lists also drops
    `ruled`, which such a turn kept: it names the issues the lists before it left out."""
    state = repo.state
    recorded = state.get(CURSORS_LEFT)
    if not isinstance(recorded, dict):
        return  # no turn of this build recorded them yet: the backfills start on their own
    now, left = _cursors(state), _cursors(recorded)
    if now["stamp"] != left["stamp"]:
        state["stamp"] = left["stamp"]
    lists_changed = now["ignore_digest"] != left["ignore_digest"]
    if lists_changed:
        state.pop("ruled", None)
    moved = any(now[k] != left[k] for k in ("full_since", "full_listed_at"))
    backfilling = any(state.get(k) in BACKFILL_STATUSES for k in _BACKFILL_KEYS)
    if lists_changed or (moved and (repo.pulls or backfilling)):
        _list_whole_again(state)


def _follow_lists(repo: _Repository) -> None:
    """Record the item's ignore lists by their digest, and take up the stored issues an
    earlier turn found them leaving out that no turn retired yet (`_ruled_before`). Once
    the repository has a stamp, a change of the lists changed every issue's revision: a
    full listing of it starts afresh, so each issue is written again under the lists as
    they are now, and judged again before any is retired by them. A listing from no stamp
    names every issue anyway."""
    state = repo.state
    if str(state.get("ignore_digest") or "") != repo.digest:
        state["ignore_digest"] = repo.digest
        state.pop("ruled", None)
        _list_whole_again(state)
    repo.ruled_before = _ruled_before(repo)


def _ruled_before(repo: _Repository) -> set[str]:
    """The stored issues the repository's `ruled` names, by number with their copy's
    revision when a turn found an ignore list leaving them out, whose copy still has that
    revision: one written again since, as a build that does not read `ruled` writes an
    issue no longer left out, is left out no longer."""
    ruled = repo.state.get("ruled")
    found: set[str] = set()
    for number, revision in ruled.items() if isinstance(ruled, dict) else ():
        file_id = github.file_id(repo.key, number)
        copy = repo.copies.get(file_id)
        if copy is not None and copy["source_revision"] == revision:
            found.add(file_id)
    return found


def _list_whole_again(state: dict[str, Any]) -> None:
    """Once the repository has a stamp, a full listing of it starts afresh: a first
    listing still under way named its earlier items as they were read then. A listing
    from no stamp names every item anyway."""
    if sync.valid_stamp(str(state.get("stamp") or "")):
        _list_again(state)
        state.pop("first_listing_at", None)


def _follow_pulls(repo: _Repository) -> None:
    """The repository's `pulls_status`, and what the turn does with its pull requests: it
    reads them (`repo.pulls`) once its item sets `pulls` and the installation reads them,
    and reads `missing_permission`, keeping the stored ones as they are, when the
    installation does not. The first turn that reads them lists the repository whole
    (`_list_whole_again`), so the earlier ones are written too: `backfilling` until a
    listing that names every item ends (`_listed_whole`). An item that does not set
    `pulls` leaves its stored ones to retirement by rule (`unwanted`)."""
    state = repo.state
    if not github.takes_pulls(repo.item):
        state["pulls_status"] = ""
        repo.unwanted = repo.pull_ids
        return
    if not repo.pulls:
        state["pulls_status"] = "missing_permission"
        return
    if state.get("pulls_status") not in ("ok", *BACKFILL_STATUSES):
        state["pulls_status"] = "backfilling"
        _list_whole_again(state)


def _follow_ids(repo: _Repository) -> None:
    """A repository holding an issue stored before documents carried GitHub's node id is
    listed whole once (`ids_status` `backfilling` until that listing ends), and each
    listing fetches such an issue again (`_entry`), so its copy gets the id."""
    state = repo.state
    if state.get("ids_status"):
        return
    lacking = any(
        not c.get("document_id") and f not in repo.pull_ids for f, c in repo.copies.items()
    )
    state["ids_status"] = "backfilling" if lacking else "ok"
    if lacking:
        _list_whole_again(state)


def _pulls_of(copies: Mapping[str, Mapping[str, str]]) -> frozenset[str]:
    """The file ids of the pull requests among a repository's stored `copies`."""
    return frozenset(f for f, c in copies.items() if github.is_pull(str(c.get("source_uri") or "")))


def _follow_request(state: dict[str, Any], detail: Mapping[str, Any]) -> None:
    """Start the repository's full listing under way again from its first issue when a full
    sync was asked for after it began: the pages it listed were read before the request."""
    if state.get("phase") != LISTING or not detail.get("full"):
        return
    asked = parse_iso_aware(detail.get("requested_at"))
    begun = parse_iso_aware(state.get("full_started_at"))
    if asked is not None and begun is not None and begun < asked:
        _list_again(state)


def _list_again(state: dict[str, Any]) -> None:
    """A full listing of the repository is due, from its first issue."""
    state.update(phase=LISTING, full_since="")
    state.pop("full_started_at", None)


def _asked_after(detail: Mapping[str, Any], at: Any) -> bool:
    """Whether a full sync waits that was asked for after `at`, or at a time not known."""
    if not detail.get("full"):
        return False
    asked, done = parse_iso_aware(detail.get("requested_at")), parse_iso_aware(at)
    return asked is None or done is None or done < asked


def _full_due(state: Mapping[str, Any], detail: Mapping[str, Any], *, released: bool) -> bool:
    """Whether the repository is listed whole this turn, after its changes: a full listing
    of it is due or under way (its ignore lists changed, or one did not reach its end), a
    held issue of it was `released`, a full sync was asked for after its last full listing
    began, or that one is older than the full interval (`sync.full_due`)."""
    if state.get("phase") == LISTING or released:
        return True
    last = str(state.get("full_listed_at") or "")
    return _asked_after(detail, last) or sync.full_due({"full_listed_at": last})


async def _repository(
    src: KnowledgeSource,
    inst: Installation,
    installed: _Installed,
    repo: _Repository,
    stored: Mapping[str, dict[str, str]],
    run: sync.Pass,
    result: sync.TurnResult,
    *,
    detail: Mapping[str, Any],
    released: bool,
) -> bool:
    """Read one repository: its changed issues, every one of them when a full listing is
    due (`_read`), then its sweep while one is under way (`_sweep`); False when the turn
    must stop. A repository the turn decided on without a page of its listings sticking
    is no longer `stuck`: it was not read, or its listings passed or failed otherwise."""
    readable = await _access(src, inst, installed, repo, result)
    if readable is None:
        return False
    if not readable:
        repo.state.pop("stuck", None)
        return True
    listed = await _read(src, inst, repo, stored, run, result, detail=detail, released=released)
    if listed is not None and not repo.stuck:
        repo.state.pop("stuck", None)
    if listed and repo.state.get("phase") == SWEEP:
        return await _sweep(inst, repo, run, result)
    return listed is not None


async def _read(
    src: KnowledgeSource,
    inst: Installation,
    repo: _Repository,
    stored: Mapping[str, dict[str, str]],
    run: sync.Pass,
    result: sync.TurnResult,
    *,
    detail: Mapping[str, Any],
    released: bool,
) -> bool | None:
    """List and write one repository's changed issues, then every one of them when a full
    listing is due (`_full_due`: `detail` is the source's sync state, `released` whether a
    held issue of the repository was): True once its listings reached their end, False
    when one failed or an issue waits, None when the turn must stop."""
    state = repo.state
    _follow_request(state, detail)
    if full := _full_due(state, detail, released=released):
        # Before the listing of changes, which may name a given-up issue first.
        _retry_given_up(repo, result)
        # Due until it reaches its end: a listing of changes that waits or stops before it
        # leaves it for a later turn, though this one may settle the request that asked.
        state["phase"] = LISTING
    started = utc_now()
    if not sync.valid_stamp(str(state.get("stamp") or "")):
        # A listing from no stamp names every issue that was there at its start once it
        # reaches its end, however many turns it takes.
        state["first_listing_at"] = started.isoformat()
    ended = await _listing(src, inst, repo, stored, run, result, "stamp", started)
    if not ended:
        return ended
    state["listed_at"] = repo.listed_at = started.isoformat()
    if first := state.pop("first_listing_at", ""):
        _listed_whole(state, first)
        # It was the full listing, unless a full sync was asked for after it began.
        if not _asked_after(detail, first):
            return True
    elif not full:
        return True
    # Its start, kept over the turns it takes: what it names is as of then.
    begun = str(state.get("full_started_at") or "") or utc_now().isoformat()
    state.update(phase=LISTING, full_started_at=begun)
    ended = await _listing(src, inst, repo, stored, run, result, "full_since", utc_now())
    if ended:
        _listed_whole(state, begun)
    return ended


async def _listing(
    src: KnowledgeSource,
    inst: Installation,
    repo: _Repository,
    stored: Mapping[str, dict[str, str]],
    run: sync.Pass,
    result: sync.TurnResult,
    cursor: str,
    started: datetime,
) -> bool | None:
    """List the repository's issues from the stamp its state holds under `cursor` ('' or
    none: from the first), every page: True once the last page was handled with no issue
    waiting, False when the listing failed or an issue waits, None when the turn must stop.
    After each page whose issues were all handled the cursor moves (`_stamp`), held below
    the change of the listing's first issue that waits."""
    stamp = str(repo.state.get(cursor) or "")
    floor = stamp if sync.valid_stamp(stamp) else ""
    since, url, size = floor, "", github_issues.PAGE_SIZES[0]
    # The size a page is asked at: the API's ceiling, or the size a failing page answered
    # at once asked smaller, which the listing keeps.
    limit = size
    reached: datetime | None = None  # the latest change a page of this listing reached
    repo.held_at = ""
    unnamed = _recorded_since(repo.key, result, floor)
    handled = 0  # the pages of this listing whose issues were all handled
    while True:
        if bound := run.cut_by():
            # Checked before each page: a page of unchanged issues fetches nothing, so no
            # `sync.sync_item` meets the bound. The cursor holds the last whole page.
            result.mark(sync.TurnMark.PASS_BOUND, bound=bound)
            return None
        try:
            page, answered = await page_step.fetch_stepping(
                functools.partial(_issue_page, inst, repo.key, since, url),
                size=size,
                policy=_step_policy(run, result),
                position=f"page {handled + 1}",
                transient=github_issues.transient,
            )
        except github_issues.TooLarge:
            if not (size := github_issues.smaller_page(size)):
                return _no_access(result, repo, "too_large")
            url = ""  # the same page again, from where it started, smaller
            continue
        except page_step.PageStuck as e:
            return _stuck(src, result, repo, cursor, e)
        except github_issues.RateLimited:
            _limited(result, repo.state)
            return None
        except github_issues.CredentialRefused as e:
            result.fail("credential_invalid", sync.client_error(e))
            return None
        except github_issues.VendorError as e:
            # This repository's listing failed: its cursor stays, the others are read.
            return _no_access(result, repo, _reason(e))
        if answered < size:
            size = limit = answered
        for entry in (*page.issues, *(page.pulls if repo.pulls else ())):
            if not await _entry(src, inst, repo, entry, stored, run, result):
                return None
        handled += 1
        if _stuck_of(repo.state, cursor) is not None:
            # The page this listing was stuck at answered: one that sticks later is new.
            del repo.state["stuck"]
        _forget_passed(repo, result, unnamed, page.newest if page.next_url else "")
        if newest := repo.held_at or page.newest:
            repo.state[cursor] = _stamp(newest, started, floor)
        if not page.next_url:
            # Every issue changed since the earlier turns' listings is named.
            repo.caught_up = True
            return not repo.held_at
        # The next page is asked from the second before this one's latest change: a next
        # link pages by offset, and an issue changed since this page was asked moves to
        # the end of the order, so the link would pass over the issue after this page.
        # The link is followed only when this page reached no later change than the one
        # before it, a run of changes in one second longer than a page. A smaller page
        # was asked for the request that passed the byte bound alone: the next one asks
        # a full page again, or the size a failing page stepped down to.
        newest_at = parse_iso_aware(page.newest)
        if newest_at is not None and (reached is None or newest_at > reached):
            since, url, reached = sync.stamp_of(newest_at - _PAGE_OVERLAP), "", newest_at
            size = limit
        else:
            url = page.next_url


async def _issue_page(
    inst: Installation, key: str, since: str, url: str, size: int
) -> github_issues.IssuePage:
    """`github_issues.issue_page` with the page size last, as `page_step` asks a page."""
    return await github_issues.issue_page(inst, key, since=since, url=url, per_page=size)


def _step_policy(run: sync.Pass, result: sync.TurnResult) -> page_step.StepPolicy:
    """How this turn asks a failing page again: as the operator's settings say, with no
    try starting once the pass starts no more work, so a try's request timeout ends inside
    the share of the pass kept past that point, before the pass's deadline. Once a page of
    the turn is stuck (`TurnResult.page_stuck`), each later page is asked once: a code host
    that fails every page costs the turn one step-down, not one a repository and issue."""
    if result.page_stuck:
        return page_step.ONCE
    return page_step.policy_from_settings(until=run.budget.stop_after)


def _listed_whole(state: dict[str, Any], started: str) -> None:
    """A listing that started at `started` named every issue of the repository: its sweep
    of the stored issues the listing did not name starts from the first, and a backfill
    that waited for such a listing is done."""
    state.update(phase=SWEEP, full_since="", full_listed_at=started, swept_after=0)
    state.pop("full_started_at", None)
    for key in _BACKFILL_KEYS:
        if state.get(key) in BACKFILL_STATUSES:
            state[key] = "ok"


async def _sweep(
    inst: Installation, repo: _Repository, run: sync.Pass, result: sync.TurnResult
) -> bool:
    """Ask whether each stored issue of the repository the turn's listings did not name
    still exists, `github_issues.EXIST_BATCH` at a time in number order from the sweep's
    cursor: one GitHub answers missing for becomes a candidate its own lookup decides
    (`_Lookups`). A batch that fails drops the repository's candidates of the turn, and the
    turn reads the other repositories; a rate limit, a refused credential or the pass bound
    ends the turn (False). The cursor moves once the turn ends (`_swept`). Its stored pull
    requests are never asked: GitHub neither deletes nor transfers one."""
    after = _number(repo.state.get("swept_after"))
    numbers = sorted(
        n
        for f in repo.copies
        if (n := _number_of(f)) > after and f not in repo.handled and f not in repo.pull_ids
    )
    sweep = repo.sweep = _Swept(clean=after, reached=after)
    for batch in itertools.batched(numbers, github_issues.EXIST_BATCH):
        if bound := run.cut_by():
            result.mark(sync.TurnMark.PASS_BOUND, bound=bound)
            return False
        try:
            found = await github_issues.exist(inst, repo.key, batch)
        except github_issues.RateLimited:
            _dropped(repo)
            _limited(result, repo.state)
            return False
        except github_issues.CredentialRefused as e:
            _dropped(repo)
            result.fail("credential_invalid", sync.client_error(e))
            return False
        except github_issues.VendorError as e:
            # A batch reads whole or not at all: none of the turn's answers retires.
            _dropped(repo)
            repo.counts["sweep_failed"] += 1
            log.warning(
                "knowledge_source_sync: github source sweep of %s failed: %s",
                repo.key,
                sync.client_error(e),
            )
            return True
        missing = [github.file_id(repo.key, n) for n in batch if not found.get(n)]
        if not missing and not repo.lookups:
            sweep.clean = batch[-1]
        repo.lookups.extend(missing)
        sweep.reached = batch[-1]
    sweep.ended = True
    return True


def _dropped(repo: _Repository) -> None:
    """The repository's sweep candidates of the turn are dropped: its cursor stays before
    the first of them."""
    repo.lookups.clear()
    if repo.sweep is not None:
        repo.sweep.reached, repo.sweep.ended = repo.sweep.clean, False


def _swept(repo: _Repository, decided: Collection[str]) -> None:
    """Move the repository's sweep cursor after the turn: past every batch asked once the
    turn's retirement `decided` each of its candidates, else only before the first of
    them, so a candidate the turn did not decide is asked again. A sweep past its last
    batch ends."""
    sweep = repo.sweep
    if sweep is None:
        return
    if all(f in decided for f in repo.lookups):
        reached, ended = sweep.reached, sweep.ended
    else:
        reached, ended = sweep.clean, False
    if ended:
        repo.state.update(phase="", full_since="")
        repo.state.pop("swept_after", None)
    else:
        repo.state["swept_after"] = reached


def _retired(
    candidates: Collection[str],
    by_repo: Mapping[str, Mapping[str, dict[str, str]]],
    touched: Collection[str],
) -> set[str]:
    """The candidates the turn's retirement removed: none is written on the turn that
    names it, so each whose address the turn `touched` is one `retire_absent` retired."""
    return {f for f in candidates if by_repo[_repository_of(f)][f]["source_uri"] in touched}


def _unnamed_left(
    states: dict[str, Any],
    named: Collection[str],
    by_repo: Mapping[str, Mapping[str, dict[str, str]]],
    stored: Collection[str],
    retired: Collection[str],
) -> None:
    """The documents each repository no longer an item (`named`) still holds, its issues
    and its pull requests: its entry goes once none is left (`_forget_unnamed`)."""
    for key in states.keys() - named:
        states[key]["documents"] = _documents_left(by_repo[key], stored, retired)
        states[key]["pull_documents"] = _documents_left(_pulls_of(by_repo[key]), stored, retired)


def _documents_left(
    copies: Collection[str], stored: Collection[str], retired: Collection[str]
) -> int:
    """How many of a repository's `copies` the turn read searchable (`stored`) and did
    not retire."""
    return sum(f in stored and f not in retired for f in copies)


def _settled(
    src: KnowledgeSource,
    repo: _Repository,
    decided: Collection[str],
    retired: Collection[str],
    stored: Collection[str],
) -> None:
    """The repository after the turn's retirement: its sweep's cursor (`_swept`), the
    ignored issues left (`_rules_left`), its stored copies and pull requests among them
    (those it read and did not retire, and those it wrote new), whether a rate limit
    holds a backfill (`deferred`), the start of its last listing of changes that read its
    pull requests with no backfill under way (`pulls_listed_at`), the listing cursors it
    leaves (`CURSORS_LEFT`) and its log line."""
    _swept(repo, decided)
    _rules_left(repo, decided)
    if count := sum(f in retired for f in repo.copies):
        repo.counts["retired"] = count
    state = repo.state
    new_documents = sum(f not in stored for f in repo.written)
    state["documents"] = _documents_left(repo.copies, stored, retired) + new_documents
    new_pulls = sum(f not in stored for f in repo.written_pulls)
    state["pull_documents"] = _documents_left(repo.pull_ids, stored, retired) + new_pulls
    limited = state.get("status") == "rate_limited"
    for key in _BACKFILL_KEYS:
        if state.get(key) in BACKFILL_STATUSES:
            state[key] = "deferred" if limited else "backfilling"
    if repo.listed_at and repo.pulls and state.get("pulls_status") == "ok":
        # Every change of its pull requests before it is in their copies (`synced_at`).
        state["pulls_listed_at"] = repo.listed_at
    state[CURSORS_LEFT] = _cursors(state)
    _logged(src, repo)


def _rules_left(repo: _Repository, decided: Collection[str]) -> None:
    """Keep the repository's stored issues an ignore list leaves out that the turn's
    retirement has not `decided` (`ruled`, each issue's number with its copy's revision):
    the listing that named them moved on, so a later turn retires them from there, as long
    as the copy is unchanged and no listing names the issue again outside the lists."""
    left = sorted((f for f in repo.ruled | repo.ruled_before if f not in decided), key=_number_of)
    if left:
        repo.state["ruled"] = {str(_number_of(f)): repo.copies[f]["source_revision"] for f in left}
    else:
        repo.state.pop("ruled", None)


def _number(value: Any) -> int:
    """A count or issue number of the repository's state; 0 for anything else."""
    return value if type(value) is int and value > 0 else 0


def _number_of(file_id: str) -> int:
    """The issue number of a file id (`<owner>/<name>#<number>`); 0 for any other."""
    number = file_id.rpartition("#")[2]
    return int(number) if number.isascii() and number.isdigit() else 0


def _retry_given_up(repo: _Repository, result: sync.TurnResult) -> None:
    """In a turn that lists the repository whole: each of its issues given up on its
    revision gets one more try, once per completed full listing of it, as
    `sync.start_waits` grants a source's, so a full listing that keeps being cut does not
    fetch them every turn."""
    listed = str(repo.state.get("full_listed_at") or "")
    if repo.state.get("retry_granted_for") == listed:
        return
    repo.state["retry_granted_for"] = listed
    sync.grant_retries(result, lambda file_id, _reason: _repository_of(file_id) == repo.key)


def _recorded_since(key: str, result: sync.TurnResult, since: str) -> dict[str, datetime]:
    """The repository's waiting issues and held writes recorded at a change at or after
    `since` ('' for any), by file id: those a listing from `since` names again."""
    low = parse_iso_aware(since) if since else None
    revisions = {k: w[0] for k, w in result.waits.items() if isinstance(w, list) and w}
    revisions.update((k, r.get("revision")) for k, r in result.checks_held.items())
    found: dict[str, datetime] = {}
    for file_id, revision in revisions.items():
        at = parse_iso_aware(str(revision or "").partition("#")[0])
        if _repository_of(file_id) == key and at is not None and (low is None or at >= low):
            found[file_id] = at
    return found


def _forget_passed(
    repo: _Repository, result: sync.TurnResult, unnamed: dict[str, datetime], upto: str
) -> None:
    """After a page whose issues were all handled: each of `unnamed` recorded at a change
    before the page's latest (`upto`; '' on the last page: every one) was passed over.
    Unless the turn handled its issue, that issue was deleted, transferred or can no longer
    be read, or changed and is listed later at its new change: its wait and held write are
    dropped, so no listing is asked for it again."""
    end = parse_iso_aware(upto) if upto else None
    passed = [k for k, at in unnamed.items() if end is None or at < end]
    for file_id in passed:
        del unnamed[file_id]
    sync.forget_files(result, [k for k in passed if k not in repo.handled])


async def _access(
    src: KnowledgeSource,
    inst: Installation,
    installed: _Installed,
    repo: _Repository,
    result: sync.TurnResult,
) -> bool | None:
    """Whether the turn reads the repository: True (it is `ok` unless its listing fails),
    False (it is skipped this turn: `no_access` with the reason, which fails the turn, or
    `withdrawn_pending`) or None (a rate limit or a refused credential ended the turn). One
    the installation lists is read, and so is one GitHub answers the token for, which a
    list that stopped early may have missed; a private one only once a person attested it.
    One a complete list lacks though it was installed, or that GitHub no longer answers for
    though it was read, is withdrawn (`_withdrawn`); one GitHub lists under another name by
    its id was renamed, and the item names the old one."""
    state = repo.state
    known = github.repo_id_of(state)
    found = installed.by_name.get(repo.key)
    renamed = installed.by_id.get(known) if found is None and known is not None else None
    if renamed is not None:
        state.update(in_installation="1", withdrawn_listings=0)
        return _no_access(result, repo, f"renamed: {renamed.full_name}")
    if found is not None:
        state["in_installation"] = "1"
    elif installed.complete and state.get("in_installation") == "1":
        return _withdrawn(repo, counting=installed.counting)
    elif state.get("status") == WITHDRAWN and not installed.counting:
        return False  # asked again at the next whole list
    else:
        try:
            found = await github_issues.repository(inst, repo.key)
        except github_issues.RateLimited:
            _limited(result, state)
            return None
        except github_issues.CredentialRefused as e:
            result.fail("credential_invalid", sync.client_error(e))
            return None
        except github_issues.NotFound:
            if installed.complete and known is not None:
                return _withdrawn(repo, counting=installed.counting)
            return _no_access(result, repo, "http_404")
        except github_issues.VendorError as e:
            return _no_access(result, repo, _reason(e))
    if _number(state.get("withdrawn_listings")) >= WITHDRAWN_AFTER:
        # Its issues were retired: every one is written again.
        _list_again(state)
    state.update(repo_id=found.repo_id, private=found.private, withdrawn_listings=0)
    # A stored attestation covers the private repositories it was given for, by GitHub's
    # id: never one that turned private, or was made again, since. A fresh read applies
    # the same rule to what the state records (`github.readable_id`).
    if found.private and found.repo_id not in github.attested_ids(src.kind_options):
        return _no_access(result, repo, github.PRIVATE_UNATTESTED)
    # Read this turn: what an earlier turn's failure or rate limit said no longer holds.
    state.update(status="ok", status_reason="", reset_at="")
    return True


def _withdrawn(repo: _Repository, *, counting: bool) -> bool:
    """The repository left the installation, or GitHub no longer answers for it: it is
    `withdrawn_pending`, and a whole list of the installation (`counting`) counts it once.
    At WITHDRAWN_AFTER counts its stored issues are retired (`_candidates`). False, as
    `_access` answers a skipped repository; the turn does not fail."""
    count = _number(repo.state.get("withdrawn_listings"))
    if counting:
        count = min(count + 1, WITHDRAWN_AFTER)
    repo.state.update(
        status=WITHDRAWN, status_reason="withdrawn", reset_at="", withdrawn_listings=count
    )
    return False


def _reason(e: github_issues.VendorError) -> str:
    """Why a request for a repository failed, as its state names it: `http_<status>` for
    an answered status, else what kept an answer from being read."""
    if isinstance(e, github_issues.Unreachable):
        return "unreachable"
    if isinstance(e, github_issues.TooLarge):
        return "too_large"
    return f"http_{e.status}" if e.status else "bad_answer"


def _no_access(result: sync.TurnResult, repo: _Repository, reason: str) -> bool:
    """The repository is not read on this turn: its state says why, and the turn fails
    naming it. False, as `_access` answers a skipped repository."""
    repo.state.update(status="no_access", status_reason=reason, reset_at="")
    result.fail("failed", f"no_access: {repo.key}")
    return False


def _stuck(
    src: KnowledgeSource,
    result: sync.TurnResult,
    repo: _Repository,
    cursor: str,
    e: page_step.PageStuck,
) -> bool:
    """A page of the repository's listing from the stamp under `cursor` still failed once
    asked smaller: the repository is `no_access` with the page's last status as its
    reason, keeps every issue handled before the page and the stamp of the last whole
    page, so its next listing starts with the page, and records how it is stuck (`stuck`:
    the listing, the size, the tries and the reason it set) and since when, the first
    turn's time kept while no page of that listing answers. The turn fails naming it, and
    asks its later pages once. False, as `_no_access` answers."""
    at = (_stuck_of(repo.state, cursor) or {}).get("at")
    reason = page_step.reason_of(e.status)
    repo.stuck = result.page_stuck = True
    repo.state["stuck"] = {
        "at": at if isinstance(at, str) and at else utc_now().isoformat(),
        "listing": cursor,
        "size": e.size,
        "tries": e.tries,
        "reason": reason,
    }
    repo.state.update(status="no_access", status_reason=reason, reset_at="")
    log.warning(
        "knowledge_source_sync: github source %s repository %s: page stuck at size %d after "
        "%d tries (status %d)",
        src.source_id,
        repo.key,
        e.size,
        e.tries,
        e.status,
    )
    result.fail("failed", f"listing_stuck: {repo.key} {e}")
    return False


def _stuck_of(state: Mapping[str, Any], cursor: str) -> Mapping[str, Any] | None:
    """The repository's `stuck` record when its listing from the stamp under `cursor` is
    the one stuck; None otherwise."""
    was = state.get("stuck")
    return was if isinstance(was, dict) and was.get("listing") == cursor else None


async def _entry(
    src: KnowledgeSource,
    inst: Installation,
    repo: _Repository,
    entry: dict[str, Any],
    stored: Mapping[str, dict[str, str]],
    run: sync.Pass,
    result: sync.TurnResult,
) -> bool:
    """Handle one listed issue or pull request through `sync.sync_item`; False when the
    turn must stop. An issue whose stored copy lacks the node id its entry gives is
    fetched again at an unchanged revision, so the copy gets it. One an ignored label
    keeps out is noted for the listing's unread record under that label."""
    n, title = int(entry["number"]), str(entry.get("title") or "")
    pull = "pull_request" in entry
    f = {
        "id": github.file_id(repo.key, n),
        "name": f"#{n} {title}",
        "modifiedTime": github.revision(str(entry["updated_at"]), repo.digest),
        "webViewLink": str(entry.get("html_url") or ""),
        "uri": (github.pull_address if pull else github.address)(repo.key, n),
    }
    if repo.handled.get(f["id"]) == f["modifiedTime"]:
        return True  # a full listing names what the turn's listing of changes handled
    repo.handled[f["id"]] = f["modifiedTime"]
    repo.ruled_before.discard(f["id"])  # named again: this listing decides it
    result.documents_seen += 1
    if why := github.ignored(entry, repo.item):
        repo.counts[f"ignored_{why}"] += 1
        if label := github.ignored_label(entry, repo.item):
            source_unread.note("ignored_label", f["uri"], rule_id=f"label:{label}")
        sync.forget_files(result, [f["id"]])  # never written while it is ignored
        if f["id"] in repo.copies:
            repo.ruled.add(f["id"])  # its stored copy is retired by the rule
        return True
    repo.ruled.discard(f["id"])  # left out no longer: written again, never retired
    meta = ItemMeta(
        item_id=f["id"],
        address=f["uri"],
        item_type=github.ITEM_TYPE,
        item_time=parse_iso_aware(entry["updated_at"]),
        title=f["name"],
    )
    prior = stored.get(f["id"])
    write = functools.partial(_fetch_and_write, src, inst, repo, entry, f, run, result)
    return await sync.sync_item(
        src,
        f,
        f["uri"],
        prior,
        run,
        result,
        write,
        refetch=bool(prior and entry.get("node_id") and not prior.get("document_id")),
        address_prefix=github.ADDRESS_ROOT,
        meta=meta,
    )


async def _fetch_and_write(
    src: KnowledgeSource,
    inst: Installation,
    repo: _Repository,
    entry: dict[str, Any],
    f: dict[str, Any],
    run: sync.Pass,
    result: sync.TurnResult,
) -> str:
    """Read one issue's comments, or one pull request, compose it and write it:
    `written`, `skipped`, `waiting`, `given_up`, `held` or `stop`, as `sync.sync_item`
    expects."""
    pull = "pull_request" in entry
    write = _write_pull if pull else _write
    out = await write(src, inst, repo, entry, f, run, result)
    repo.counts[f"pull_{out}" if pull else out] += 1
    if out == "waiting":
        # A page's pull requests come after its issues: the earliest change that waits.
        at = str(entry["updated_at"])
        repo.held_at = min(repo.held_at, at) if repo.held_at else at
    elif out == "written":
        repo.written.add(f["id"])
        if pull:
            repo.written_pulls.add(f["id"])
    return out


async def _write(
    src: KnowledgeSource,
    inst: Installation,
    repo: _Repository,
    entry: dict[str, Any],
    f: dict[str, Any],
    run: sync.Pass,
    result: sync.TurnResult,
) -> str:
    n = int(entry["number"])
    nodes: list[dict[str, Any]] = []
    total = 0
    node: dict[str, Any] = {}
    listed = entry.get("comments")
    # Its duplicate marks count only while its state reason is `duplicate`, and the pull
    # requests that close it are asked only of a repository whose pull requests are read.
    duplicates = entry.get("state_reason") == "duplicate"
    # An issue with no comment and no fact to ask costs no comment query.
    if type(listed) is not int or listed > 0 or duplicates or repo.pulls:
        try:
            nodes, total, node = await github_issues.issue_thread(
                inst,
                repo.key,
                n,
                max_bytes=DOCUMENT_MAX_BYTES,
                policy=_step_policy(run, result),
                duplicates=duplicates,
                pulls=repo.pulls,
            )
        except (page_step.PageStuck, github_issues.VendorError) as e:
            return _unread(e, repo, f, result, "comments_unread")
    record = github.record_of(entry, nodes, repo.key)
    composed = compose_issue(record, github.ignore_lists(record, repo.item), store_kind="github")
    if composed is None:
        # Only an ignored author or label drops an issue, and `_entry` passed those over.
        return sync.counted(result, False)
    unread = max(0, total - len(nodes))
    _count_dropped(repo.counts, composed)
    if composed.cut_comments or unread:
        result.comments_cut += 1
    doc = github.document(
        entry,
        composed,
        repo.key,
        digest=repo.digest,
        unread_comments=unread,
        facts=github.issue_facts(entry, node, repo.key),
    )
    await sync.require_current(src)
    try:
        return await _write_document(src, result, f, doc)
    except Exception as e:  # noqa: BLE001 — one issue's write must not stop the others
        log.warning("knowledge_source_sync: writing %s failed: %s", f["id"], e)
        return sync.wait(f, result, f"write_failed:{type(e).__name__}", type(e).__name__)


def _unread(
    e: page_step.PageStuck | github_issues.VendorError,
    repo: _Repository,
    f: dict[str, Any],
    result: sync.TurnResult,
    reason: str,
) -> str:
    """An item whose read failed with `e`, as the turn goes on from it. A page that still
    failed once asked smaller makes it wait unwritten, since a copy with fewer comments or
    reviews would replace the stored one: the wait holds the stamp below the item's
    change, the turn asks each later page once, and its detail is `e`'s text,
    Loom-written (the page, its size, its tries and its last status), with nothing of the
    answer. A rate limit and a refused credential stop the turn, an item GitHub no longer
    has or one past the byte bound is given up, and any other failure waits as `reason`."""
    if isinstance(e, page_step.PageStuck):
        result.page_stuck = True
        return sync.wait(f, result, "comments_stuck", str(e))
    if isinstance(e, github_issues.RateLimited):
        _limited(result, repo.state)
        return "stop"
    if isinstance(e, github_issues.CredentialRefused):
        result.fail("credential_invalid", sync.client_error(e))
        return "stop"
    if isinstance(e, github_issues.NotFound):
        return sync.give_up(f, result, "not_found")
    if isinstance(e, github_issues.TooLarge):
        return sync.give_up(f, result, "too_large")
    return sync.wait(f, result, reason, sync.client_error(e))


def _count_dropped(counts: Counter[str], composed: ComposedIssue) -> None:
    """The comments the composer left out of an item, by why, into its repository's counts."""
    for reason, count in composed.dropped.items():
        counts[f"dropped_{reason}"] += count


async def _write_document(
    src: KnowledgeSource, result: sync.TurnResult, f: dict[str, Any], doc: NativeDocument
) -> str:
    """Write an issue's or a pull request's document at `f`: `written` or `skipped` (the
    write found the address taken), `held` (a required suite holds the text) or
    `given_up` (the write refuses it), each recorded in `result`. Any other failure of the
    write goes on to the caller."""
    try:
        out = await native_write.write_native(src, doc)
    except ChecksRequiredError as e:
        return sync.hold_for_checks(f, result, e)
    except ValidationError as e:
        # The write refuses this item whatever the pass: it will not go through.
        code = e.to_detail().get("code") or "invalid"
        return sync.give_up(f, result, f"write_refused:{code}")
    return sync.counted(result, out == "written")


async def _write_pull(
    src: KnowledgeSource,
    inst: Installation,
    repo: _Repository,
    entry: dict[str, Any],
    f: dict[str, Any],
    run: sync.Pass,
    result: sync.TurnResult,
) -> str:
    """Read one pull request and write it (`write_pull`), each failure mapped as an
    issue's comment read and write map theirs."""
    try:
        d = github_pulls.detail_of(
            await github_issues.pull_detail(
                inst,
                repo.key,
                int(entry["number"]),
                max_bytes=DOCUMENT_MAX_BYTES,
                policy=_step_policy(run, result),
                commits_max=settings.knowledge_change_alias_commits_max,
            )
        )
    except (page_step.PageStuck, github_issues.VendorError) as e:
        return _unread(e, repo, f, result, "pull_unread")
    try:
        return await write_pull(src, result, repo.key, repo.item, f, d, counts=repo.counts)
    except sync.SourceGone:
        raise  # the registration is gone: the turn stops
    except Exception as e:  # noqa: BLE001 — one pull request's write must not stop the others
        log.warning("knowledge_source_sync: writing %s failed: %s", f["id"], e)
        return sync.wait(f, result, f"write_failed:{type(e).__name__}", type(e).__name__)


async def write_pull(
    src: KnowledgeSource,
    result: sync.TurnResult,
    key: str,
    item: Mapping[str, Any],
    f: dict[str, Any],
    d: github_pulls.PullDetail,
    *,
    unless_digest: str = "",
    counts: Counter[str] | None = None,
    read_rest: Callable[[], Awaitable[github_pulls.PullDetail]] | None = None,
) -> str:
    """Compose the pull request `d` of repository `key` under its `item`'s ignore lists and
    write it at `f`'s revision (`_write_document`), the registration read again first, or
    answer `skipped` when an ignore list leaves it out; `unchanged`, reading and writing
    nothing more, when its composed text has the SHA-256 `unless_digest`. The comments the
    composer left out go into `counts`, the repository's of a turn. `read_rest` reads what
    `d` left out of the pull request (its earlier commits) only once it is to be written,
    so a check that writes nothing asks GitHub no more. SourceGone once the source is no
    longer active; any other failure of the write, or of `read_rest`, goes on to the
    caller."""
    record = github_pulls.pull_record_of(d, key)
    composed = compose_issue(record, github.ignore_lists(record, item), store_kind="github")
    if composed is None:
        return sync.counted(result, False)
    if counts is not None:
        _count_dropped(counts, composed)
    if unless_digest and github_pulls.text_digest(composed.text) == unless_digest:
        return "unchanged"
    if read_rest is not None:
        d = await read_rest()
    doc = github_pulls.pull_document(
        d,
        composed,
        key,
        revision=str(f["modifiedTime"]),
        commits_max=settings.knowledge_change_alias_commits_max,
    )
    if composed.cut_comments or d.unread:
        result.comments_cut += 1
    await sync.require_current(src)
    out = await _write_document(src, result, f, doc)
    if out == "written":
        record_change_request_written()
    return out


def _stamp(newest: str, started: datetime, since: str) -> str:
    """Where the repository's next listing starts after a whole page: the page's latest
    change less the margin, never past the listing's start less the margin and never
    before where this listing started."""
    seen = parse_iso_aware(newest) or started
    at = sync.stamp_of(min(seen, started) - timedelta(seconds=sync.STAMP_SKEW_S))
    return max(at, since)


def _limited(result: sync.TurnResult, state: dict[str, Any] | None = None) -> None:
    """The turn ends rate limited; the repository being read shows when the budget lets
    its next request out."""
    result.fail("rate_limited", "rate_limited")
    if state is not None:
        scope = upstream_draw.current()
        state["status"] = "rate_limited"
        state["reset_at"] = sync_health.paused_text(scope.paused_until if scope else None)


def _candidates(
    read: Iterable[_Repository],
    states: Mapping[str, Mapping[str, Any]],
    named: Collection[str],
    by_repo: Mapping[str, Mapping[str, dict[str, str]]],
    *,
    lookups: bool,
) -> dict[str, Why]:
    """The stored issues the turn retires, by file id, and why: every copy of a repository
    no longer an item, or withdrawn WITHDRAWN_AFTER times (`scope`); each one an ignore
    list leaves out, and each pull request of an item that does not set `pulls`, unless
    its repository is `no_access` or withdrawn on this turn, which retires nothing of it,
    and one an earlier turn found left out only once a listing of this turn reached its
    end without naming it again (`rule`); and with `lookups`, each one a sweep found
    missing (`lookup`), which its own lookup decides."""
    candidates: dict[str, Why] = {}
    for key, copies in by_repo.items():
        state = states.get(key) or {}
        withdrawn = state.get("status") == WITHDRAWN and (
            _number(state.get("withdrawn_listings")) >= WITHDRAWN_AFTER
        )
        if key not in named or withdrawn:
            candidates.update(dict.fromkeys(copies, "scope"))
    for repo in read:
        if repo.state.get("status") not in ("no_access", WITHDRAWN):
            candidates.update(dict.fromkeys(repo.ruled | repo.unwanted, "rule"))
            if repo.caught_up:
                candidates.update(dict.fromkeys(repo.ruled_before, "rule"))
        if lookups:
            candidates.update(dict.fromkeys(repo.lookups, "lookup"))
    return candidates


async def _retire(
    src: KnowledgeSource,
    run: sync.Pass,
    result: sync.TurnResult,
    candidates: Mapping[str, Why],
    read: Iterable[_Repository],
    by_repo: Mapping[str, Mapping[str, dict[str, str]]],
    *,
    inst: Installation,
    states: Mapping[str, dict[str, Any]],
) -> Collection[str]:
    """Retire the turn's `candidates` through `sync.retire_absent`, each recorded with its
    own mechanism, a rule's and a scope's before any a lookup decides, so a stop a lookup
    meets leaves none of them undecided. The stored issues the turn listed are passed as
    listed, also on a turn with no candidate, so a deferred one listed again has its
    record cancelled; one an ignore list leaves out is never listed, so a deferral of its
    rule's retirement stays while its repository retires nothing. No other copy is judged.
    Answers the candidates decided: every one once `retire_absent` decided all it judged,
    else those it had answered."""
    listed = [
        copy
        for repo in read
        for f in repo.handled
        if f not in candidates and f not in repo.ruled and (copy := repo.copies.get(f))
    ]
    if not (candidates or listed) or result.hold_stops:
        return ()  # nothing to judge, or a dependency holds the turn: the next one judges
    if bound := run.cut_by():
        if candidates:
            result.mark(sync.TurnMark.PASS_BOUND, bound=bound)
        return ()
    ordered = sorted(candidates, key=lambda f: (candidates[f] == "lookup", f))
    lookups = _Lookups(inst, states, result, candidates)
    removed, deferred = result.removed, result.deferred
    undecided = await sync.retire_absent(
        src,
        {copy["file_id"]: copy["source_uri"] for copy in listed},
        lookups.gone,
        run,
        result,
        copies=[by_repo[_repository_of(f)][f] for f in ordered] + listed,
        mechanism_of=lambda f: _MECHANISM[candidates[f]],
    )
    if candidates:
        log.info(
            "knowledge_source_sync: github source %s retirement: %s retired=%d deferred=%d "
            "lookups: %s",
            src.source_id,
            " ".join(f"{k}={v}" for k, v in sorted(Counter(candidates.values()).items())),
            result.removed - removed,
            result.deferred - deferred,
            " ".join(f"{k}={v}" for k, v in sorted(lookups.answers.items())) or "none",
        )
    return lookups.decided if undecided else candidates.keys()


@dataclass
class _Lookups:
    """Whether each retirement candidate is gone, as `sync.retire_absent` asks: a rule's
    or a scope's is; a sweep's only when its own lookup answers it deleted or moved to
    another repository. The candidates answered are `decided`, and the lookups' answers
    are counted for the log line."""

    inst: Installation
    states: Mapping[str, dict[str, Any]]
    result: sync.TurnResult
    candidates: Mapping[str, Why]
    decided: set[str] = field(default_factory=set)
    answers: Counter[str] = field(default_factory=Counter)

    async def gone(self, file_id: str) -> bool | None:
        answer = await self._answer(file_id)
        if answer is not None:
            self.decided.add(file_id)
        return answer

    async def _answer(self, file_id: str) -> bool | None:
        why = self.candidates.get(file_id)
        if why is None:
            return False  # not a candidate: no evidence
        if why != "lookup":
            return True  # the item's lists or the source's items asked for it
        key, number = _repository_of(file_id), _number_of(file_id)
        repo_id = github.repo_id_of(self.states.get(key) or {})
        if repo_id is None or not number:
            self.answers["unknown"] += 1
            return False  # no id to tell a transfer from a rename by: no evidence
        try:
            found = await github_issues.lookup(self.inst, key, number, repo_id=repo_id)
        except github_issues.RateLimited:
            _limited(self.result, self.states.get(key))
            return None
        except github_issues.CredentialRefused as e:
            self.result.fail("credential_invalid", sync.client_error(e))
            return None
        except github_issues.VendorError:
            self.answers["failed"] += 1
            return False  # a lookup that fails is no evidence
        self.answers[found.outcome] += 1
        return found.outcome in ("gone", "moved")


def _repository_of(file_id: str) -> str:
    """The `<owner>/<name>` of an issue's file id (`<owner>/<name>#<number>`)."""
    return file_id.rpartition("#")[0]


def _unreadable(keys: Iterable[str], states: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The items whose repository's state is `no_access`, by name, NO_ACCESS_SHOWN at most."""
    found = sorted(k for k in keys if (states.get(k) or {}).get("status") == "no_access")
    return found[:NO_ACCESS_SHOWN]


def _logged(src: KnowledgeSource, repo: _Repository) -> None:
    """One line a repository a turn: counts and its status, never a title or a body."""
    log.info(
        "knowledge_source_sync: github source %s repository %s: %s status=%s pulls=%s",
        src.source_id,
        repo.key,
        " ".join(f"{k}={v}" for k, v in sorted(repo.counts.items())) or "nothing",
        repo.state.get("status") or "-",
        repo.state.get("pulls_status") or "-",
    )


__all__ = [
    "INSTALLATION_LISTED",
    "NEXT",
    "REPOSITORIES",
    "application",
    "turn",
    "write_pull",
]
