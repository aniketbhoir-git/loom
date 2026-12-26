"""`knowledge.reports.*`: problem reports about memory claims and document passages.

A reporter says a memory claim or a document is incorrect or outdated, or that knowledge
is missing. Maintainers (namespace admins) take a report, ask for evidence, resolve it
with the revision that corrected the target, or dismiss it with a reason. A report with
no target is resolved by naming the memory or document that holds the knowledge, and can
name the search that found nothing usable, which is stored as its caller's account. A report
never edits its target. The reporter is the person the token stands for (`token_person`),
never a body field, so a user erasure finds their reports. Every get checks that the
caller can read the target now; a report whose target the caller cannot read hides the
words written about it. A removal request (kind `remove`) is filed and finished in
`server.knowledge.app.removal_requests`. A person's `wrong` label on an assistant answer
files review drafts about the items the answer cited (`file_answer_drafts`), under the
server's own actor with the labeler as reporter. Rules live in
`server.knowledge.domain.reports`, statements in `server.knowledge.store.reports`
(docs/architecture/knowledge-reports.md).

ClickHouse-only writes a report's next version under its claim, one writer at a time.
Under the Postgres authority a report is a Postgres head written with no claim: a filing
inserts it, and every change replaces it at the version it read, so a change that finds the
head moved reads it again and decides again (`turn`, `write_version`, `rereading`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, NamedTuple, NoReturn

from server.assistant.domain.feedback import CitedItem, answer_problem
from server.auth import machines
from server.core import ch, label_scope, pg
from server.core.datetimes import naive_utc_now
from server.core.errors import (
    AuthInsufficientError,
    BackendUnavailableError,
    ErasureRunningError,
    NotFoundError,
    OverloadedError,
    PreconditionFailedError,
    ValidationError,
)
from server.core.repo_base import _CHClient
from server.identity.app import policy_gate
from server.knowledge.api.models_reports import (
    KnowledgeReport,
    KnowledgeReportDetail,
    KnowledgeReportSearchServed,
    KnowledgeReportsEvidenceInput,
    KnowledgeReportsEvidenceOutput,
    KnowledgeReportsGetInput,
    KnowledgeReportsGetOutput,
    KnowledgeReportsListInput,
    KnowledgeReportsListOutput,
    KnowledgeReportsSubmitInput,
    KnowledgeReportsSubmitOutput,
    KnowledgeReportsUpdateInput,
    KnowledgeReportsUpdateOutput,
    KnowledgeReportTarget,
    RemovalItemWire,
    ResolutionActionWire,
)
from server.knowledge.app import document_state, record_writes, report_refs
from server.knowledge.domain import reports as rules
from server.knowledge.store import pg_reports
from server.knowledge.store import reports as reports_store
from server.memory.domain.provenance import ANSWER_FEEDBACK_ACTOR
from server.memory.domain.temporal_sql import SERVED_STATUSES
from server.observability import degradations

if TYPE_CHECKING:
    from server.memory.app.handlers import ReadableRow

log = logging.getLogger(__name__)

# The migration that adds loom.knowledge_reports; an older replica's erasure saga has no
# step for it, so no report is written while one serves in any deployment kind.
REPORTS_MIGRATION = 137  # tests/unit/test_knowledge_reports.py ties it to the file
# The migration that adds a reference's columns. An older replica writes a report's next
# version without them, so no reference is written while one serves.
REFERENCE_MIGRATION = 149  # tests/unit/test_knowledge_reports.py ties it to the file
# The migration that adds the search column. An older replica writes a report's next
# version without it, so no search reference is stored while one serves.
SEARCH_MIGRATION = 192  # tests/unit/test_knowledge_reports.py ties it to the file

# The most correction requests a dispute read lists on one claim.
CLAIM_REPORTS = 20  # not a setting: the bound the claim's wire field states
# The columns of a resolution: the revision, for a report with no target the reference,
# and for a removal request what was done.
_RESOLUTION = (
    "resolution_revision",
    "resolution_kind",
    "resolution_key",
    "resolution_agent",
    "resolution_action",
)


async def every_replica_stores_reports() -> bool:
    """Whether every live replica of every deployment kind runs a build whose erasure
    knows loom.knowledge_reports. An unread fleet counts as no."""
    return await machines.fleet_at(ch.get_client(), REPORTS_MIGRATION)


async def require_fleet(migration: int) -> None:
    """Refuse a write of columns that `migration` adds while a live replica of any
    deployment kind is below it: that replica replaces the whole row without them. An
    unread fleet refuses."""
    if not await machines.fleet_at(ch.get_client(), migration):
        raise OverloadedError(
            f"not every replica runs migration {migration} yet; retry once the rollout is done",
            retry_after_s=30,
        )


def _refusal(e: rules.ReportRefused) -> ValidationError:
    """The 422 of a broken report rule; a refused resolution's code is the detail's
    `reason`, and a refusal about anything else has no such key."""
    return ValidationError(str(e), reason=e.reason) if e.reason else ValidationError(str(e))


def _cited(evidence: list[str], run_id: str) -> list[str]:
    return [*evidence, f"run:{run_id}"] if run_id else list(evidence)


def _cites_gaps(refs: list[str]) -> bool:
    return any(ref.startswith("gap:") for ref in refs)


async def _check_cited(row: dict[str, Any], refs: list[str]) -> None:
    """Refuse a reference the caller cannot read, answered as not found whether it is
    missing or only unreadable."""
    admin = _cites_gaps(refs) and await record_writes.maintainer(row["org"], row["namespace"])
    readable = set(await report_refs.readable(row, refs, admin=admin))
    unread = [ref for ref in refs if ref not in readable]
    if unread:
        raise ValidationError(f"evidence {unread[0][:80]!r} was not found")


async def _administers(org: str, namespace: str) -> bool:
    """Whether the caller administers the namespace now, where the answer decides whose
    reports are listed: the queue and the requests on a dispute's claims. A role that
    could not be verified fails the call: read as admin it would list other people's
    reports, and read as less it would answer a maintainer a short list.
    `record_writes.maintainer` hides instead, for a read addressed by an id."""
    from server.auth.authz import row_reach
    from server.operations.base import Role

    verdict = await row_reach(org, namespace, Role.ADMIN)
    if verdict is None:
        raise BackendUnavailableError("the caller's role could not be verified; retry")
    return verdict


class _Target(NamedTuple):
    """A target as the caller reads it: its version or revision and `content_sha256`, a
    memory target's row identity, a document's copy (`document_copy`) and doc_id, and
    the memory row as `readable_version` found it."""

    version: int
    sha256: str
    identity: tuple[str, str, str] | None = None
    copy: str = ""
    doc_id: str = ""
    row: ReadableRow | None = None


async def _target_now(
    row: dict[str, Any], *, exact: bool = True, publish: bool = False
) -> _Target | None:
    """The target as the caller can read it now, `_Target(0, '')` for a report with no
    target, None when the caller cannot read it or it is gone. A memory target is read
    under the report's identity tuple: `exact` reads only the row stored under it, the one
    the report is about; otherwise as `memory.get` reads it, which may find another agent's
    or session's row of the same user, never another user's. A document target is read in
    the report's copy alone, so another document at its address never stands in for it;
    otherwise as `knowledge.get` reads it. `publish` keeps a mirrored copy's proof for a
    response that serves words about it; a write's answer serves none."""
    if not row["target_kind"]:
        return _Target(0, "")
    if row["target_kind"] == "memory":
        from server.memory.api.models_crud import MemoryGetInput
        from server.memory.app.handlers import readable_version

        found = await readable_version(
            MemoryGetInput(
                org=row["org"],
                namespace=row["namespace"],
                agent=row["agent"],
                user_id=row["user_id"],
                session_id=row["session_id"],
                memory_key=row["target_key"],
            ),
            exact=exact,
        )
        # Agent "*" with no user reads the key across users: a report keeps its user, as
        # `same_user` does.
        if found is None or found.user_id != row["user_id"]:
            return None
        return _Target(
            found.version,
            found.content_sha256,
            (found.agent, found.user_id, found.session_id),
            row=found,
        )
    from server.knowledge.app.document_reads import document_copy

    read = await document_copy(
        row["org"],
        row["namespace"],
        row["target_key"],
        row["target_copy"] if exact else None,
        publish=publish,
    )
    if read is None:
        return None
    doc, copy = read
    return _Target(doc.revision, doc.content_sha256, copy=copy, doc_id=doc.doc_id)


def _changed(row: dict[str, Any], now: _Target | None) -> bool:
    """Whether a report's target is no longer what was reported: gone, or holding
    another revision or hash. A memory row whose hash the report holds has changed when
    it holds another hash, or when it was stored again since the report and its status
    is outside `SERVED_STATUSES`. A copy of a served row with the text it had (an entity
    pass, a touch, a pin) moves its version alone: readers are served the reported
    text. A row superseded, rejected or marked a duplicate keeps its text and its hash,
    and readers are not served it. A row that was not served when it was reported has
    not changed while it is at the version the report holds."""
    if not row["target_kind"]:
        return False
    if now is None:
        return True
    held = row["target_sha256"]
    if row["target_kind"] == "memory" and held:
        served = now.row is not None and now.row.status in SERVED_STATUSES
        stored_again = int(row["target_version"]) != now.version
        return bool(held != now.sha256) or (stored_again and not served)
    # A legacy document is at revision 0 with no hash until its first numbered revision.
    return int(row["target_version"]) != now.version or bool(held and held != now.sha256)


async def _known_documents(
    org: str, namespace: str, rows: list[dict[str, Any]]
) -> set[tuple[str, str]]:
    """The documents `rows` are about, as (address, copy) pairs, that the caller may know
    of: a mirrored copy's address belongs to its readers alone. Their proofs are kept for
    the response that serves these rows."""
    from server.knowledge.app.document_reads import known_documents

    targets = [(r["target_key"], r["target_copy"]) for r in rows if r["target_kind"] == "document"]
    return await known_documents(org, namespace, targets, publish=True) if targets else set()


async def _known_copies(org: str, namespace: str, address: str, copies: list[str]) -> list[str]:
    """The copies of one address among `copies` the caller may know of now. No proof is
    kept: only the rows a page serves are checked for the response (`_known_documents`)."""
    from server.knowledge.app.document_reads import known_documents

    if not copies:
        return []
    pairs = [(address, c) for c in copies]
    return sorted(c for _, c in await known_documents(org, namespace, pairs, publish=False))


def _addressed(row: dict[str, Any], known: set[tuple[str, str]]) -> bool:
    """Whether the caller may read the report's target address: any memory key (the
    namespace's readers read every one) or a document whose copy is in `known`."""
    return row["target_kind"] != "document" or (row["target_key"], row["target_copy"]) in known


def _is_reporter(row: dict[str, Any], person: str) -> bool:
    """Whether the caller filed the report. With auth off no token names a caller, so every
    caller is its reporter, as every caller is a maintainer."""
    return not person or row["reporter"] == person


def _removal_document(row: dict[str, Any], known: bool) -> str:
    """The namespace's own document a removal request is about, when the response serves
    its address (`known`); '' for a decision, a mirrored copy or another report."""
    own = row["kind"] == "remove" and row["target_kind"] == "document" and not row["target_copy"]
    return row["target_key"] if known and own else ""


async def _removal_items(
    org: str, namespace: str, items: Sequence[tuple[dict[str, Any], str]]
) -> list[RemovalItemWire]:
    """What each removal request's document (a row and the address `_removal_document` or
    a decision's citation gives it, '' for none) is, `meeting`, `chat` or `page`: as the
    action that took it out recorded it, which still names it once it is purged, else as
    the namespace's newest stored row at the address says, deleted or not
    (`rules.removal_item`), all such addresses in one read. '' for a purged document no
    action recorded."""
    recorded = [rules.recorded_item(row["resolution_action"], at) for row, at in items]
    unread = {at for (_, at), kind in zip(items, recorded, strict=True) if at and not kind}
    heads = await document_state.head_facts(org, namespace, unread) if unread else {}
    return [
        kind or (rules.removal_item(heads[at].metadata) if at in heads else "")
        for (_, at), kind in zip(items, recorded, strict=True)
    ]


def _summary(
    row: dict[str, Any], *, known: bool = True, removal_item: RemovalItemWire = ""
) -> KnowledgeReport:
    """A report's row; `known` False leaves out its document's address and revision, which
    a caller who may not know of the document does not read (`known_documents`).
    `removal_item`: what a removal request's document is (`_removal_items`)."""
    return KnowledgeReport(
        report_id=row["report_id"],
        version=int(row["version"]),
        kind=row["kind"],
        state=row["state"],
        target_kind=row["target_kind"],
        target_key=row["target_key"] if known else "",
        target_version=int(row["target_version"]) if known else 0,
        reporter=row["reporter"],
        assignee=row["assignee"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        remove_what=row["remove_what"],
        resolution_action=served_action(row["resolution_action"]),
        removal_item=removal_item,
    )


def served_action(stored: str) -> ResolutionActionWire | None:
    """A removal request's stored action as its reporter and admins read it: the kind,
    the ref and the reason, never the server-set address. None for none."""
    action = rules.parse_resolution_action(stored)
    if action is None:
        return None
    return ResolutionActionWire.model_validate({k: action[k] for k in ("kind", "ref", "reason")})


def _folded(row: dict[str, Any], *, known: bool = True) -> KnowledgeReportTarget:
    """One reported revision of the fold (`reports_store.fold_by_target`); `known` False
    leaves out its document's address and revision, as `_summary` does. A memory's row
    identity is the one its reports store: the fold reads no target, and every caller of
    the list reads every memory row of the namespace."""
    return KnowledgeReportTarget(
        target_kind=row["target_kind"],
        target_key=row["target_key"] if known else "",
        target_version=int(row["target_version"]) if known else 0,
        target_agent=row["at_agent"],
        target_user_id=row["at_user"],
        target_session_id=row["at_session"],
        report_count=int(row["report_count"]),
        reporter_count=int(row["reporter_count"]),
        run_count=int(row["run_count"]),
        last_reported_at=row["last_reported_at"],
    )


def _report_id(row: dict[str, Any]) -> str:
    """The same reporter filing the same problem about the same target gets the same id, so
    a retry without an Idempotency-Key still files one report. A memory target is the row
    its key was read in, named by that row's identity tuple: two reads that find one row
    file one report, and the same key in two users' rows is two targets. A document target
    is its address: the copies visible at it change between a filing and its retry, so the
    copy is bound in the row and never names the report."""
    basis = [
        row["org"],
        row["namespace"],
        row["reporter"],
        row["kind"],
        row["target_kind"],
        row["target_key"],
        " ".join(row["problem"].split()),
    ]
    if row["target_kind"] == "memory":
        basis += [row["agent"], row["user_id"], row["session_id"]]
    return hashlib.sha256(json.dumps(basis).encode()).hexdigest()[:32]


async def _readable_reports(
    org: str, namespace: str, ids: list[str], person: str | None, *, admin: bool | None = None
) -> set[str]:
    """The ids in `ids` of reports the caller reads as `get` decides it: their own, or any
    that exists for a maintainer. `person` None matches no reporter; `admin` None asks."""
    rows = await reports_store.latest_many(org, namespace, ids)
    found = {r["report_id"] for r in rows if person is not None and _is_reporter(r, person)}
    # The admin check reads grants: it is asked only where the answer depends on it.
    if len(found) < len(rows) and (
        admin if admin is not None else await record_writes.maintainer(org, namespace)
    ):
        found = {r["report_id"] for r in rows}
    return found


async def readable_by_caller(org: str, pairs: set[tuple[str, str]]) -> set[tuple[str, str]]:
    """The `(namespace, report id)` pairs of `pairs` that `get` would answer this caller,
    for a record that names reports of several namespaces: one statement for all of
    them. A person the directory cannot resolve matches no reporter, so only a maintainer
    of the report's namespace is served; a report that does not exist is in no answer."""
    person: str | None
    try:
        person = await record_writes.person(org)
    except (AuthInsufficientError, BackendUnavailableError):
        person = None
    reporters = await reports_store.reporters(org, sorted(pairs))
    found = {
        pair
        for pair, reporter in reporters.items()
        if person is not None and _is_reporter({"reporter": reporter}, person)
    }
    # The admin check reads grants: it is asked only where the answer depends on it.
    for namespace in sorted({namespace for namespace, _ in reporters.keys() - found}):
        if await record_writes.maintainer(org, namespace):
            found |= {pair for pair in reporters if pair[0] == namespace}
    return found


async def _linked(
    org: str, namespace: str, own: str, linked: list[str], adding: list[str], person: str
) -> list[str]:
    """`linked` followed by the ids in `adding` it lacks, each a report the caller reads
    (`_readable_reports`); a missing and an unreadable one get the same refusal. A link
    already held stays even if its report was erased."""
    new = [i for i in dict.fromkeys(adding) if i and i not in linked]
    if own in new:
        raise ValidationError("a report cannot be related to itself")
    if len(linked) + len(new) > rules.MAX_RELATED:
        raise ValidationError(f"at most {rules.MAX_RELATED} related reports")
    found = await _readable_reports(org, namespace, new, person)
    missing = [i for i in new if i not in found]
    if missing:
        raise ValidationError(f"related report {missing[0][:64]!r} was not found")
    return [*linked, *new]


def people_named(row: dict[str, Any]) -> set[str]:
    """The people a stored version names, whose erasure a write carrying it forward must
    wait for: the reporter, the row's user, the assignee and the reason's author."""
    return {row["reporter"], row["user_id"], row["assignee"], row["reason_by"]}


def claim_name(org: str, namespace: str, report_id: str) -> str:
    """The claim one writer of a report holds at a time, across replicas."""
    return f"knowledge-report:{org}:{namespace}:{report_id}"


class HeadMoved(Exception):
    """Under the Postgres authority, a report write found the head another write left: a
    first version met a report already filed, or a later one a head changed since it was
    read. Nothing was written."""


@asynccontextmanager
async def turn(org: str, namespace: str, report_id: str) -> AsyncIterator[bool]:
    """One change of a report, from its read to its write, yielding whether it may go
    on: ClickHouse-only holds the report's claim, False when another change kept it past
    the wait. Under the Postgres authority nothing is held: the write is conditional on the
    version read (`write_version`)."""
    if pg.enabled():
        yield True
        return
    async with record_writes.claim(claim_name(org, namespace, report_id)) as held:
        yield held


async def rereading[T](change: Callable[[], Awaitable[T]], kept_moving: Callable[[], T]) -> T:
    """`change`, a report's read, its decision and its write, run again while the write
    finds the head moved (HeadMoved), until CLAIM_WAIT_S, the wait a claim is given, has
    passed: then the answer is `kept_moving()`, the caller's answer for a claim not taken.
    ClickHouse-only runs it once, since its write never finds the head moved."""
    deadline = time.monotonic() + record_writes.CLAIM_WAIT_S
    while True:
        try:
            return await change()
        except HeadMoved:
            if time.monotonic() >= deadline:
                break
    return kept_moving()


def _removes_note(read: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
    return bool(row["problem"] == rules.NOTE_REMOVED != read["problem"])


async def write_version(
    row: dict[str, Any],
    writer: str,
    started_s: int,
    people: set[str],
    *,
    read: Mapping[str, Any] | None,
    actor: str = "",
) -> None:
    """Write a report version stamped with its writer. `people`: everyone the version
    names (`people_named`) and its writer; `read`: the head the version was built from,
    None for a report's first version. `actor` stamps a server process in place of the
    token's principal, with `source_class` `derived`, for a version the server files on
    a person's behalf (`writer`).

    ClickHouse-only inserts it inside the write fence both report erasers take, under the
    claim its caller holds. Under the Postgres authority the version is the report's head,
    committed under the org's report lock (`record_writes.committed`): a first version as
    an insert, a later one over the head while it is still at `read`'s version; either
    raises HeadMoved, writing nothing, when another write got there first. A version that
    replaces the note of a report the first boot copied rewrites the note in its frozen
    ClickHouse versions first, so a failed rewrite leaves the head to retry from."""
    stamped = record_writes.stamped(row, writer)
    if actor:
        stamped |= {"actor": actor, "source_class": "derived"}
    if not pg.enabled():
        await record_writes.fenced_insert(
            stamped,
            started_s,
            people,
            lease=rules.writer_lease_name(row["org"]),
            insert=reports_store.insert_version,
        )
        return
    pg_reports.refuse_unstorable(stamped)
    org, namespace, report_id = row["org"], row["namespace"], row["report_id"]
    if (
        read is not None
        and _removes_note(read, row)
        and await pg_reports.copied(org, namespace, report_id)
    ):
        await reports_store.rewrite_frozen_note(org, namespace, report_id)

    async def write(conn: Any) -> bool:
        if read is None:
            return await pg_reports.insert_new(conn, stamped) is not None
        return await pg_reports.update_at_version(conn, stamped, int(read["version"]))

    wrote = await record_writes.committed(
        org,
        namespace,
        started_s,
        people,
        lock_key=pg.REPORTS_LOCK_KEY,
        busy=pg_reports.ReportsBusy,
        write=write,
    )
    if not wrote:
        raise HeadMoved


def blank_version(org: str, namespace: str, reporter: str) -> dict[str, Any]:
    """Version 1 of a report with every column at its empty value, under no identity and
    with no id: what a filing fills in before it is written."""
    now = naive_utc_now()
    return {
        "org": org,
        "namespace": namespace,
        "agent": "-",
        "user_id": "-",
        "session_id": "-",
        "report_id": "",
        "version": 1,
        "kind": "",
        "state": "open",
        "target_kind": "",
        "target_key": "",
        "target_version": 0,
        "target_sha256": "",
        "target_copy": "",
        "problem": "",
        "suggested_correction": "",
        "run_id": "",
        "evidence": [],
        "related": [],
        "reporter": reporter,
        "assignee": "",
        "reason": "",
        "reason_by": "",
        "resolution_revision": "",
        "resolution_kind": "",
        "resolution_key": "",
        "resolution_agent": "",
        "search": "",
        "resolution_action": "",
        "remove_what": "",
        "written_by": "",
        "created_at": now,
        "updated_at": now,
        **label_scope.head_defaults(),
    }


def _first_version(
    input: KnowledgeReportsSubmitInput, reporter: str, problem: str, evidence: list[str]
) -> dict[str, Any]:
    """Version 1 of a report under the body's identity tuple, before its id, its links
    and the target it read are known."""
    return {
        **blank_version(input.org, input.namespace, reporter),
        "agent": input.agent,
        "user_id": input.user_id,
        "session_id": input.session_id,
        "kind": input.kind,
        "target_kind": input.target_kind,
        "target_key": input.target_key,
        "target_version": int(input.target_version),  # the validator made it an int
        "target_sha256": input.target_sha256,
        "problem": problem,
        "suggested_correction": input.suggested_correction.strip(),
        "run_id": input.run_id,
        "evidence": evidence,
    }


def _check_read(input: KnowledgeReportsSubmitInput, target: _Target) -> None:
    """Refuse a report whose version, hash or doc_id the target found now does not hold: it
    was read in another memory row or document copy at the key, or an older version, and
    its words would bind to this one. Copies can share a revision and text, never a doc_id."""
    version, sha = int(input.target_version), input.target_sha256
    if input.target_kind and (
        (input.target_kind == "document" and input.target_doc_id != target.doc_id)
        or (version and version != target.version)
        or (sha and sha != target.sha256)
    ):
        raise PreconditionFailedError(
            f"{input.target_kind} {input.target_key[:200]!r} is not the version you read;"
            " read it again"
        )


def busy() -> OverloadedError:
    return OverloadedError("another change to this report is running; retry", retry_after_s=1)


def refuse_busy() -> NoReturn:
    """A request's answer when other changes kept the report from it (`rereading`)."""
    raise busy()


async def _recorded_hits(
    row: dict[str, Any], search: dict[str, Any] | None
) -> set[tuple[str, str]]:
    """The hits of a new report's search reference that the read record holds as the
    report is filed, under the reference's request id and the filing token's subject
    (`read_receipts.recorded`). The mark is a hint the report does not depend on: a read
    that fails marks no hit, and the answer says so in `degraded`. A reference with no hit
    reads nothing."""
    if search is None or not search["hits"]:
        return set()
    from server.memory.app import read_receipts

    items = [(hit["kind"], hit["key"]) for hit in search["hits"]]
    try:
        return await read_receipts.recorded(
            row["org"], row["namespace"], search["request_id"], items
        )
    except Exception as e:  # noqa: BLE001 — a failed read-record read must not block the filing
        log.warning(
            "report %s is filed with no hit marked: the read record was not read: %s",
            row["report_id"],
            e,
        )
        degradations.partial("knowledge", "search_hits_unmarked", e)
        return set()


async def _served_search(row: dict[str, Any], mine: bool) -> KnowledgeReportSearchServed | None:
    """The search reference a report holds, as this reader is served it; None when it
    holds none. The reporter reads every hit they sent. Anyone else reads a memory hit
    only while the report's namespace holds a row at its key that is not deleted
    (`keys_held`), and a document hit only when it is the namespace's own document
    (`known_documents`): a hit of another namespace, one on a mirrored copy and one whose
    key the namespace no longer holds are left out, with no count. Both checks are made on
    every such read of a report with hits; one that fails fails the read."""
    search = rules.parse_search(row["search"])
    if search is None:
        return None
    hits = search["hits"]
    if hits and not mine:
        from server.knowledge.app.document_reads import known_documents
        from server.memory.app.key_holders import keys_held

        org, namespace = row["org"], row["namespace"]
        held = await keys_held(org, namespace, [h["key"] for h in hits if h["kind"] == "memory"])
        own = [(h["key"], "") for h in hits if h["kind"] == "document"]
        documents = await known_documents(org, namespace, own, publish=False) if own else set()
        hits = [
            h
            for h in hits
            if (h["kind"] == "memory" and h["key"] in held)
            or (h["kind"] == "document" and (h["key"], "") in documents)
        ]
    return KnowledgeReportSearchServed(**{**search, "hits": hits})


async def _reference_now(row: dict[str, Any], kind: str, key: str, agent: str) -> int:
    """The revision of the item a reference names, read in the report's namespace where
    every reader of the namespace is served it: a memory row stored under `agent` and no
    user or session, whose head is served as accepted (`accepted_revision.refusal`), the
    live shared copy at the key (`accepted_revision.shared_revision`), or the namespace's
    own document, never a mirrored copy.
    Anything else is refused as an absent key is. A read that fails is not caught: it
    never counts as found."""
    org, namespace = row["org"], row["namespace"]
    if kind == "memory":
        from server.memory.api.models_crud import MemoryGetInput
        from server.memory.app import accepted_revision
        from server.memory.app.handlers import readable_version

        head = await readable_version(
            MemoryGetInput(
                org=org,
                namespace=namespace,
                agent=agent,
                user_id="-",
                session_id="-",
                memory_key=key,
            ),
            exact=True,
        )
        # Compared with the tuple asked for, whatever the read's scope answered under.
        if head is None or (head.agent, head.user_id, head.session_id) != (agent, "-", "-"):
            raise rules.reference_gone()
        rules.check_accepted(await accepted_revision.refusal(org, namespace, head, key))
        return head.version
    if kind == "shared":
        from server.memory.app import accepted_revision

        version = await accepted_revision.shared_revision(org, namespace, key)
        if version is None:
            raise rules.reference_gone()
        return version
    from server.knowledge.app.document_reads import document_copy

    read = await document_copy(org, namespace, key, "", publish=False)
    if read is None:
        raise rules.reference_gone()
    return read[0].revision


async def _resolve_columns(
    row: dict[str, Any], input: KnowledgeReportsUpdateInput
) -> dict[str, Any]:
    """The four columns a resolve writes, once the resolution passed its checks. A report
    about a target names the revision readers are served now, newer than the reported one;
    a memory's is also served as accepted (`accepted_revision.refusal`). A target the
    caller cannot read is refused as a deleted one is, before anything is said about its
    head. A report with no target names a reference, written only once every replica
    stores its columns, with the revision this read found (`_reference_now`)."""
    revision = input.resolution_revision.strip()
    kind, key, agent = "", "", ""
    if row["target_kind"]:
        served = await _target_now(row)
        rules.check_resolution(
            revision, int(row["target_version"]), None if served is None else served.version
        )
        if served is not None and served.row is not None:
            from server.memory.app import accepted_revision

            rules.check_accepted(
                await accepted_revision.refusal(
                    row["org"], row["namespace"], served.row, row["target_key"]
                )
            )
    else:
        kind, key = input.resolution_kind, input.resolution_key
        agent = input.resolution_agent if kind == "memory" else ""
        await require_fleet(REFERENCE_MIGRATION)
        revision = str(await _reference_now(row, kind, key, agent))
    return {
        "resolution_revision": revision,
        "resolution_kind": kind,
        "resolution_key": key,
        "resolution_agent": agent,
    }


async def handle_knowledge_reports_submit(
    input: KnowledgeReportsSubmitInput,
) -> KnowledgeReportsSubmitOutput:
    """File a report, or return the one the same reporter already filed about the same
    problem, in the state it is in now. The caller must be able to read the target; one
    they cannot read answers as not found. A report with no target may name the search
    that found nothing usable (`search`): it is stored with the first filing alone, as the
    caller reported it, and only when every replica stores its column; each hit is marked
    with whether the read record held it then (`_recorded_hits`). No query text is taken,
    and no miss is recorded."""
    await record_writes.require_rollout(every_replica_stores_reports, "knowledge reports")
    started_s = int(time.time())
    try:
        rules.check_target(input.kind, input.target_kind, input.target_key, input.target_doc_id)
        problem = rules.check_problem(input.problem)
        evidence = rules.check_evidence(input.evidence)
        search = rules.check_search(
            input.target_kind, None if input.search is None else input.search.model_dump()
        )
    except rules.ReportRefused as e:
        raise _refusal(e) from e
    person = await record_writes.person(input.org)
    row = _first_version(input, person or input.agent, problem, evidence)
    # Read before the id: a memory key binds the report to the row memory.get finds it in,
    # which may be another agent's or session's row of the same user. A document's copy is
    # bound too, but only a first filing stores it: a repeat returns the stored report.
    target = await _target_now(row, exact=False)
    if target is not None:
        row["target_copy"] = target.copy
        if target.identity is not None:
            row["agent"], row["user_id"], row["session_id"] = target.identity
    report_id = row["report_id"] = _report_id(row)
    # A repeat is answered before the checks that could have changed since the first filing,
    # and before the search reference's gate and read: it never changes the stored one.
    existing = await reports_store.latest(input.org, input.namespace, report_id)
    if existing is not None:
        return KnowledgeReportsSubmitOutput(
            report_id=report_id, state=existing["state"], version=int(existing["version"])
        )
    if search is not None:
        await require_fleet(SEARCH_MIGRATION)
    if target is None:
        raise NotFoundError(f"{input.target_kind} {input.target_key[:200]!r} was not found")
    _check_read(input, target)
    row["related"] = await _linked(input.org, input.namespace, report_id, [], input.related, person)
    # What the reporter read, else what is there now.
    row["target_version"] = int(input.target_version) or target.version
    row["target_sha256"] = input.target_sha256 or target.sha256
    await _check_cited(row, _cited(evidence, input.run_id))
    row["search"] = rules.search_text(search, await _recorded_hits(row, search))
    state, version = await file_once(row, started_s)
    return KnowledgeReportsSubmitOutput(report_id=report_id, state=state, version=version)


async def file_once(
    row: dict[str, Any], started_s: int, *, actor: str = ""
) -> tuple[rules.ReportState, int]:
    """Write version 1 of `row` unless its report exists: the report's state and version.
    ClickHouse-only looks for the report and writes it under the report's claim, so one
    replica files it; under the Postgres authority no claim is held, and a filing of the
    same report meets this one as the insert's conflict. Raises `busy()` when the claim
    is held, or when the report met was erased since. `actor` goes to `write_version`."""
    org, namespace, report_id = row["org"], row["namespace"], row["report_id"]

    async def write() -> None:
        people = {row["reporter"], row["user_id"]}
        await write_version(row, row["reporter"], started_s, people, read=None, actor=actor)

    if pg.enabled():
        try:
            await write()
        except HeadMoved:
            existing = await reports_store.latest(org, namespace, report_id)
            if existing is None:  # filed and erased since
                raise busy() from None
            return existing["state"], int(existing["version"])
        return "open", 1
    async with record_writes.claim(claim_name(org, namespace, report_id)) as held:
        if not held:
            raise busy()
        existing = await reports_store.latest(org, namespace, report_id)
        if existing is not None:
            return existing["state"], int(existing["version"])
        await write()
    return "open", 1


async def file_answer_drafts(
    org: str, run_id: str, targets: Sequence[CitedItem], *, labeler: str
) -> int:
    """The review drafts a person's `wrong` label on an answer's run opens: one open
    `incorrect` report per target, in the target's namespace, filed under
    `ANSWER_FEEDBACK_ACTOR` with the labeler as its reporter. A target is skipped when its
    namespace takes no drafts (`_takes_drafts`), or when a read of it now no longer holds
    the cited version (and the cited copy, when the answer read one). A memory target is
    read as a namespace-wide `memory.get` reads it, so a person's own row never takes a
    draft from someone else's label. The problem text names the run, so a repeat of the
    label files nothing new. Returns how many targets hold a draft this call filed or
    found; a target skipped counts none, even when an earlier call filed its draft. A
    target whose checks, read or filing meet an erasure, an overload or an unavailable
    backend is skipped and logged by the error's class: the label is stored already, and
    the other targets still take theirs."""
    held = 0
    started_s = int(time.time())
    # Each namespace is decided once: the gate asks a namespace once a call, so a later
    # target there would pass a rule that denied the first.
    takes: dict[str, bool] = {}
    for target in targets:
        try:
            if target.namespace not in takes:
                takes[target.namespace] = await _takes_drafts(org, target.namespace)
            if takes[target.namespace] and await _file_answer_draft(
                org, run_id, target, labeler, started_s
            ):
                held += 1
        except (ErasureRunningError, OverloadedError, BackendUnavailableError) as e:
            log.info("answer draft skipped: %s", type(e).__name__)
    return held


async def _takes_drafts(org: str, namespace: str) -> bool:
    """Whether a person's `wrong` files review drafts in `namespace`: the labeler reads it
    now, and its history rules admit the label's call there judged as a write, since the
    drafts are written there, so a rule set that cannot be evaluated refuses them as it
    refuses a report filed there. A denial is logged by its class."""
    from server.auth.authz import row_in_scope
    from server.operations.base import Role

    if not await row_in_scope(org, namespace, Role.VIEWER, hides_answer=False):
        return False
    try:
        await policy_gate.gate_namespace("assistant.feedback.submit", org, namespace, as_write=True)
    except policy_gate.PolicyForbiddenError as e:
        log.info("answer draft skipped: %s", type(e).__name__)
        return False
    return True


async def _file_answer_draft(
    org: str, run_id: str, target: CitedItem, labeler: str, started_s: int
) -> bool:
    """`file_answer_drafts` for one target in a namespace that takes drafts: whether its
    draft exists now."""
    row = {
        **blank_version(org, target.namespace, labeler),
        "kind": "incorrect",
        "target_kind": target.kind,
        "target_key": target.item_key,
        "problem": rules.check_problem(answer_problem(run_id, target)),
        "run_id": run_id,
    }
    now = await _target_now(row, exact=False)
    if (
        now is None
        or now.version != target.version
        or (target.doc_id and now.doc_id != target.doc_id)
    ):
        return False
    row["target_copy"] = now.copy
    if now.identity is not None:
        row["agent"], row["user_id"], row["session_id"] = now.identity
    row["target_version"], row["target_sha256"] = now.version, now.sha256
    row["report_id"] = _report_id(row)
    await file_once(row, started_s, actor=ANSWER_FEEDBACK_ACTOR)
    return True


class ReportRead(NamedTuple):
    """One report as its reader reads it now: the stored `row`, the caller's `person`
    (None when the directory could not resolve it), whether the caller filed it (`mine`),
    whether the caller administers the namespace (`admin`; None when it was not asked),
    the `target` as the caller reads it (None when unreadable or gone) and whether the
    caller may read the target's address (`known`)."""

    row: dict[str, Any]
    person: str | None
    mine: bool
    admin: bool | None
    target: _Target | None
    known: bool


async def report_for_reader(org: str, namespace: str, report_id: str) -> ReportRead | None:
    """The report for its reporter or a maintainer, None when it does not exist or the
    caller is neither: the one rule every read addressed by a report's id answers under.
    A mirrored copy's proof is kept for the response."""
    # Resolved before the read, so a refusal never says whether the report exists.
    person: str | None
    try:
        person = await record_writes.person(org)
    except (AuthInsufficientError, BackendUnavailableError):
        # A maintainer reads any report, so only the reporter match is lost.
        if not await record_writes.maintainer(org, namespace):
            raise
        person = None
    row = await report_refs.served_report(org, namespace, report_id)
    if row is None:
        return None
    mine = person is not None and _is_reporter(row, person)
    # The admin check reads grants: it is asked only where the answer depends on it.
    admin: bool | None = None
    if not mine or _cites_gaps(row["evidence"]):
        admin = await record_writes.maintainer(org, namespace)
    if not mine and not admin:
        return None
    target = await _target_now(row, publish=True)
    # The reporter wrote the address; anyone else reads it only if they may know of it.
    known = (
        mine or target is not None or _addressed(row, await _known_documents(org, namespace, [row]))
    )
    return ReportRead(row, person, mine, admin, target, known)


async def reports_on_item(
    org: str, namespace: str, kind: str, key: str, *, limit: int, ch: _CHClient | None = None
) -> list[dict[str, Any]] | None:
    """Up to `limit` of the reports about the namespace's own memory key or document at
    `key`, newest filed first, for a maintainer: each report's id, state, named version
    and hash, and resolving revision (`reports_store.item_report_refs`). None for anyone
    else, and for a kind no report can name. A report on a mirrored copy at the address
    is in no answer."""
    if kind not in ("memory", "document") or not await record_writes.maintainer(org, namespace):
        return None
    return await reports_store.item_report_refs(org, namespace, kind, key, limit=limit, ch=ch)


class ClaimRequests(NamedTuple):
    """The open correction requests the caller reads on one claim: up to
    `CLAIM_REPORTS` rows (`report_id`, `kind`, `state`, `updated_at`), newest change
    first, and whether the caller may read more."""

    rows: list[dict[str, Any]]
    more: bool


async def open_requests_on_claims(
    org: str, namespace: str, claims: list[tuple[str, str]]
) -> dict[str, ClaimRequests]:
    """The open correction requests on each of `claims`, a namespace-wide memory row's
    `(memory_key, content_sha256)`, by key, as a report is read: every one for a
    maintainer, and for anyone else the ones they filed. A caller who is no maintainer
    and whose token names no person reads none. A key with none is in no answer. A
    role that cannot be verified, or a person that cannot be resolved, raises."""
    if not claims:
        return {}
    reporter: str | None = None
    if not await _administers(org, namespace):
        reporter = await record_writes.person(org)
        # An empty person is every report's reporter (`_is_reporter`).
        if not reporter:
            return {}
    rows = await reports_store.open_on_memory_claims(
        org, namespace, claims, reporter=reporter, per_claim=CLAIM_REPORTS + 1
    )
    by_key: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        # The statement's reporter filter, held again on what it returned.
        if reporter is None or _is_reporter(row, reporter):
            by_key.setdefault(row["target_key"], []).append(
                {k: row[k] for k in ("report_id", "kind", "state", "updated_at")}
            )
    return {
        key: ClaimRequests(found[:CLAIM_REPORTS], len(found) > CLAIM_REPORTS)
        for key, found in by_key.items()
    }


async def handle_knowledge_reports_get(
    input: KnowledgeReportsGetInput,
) -> KnowledgeReportsGetOutput:
    """One report for its reporter or a maintainer; anyone else is answered not found. A
    maintainer who cannot read the target now sees the report without its words, and
    reads only the hits of its search reference the namespace holds (`_served_search`).
    A removal request also shows the namespace's admins the requester's email and a
    decision's cited document."""
    read = await report_for_reader(input.org, input.namespace, input.report_id)
    if read is None:
        return KnowledgeReportsGetOutput(found=False)
    row, person, mine, admin, target, known = read
    readable = target is not None
    # The memory row's identity as this read found it, never the stored one unread.
    agent, user_id, session_id = (target.identity if target else None) or ("", "", "")
    changed = _changed(row, target)
    # A mirrored copy's access list can change with each revision: reading it now proves
    # access to the reported revision only while the copy still holds that revision.
    quotable = readable and not (row["target_copy"] and changed)
    # Each reference and related report is served only while this caller reads it.
    cited = set(
        await report_refs.readable(row, _cited(row["evidence"], row["run_id"]), admin=bool(admin))
    )
    related = await _readable_reports(
        input.org, input.namespace, list(row["related"]), person, admin=admin
    )
    requester_email, cited_document = "", ""
    if row["kind"] == "remove":
        from server.knowledge.app import removal_requests  # in-body: it imports this module

        if admin is None:
            admin = await record_writes.maintainer(input.org, input.namespace)
        if admin:
            requester_email, cited_document = await removal_requests.admin_fields(row)
    # A decision's item is the document it cites, which only the namespace's admins read.
    document = _removal_document(row, known) or cited_document
    [removal_item] = await _removal_items(input.org, input.namespace, [(row, document)])
    # Words about the target may quote it: the reporter reads their own, and anyone reads
    # the rest only while they read what was reported.
    detail = KnowledgeReportDetail(
        **_summary(row, known=known, removal_item=removal_item).model_dump(),
        target_changed=changed,
        problem=row["problem"] if mine or quotable else "",
        suggested_correction=row["suggested_correction"] if mine or quotable else "",
        run_id=row["run_id"] if f"run:{row['run_id']}" in cited else "",
        evidence=[ref for ref in row["evidence"] if ref in cited],
        related=[i for i in row["related"] if i in related],
        reason=row["reason"] if quotable else "",
        resolution_revision=row["resolution_revision"] if known else "",
        resolution_kind=row["resolution_kind"] if known else "",
        resolution_key=row["resolution_key"] if known else "",
        resolution_agent=row["resolution_agent"] if known else "",
        target_readable=readable,
        filed_by_me=mine,
        target_agent=agent,
        target_user_id=user_id,
        target_session_id=session_id,
        search=await _served_search(row, mine),
        requester_email=requester_email,
        cited_document=cited_document,
    )
    return KnowledgeReportsGetOutput(found=True, report=detail)


async def _listed_people(input: KnowledgeReportsListInput) -> tuple[str, str] | None:
    """The (reporter, assignee) the queue filters on for this caller, None when no report
    is theirs to list. A caller below admin lists only the reports they filed, so naming
    another reporter answers nothing, as for a person who filed none. The person is
    resolved only where the answer depends on it: a directory outage does not close the
    queue to an admin who sent no person filter. With auth off the person is empty and
    filters nothing."""
    admin = await _administers(input.org, input.namespace)
    reporter, assignee = input.reporter, input.assignee
    if admin and not (input.assigned_to_me or input.filed_by_me):
        return reporter, assignee
    person = await record_writes.person(input.org)
    if not admin:
        # The store reads an empty reporter as no filter.
        if not person:
            raise AuthInsufficientError(
                "the token names no person; only an admin lists every report"
            )
        if reporter and reporter != person:
            return None
        reporter = person
    elif input.filed_by_me:
        reporter = person
    if input.assigned_to_me:
        assignee = person
    return reporter, assignee


async def handle_knowledge_reports_list(
    input: KnowledgeReportsListInput,
) -> KnowledgeReportsListOutput:
    """The namespace's queue for an admin and the caller's own reports for anyone else,
    newest change first, without anyone's words; with `group_by` target, the revisions
    those reports are about, each with its counts, the one reported last first. A row
    about a document the caller may not know of carries no address, also when the caller
    filed it. Every refusal is decided before a report is read, so none says whether one
    exists."""
    people = await _listed_people(input)
    if people is None:
        return KnowledgeReportsListOutput()
    reporter, assignee = people
    copies: list[str] | None = None
    if input.target_key and input.target_kind != "memory":
        # The address's copies the caller may know of, applied before the limit: a report on
        # a hidden copy is never found and never takes a place on the page.
        filed = await reports_store.copies_at(input.org, input.namespace, input.target_key)
        copies = await _known_copies(input.org, input.namespace, input.target_key, filed)
    read = reports_store.fold_by_target if input.group_by else reports_store.list_reports
    page = await read(
        input.org,
        input.namespace,
        states=list(input.states),
        kinds=list(input.kinds),
        target_kind=input.target_kind,
        target_key=input.target_key,
        # The validator made it an int.
        target_version=None if input.target_version is None else int(input.target_version),
        assignee=assignee,
        reporter=reporter,
        limit=input.limit + 1,
        copies=copies,
    )
    # One row more than the page says whether more match, and so does a read that stopped at
    # its scan cap. The row leaves before the copies are checked, so it keeps no proof with
    # the response.
    truncated = len(page.rows) > input.limit or page.capped
    rows = page.rows[: input.limit]
    # Checked again for the page's own copies, with proofs: a copy the page leaves out never
    # holds the response, and a filtered page drops a copy the caller stopped knowing.
    known = await _known_documents(input.org, input.namespace, rows)
    if copies is not None:
        rows = [r for r in rows if _addressed(r, known)]
    if input.group_by:
        return KnowledgeReportsListOutput(
            targets=[_folded(r, known=_addressed(r, known)) for r in rows], truncated=truncated
        )
    items = [(r, _removal_document(r, _addressed(r, known))) for r in rows]
    kinds = await _removal_items(input.org, input.namespace, items)
    return KnowledgeReportsListOutput(
        reports=[
            _summary(r, known=_addressed(r, known), removal_item=kind)
            for r, kind in zip(rows, kinds, strict=True)
        ],
        truncated=truncated,
    )


async def handle_knowledge_reports_update(
    input: KnowledgeReportsUpdateInput,
) -> KnowledgeReportsUpdateOutput:
    """A maintainer's action on a report, and links to related reports. A report about a
    target that changed can still be resolved; one that is gone can be dismissed. A
    removal request is resolved or declined with `resolution_action` and no revision; one
    whose action has not finished (a running erasure, a removal record not yet removed)
    reads `taken` until it does. The rules that depend on the report (`check_reference`)
    run under its claim once it is read, so a missing report is not found whatever the
    request names."""
    await record_writes.require_rollout(every_replica_stores_reports, "knowledge reports")
    started_s = int(time.time())
    if input.action is None and not input.related:
        raise ValidationError("name an action or related reports to link")
    ra = input.resolution_action
    try:
        if input.action is not None:
            rules.check_action(
                input.action,
                reason=input.reason or (ra.reason if ra is not None else ""),
                resolution_revision=input.resolution_revision,
            )
        elif ra is not None:
            raise rules.ReportRefused(
                "send action resolve or dismiss with resolution_action",
                reason="resolution_action_needs_action",
            )
        elif input.reason or input.resolution_revision:
            raise rules.ReportRefused("reason and resolution_revision go with an action")
    except rules.ReportRefused as e:
        raise _refusal(e) from e
    if ra is not None:
        await require_fleet(rules.REMOVAL_REQUEST_MIGRATION)
    person = await record_writes.person(input.org)
    maintainer = person or "-"

    async def change() -> tuple[dict[str, Any], dict[str, Any]]:
        async with turn(input.org, input.namespace, input.report_id) as held:
            if not held:
                raise busy()
            row = await reports_store.latest(input.org, input.namespace, input.report_id)
            if row is None:
                raise NotFoundError(f"report {input.report_id!r} was not found")
            if input.expected_version is not None and int(row["version"]) != input.expected_version:
                raise PreconditionFailedError(
                    f"report {input.report_id!r} is at version {row['version']},"
                    f" not {input.expected_version}"
                )
            try:
                next_row = await _built_version(row, input, maintainer)
            except rules.ReportRefused as e:
                raise _refusal(e) from e
            if input.related:
                next_row["related"] = await _linked(
                    input.org,
                    input.namespace,
                    row["report_id"],
                    list(row["related"]),
                    input.related,
                    person,
                )
            next_row["version"] = int(row["version"]) + 1
            next_row["updated_at"] = naive_utc_now()
            people = {*people_named(row), maintainer}
            await write_version(next_row, maintainer, started_s, people, read=row)
        return row, next_row

    row, next_row = await rereading(change, refuse_busy)
    if ra is not None and next_row["state"] == "taken":
        next_row = await _settled(input.org, input.namespace, row["report_id"], ra) or next_row
    return KnowledgeReportsUpdateOutput(
        report_id=row["report_id"], state=next_row["state"], version=next_row["version"]
    )


async def _settled(
    org: str, namespace: str, report_id: str, ra: ResolutionActionWire
) -> dict[str, Any] | None:
    """The version `removal_requests.settle_taken` wrote for a request just stored
    `taken`, None for none. The taken version is written, so a failure here is logged and
    the update answers that version: a finishing hook, or the admin's next resolve with
    the same action, settles the request."""
    from server.knowledge.app import removal_requests  # in-body: it imports this module

    try:
        return await removal_requests.settle_taken(
            org, namespace, report_id, ra.kind, ra.ref.strip()
        )
    except Exception as e:  # noqa: BLE001 — the taken version is written and answered
        log.warning("removal request %s not settled: %s", report_id, type(e).__name__)
        return None


async def _built_version(
    row: dict[str, Any], input: KnowledgeReportsUpdateInput, maintainer: str
) -> dict[str, Any]:
    """The report's next version after a maintainer's action, before its links, version
    and time: the rules that depend on the stored report checked, then the action's
    columns. A removal request takes `resolution_action`, never a reference or an
    evidence request; releasing one clears its action, so no finisher resolves a report
    back in the queue."""
    from server.knowledge.app import removal_requests  # in-body: it imports this module

    ra = input.resolution_action
    removal = row["kind"] == "remove"
    if removal:
        removal_requests.check_update(input)
    elif ra is not None:
        raise rules.ReportRefused(
            "resolution_action is for a removal request", reason="not_a_removal_request"
        )
    else:
        rules.check_reference(
            input.action,
            bool(row["target_kind"]),
            input.resolution_kind,
            input.resolution_key,
            input.resolution_agent,
            input.resolution_revision,
        )
    next_row = dict(row)
    if input.action is None:
        return next_row
    next_row["state"] = rules.next_state(row["state"], input.action)
    if ra is not None:
        next_row.update(await removal_requests.resolved_columns(row, ra, maintainer))
    elif input.action == "resolve" and not removal:
        next_row.update(await _resolve_columns(row, input))
    if input.action == "take":
        next_row["assignee"] = maintainer
    elif input.action == "release":  # back in the queue: what was done is cleared too
        next_row["assignee"] = next_row["resolution_action"] = ""
    elif input.action == "reopen":  # reopen clears the resolution
        next_row["assignee"] = ""
        next_row.update(dict.fromkeys(_RESOLUTION, ""))
    # A reason is words `reason_by` wrote: an action with words replaces them, one without
    # carries them forward. A resolution is a checked address, no one's words.
    reason = (input.reason or (ra.reason if ra is not None else "")).strip()
    if reason:
        next_row["reason"], next_row["reason_by"] = reason, maintainer
    return next_row


async def _own_report(input: KnowledgeReportsEvidenceInput, person: str) -> dict[str, Any]:
    """The caller's own report, else not found whether it is missing or another's."""
    row = await reports_store.latest(input.org, input.namespace, input.report_id)
    if row is None or not _is_reporter(row, person):
        raise NotFoundError(f"report {input.report_id!r} was not found")
    return row


async def handle_knowledge_reports_evidence(
    input: KnowledgeReportsEvidenceInput,
) -> KnowledgeReportsEvidenceOutput:
    """The reporter adds evidence to their own report; another caller is answered not
    found, and a removal request takes none. A report waiting for evidence goes back to
    its maintainer, or to the queue."""
    await record_writes.require_rollout(every_replica_stores_reports, "knowledge reports")
    started_s = int(time.time())
    # Resolved before the read, so a refusal never says whether the report exists.
    person = await record_writes.person(input.org)
    if not pg.enabled():
        # Checked before the claim as well: a busy report answers another caller 404, not
        # 503. Under the Postgres authority no claim is waited for.
        await _own_report(input, person)

    async def change() -> dict[str, Any]:
        async with turn(input.org, input.namespace, input.report_id) as held:
            if not held:
                raise busy()
            row = await _own_report(input, person)
            try:
                if row["kind"] == "remove":
                    raise rules.removal_takes_no_evidence()
                evidence = rules.check_evidence(list(row["evidence"]) + input.evidence)
                state = rules.after_evidence(row["state"], row["assignee"])
            except rules.ReportRefused as e:
                raise _refusal(e) from e
            await _check_cited(row, [ref for ref in evidence if ref not in row["evidence"]])
            next_row = {
                **row,
                "evidence": evidence,
                "state": state,
                "version": int(row["version"]) + 1,
                "updated_at": naive_utc_now(),
            }
            await write_version(next_row, row["reporter"], started_s, people_named(row), read=row)
        return next_row

    next_row = await rereading(change, refuse_busy)
    return KnowledgeReportsEvidenceOutput(
        report_id=next_row["report_id"], state=next_row["state"], version=next_row["version"]
    )
