"""The types a source reader and its tool channel exchange."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from typing import Any, ClassVar, Final, Literal, Protocol, runtime_checkable

from .budget import Observation
from .field_profile import FieldCounts

# Why a document is sent to nobody: it carries no access list the reader can read, or
# one read upstream longer ago than the source's permission lag. None of it left the
# worker.
Withheld = Literal["access_missing", "acl_stale"]
ReaderCode = Literal[
    "reconnect_required",
    "access_revoked",
    "tool_not_allowed",
    "server_off",
    "mapping_changed",
    "rate_limited",
    "upstream_unavailable",
    "timeout",
    "protocol",
    "too_large",
    "denied",
    # The upstream answers that the document is not there. It costs that document and
    # is no evidence of a removal.
    "not_found",
    # The upstream answers that an upstream admin turned its API off: a person there
    # must turn it on again.
    "upstream_disabled",
    # The record does not have the shape the reader's field profile needs: none of it
    # left the worker.
    "profile_refused",
    Withheld,
    # The upstream reports another API version than the one its mapping was reviewed
    # against: a person reviews the mapping again.
    "api_version_changed",
    # The row names an object outside the buckets and prefixes its profile allows: no
    # request was made for it.
    "object_outside",
]
# The codes that concern one document: the engine counts it and goes on with the turn. A
# code added here that it counts `failed` is a new reason of a commit's `failed_reasons`,
# a closed set on the server (`sync`).
ONE_DOCUMENT: Final[frozenset[ReaderCode]] = frozenset(
    {
        "protocol",
        "too_large",
        "denied",
        "not_found",
        "profile_refused",
        "access_missing",
        "acl_stale",
        "object_outside",
    }
)


class ReaderError(Exception):
    """Only a fixed code leaves a reader: no upstream text, id or argument. With
    `rate_limited`, the upstream's answer may come too, as its status and its rate-limit
    headers alone (`budget.observation`), which the turn reports to the server. With
    `upstream_disabled`, `detail` is text the approved mapping holds, never the
    upstream's: what an upstream admin does to turn the API on again; with
    `api_version_changed`, the version the upstream reported, at most 64 visible ASCII
    characters. `follow_up` says a fetch failed in a call after its first, one that reads
    more of the document: the document is counted under that reason, and the failure says
    nothing of whether the document is there or readable."""

    def __init__(
        self, code: ReaderCode, *, observation: Observation | None = None, detail: str = ""
    ) -> None:
        self.code = code
        self.observation = observation
        self.detail = detail
        self.follow_up = False
        super().__init__(code)


class StepSpent(ReaderError):
    """The reader's own pace lets its next request start only at or past the step's
    deadline, so it sends none. No request is in flight: the turn reads it as its time
    spent, as when its share answers `budget.Step.SPENT`, and ends the step at once; the
    conformance harness reads it as its deadline. `wait_s` is how long until the pace
    lets that request start, and `timeout_s` how long the request may take from its
    start. Anything else reads it as a `timeout`."""

    def __init__(self, wait_s: float, timeout_s: float) -> None:
        super().__init__("timeout")
        self.wait_s, self.timeout_s = wait_s, timeout_s


@dataclass(frozen=True)
class Listed:
    """One listed document. A string the listing does not give is empty. `checkpoint`
    resumes the listing after this document, from a reader whose documents may name a
    file (`OriginalReader`); any other resumes only after a page, and gives none."""

    id: str
    revision: str
    modified_at: str
    title: str
    link: str
    created_at: str = ""
    author: str = ""
    checkpoint: str = ""


@dataclass(frozen=True)
class Page:
    """One page of a listing. `complete` is true only on the last page of a listing
    that the call read from its start and that named every document of its scope: a
    call that resumes a listing names only the rest of it. A `ConfirmsAbsence` reader's
    complete listing may leave out a document that moved while it ran, which the engine
    asks `still_held` about. `more` is true when the listing has pages after this one,
    so a call that stops before the listing's end leaves it true on its last page.
    `gone` names ids the upstream reported removed. The checkpoint resumes the listing
    after this page. `total_estimate` is how many documents the upstream says the listing
    names, when it says; None otherwise. `leg` names the part of a listing the page
    belongs to, such as the table reader's `walk` or `changes`; '' for a listing of one
    part. A turn passes at most one file it gives up in each."""

    items: list[Listed]
    gone: list[str]
    checkpoint: str
    complete: bool
    more: bool = False
    total_estimate: int | None = None
    leg: str = ""


@dataclass(frozen=True, repr=False)
class SyncAccess:
    """Who may read a document upstream, as the upstream listed it at `checked_at`
    (ISO 8601 with an offset)."""

    emails: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()
    domains: tuple[str, ...] = ()
    anyone: bool = False
    checked_at: str = ""


# A link's relation and a facet's field: the server's syntax for both.
NAME_SYNTAX: Final = re.compile(r"[a-z][a-z0-9_]{0,63}")
MAX_LINKS: Final = 256  # not a setting: the links of one document the harness compares
MAX_FACETS: Final = 64  # not a setting: likewise for facets
FACET_VALUE_CHARS: Final = 256  # not a setting: a facet value is a label, not text


@dataclass(frozen=True, slots=True)
class LinkOut:
    """A typed link the upstream states from a document: `relation` is a verb of the
    namespace's relation registry, `to` an upstream id of the same source or an
    absolute https link. The worker never builds an address: the server resolves `to`.
    `basis` says how the upstream states it, `declared` by a field or `stated` in the
    text."""

    relation: str
    to: str
    basis: Literal["declared", "stated"] = "declared"


@dataclass(frozen=True, slots=True)
class FacetOut:
    """A typed field value the upstream gives a document."""

    field: str
    value: str


# Not settings: the seconds a turn keeps for the put after a file's upload, and the
# slowest read of a file a turn plans for, in bytes a second. A file starts only when the
# turn has the time left to carry it at that rate.
ORIGINAL_RESERVE_S: Final = 120
ORIGINAL_MIN_BYTES_PER_S: Final = 4 * 1024 * 1024


@dataclass(frozen=True, repr=False)
class OriginalRow:
    """A file a row names in an object store, as the row states it: the turn uploads its
    bytes as the document's original and puts it in place of a text. `filename` is the
    key's last segment; `started_at` (ISO 8601 with an offset), `recording_link` and
    `participants` (name and email, the email '' for none) describe a recording, and are
    empty when the row gives none."""

    bucket: str
    key: str
    filename: str
    media_type: str
    size_bytes: int
    content_sha256: str
    started_at: str = ""
    recording_link: str = ""
    participants: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, repr=False)
class SyncDocument:
    """One fetched document. `tags` are the reader's own, stored after the tags that
    mark the copy as its source's; `mime_type` says what `text` is, `text/plain` or
    `text/markdown`. `access` is the upstream's list of who may read it, from a reader
    that reads one; None when the document carries none. `created_at` (ISO 8601 with an
    offset) and `author` (a display name) are empty when the upstream gives none: a date
    is never filled from the other one. `fields_digest` names the field profile its
    record was read through, '' for none. `links` and `facets` are what the upstream
    states of the document, which the conformance harness judges (`relations`,
    `facets`); a put carries neither. `entry_links` are the link objects the upstream
    declares for it (`relation`, `target`, optional `attributes`) and `entry_facets` its
    field values by field, which its put carries and the server checks; `links_invalid`
    and `facets_invalid` count those the reader could not read, which are not sent. The
    table reader fills the `entry_*` pair alone: a row's link objects carry attributes,
    which a `LinkOut` does not hold, and the server, not the reader, checks them against
    its relation registry and the source's profile. `labels` names the namespaces whose
    Loom reads the document was produced from, `()` for content from outside Loom and
    None when the reader declares nothing; `derived_from_run` a run whose recorded reads
    it derives from, '' for none. `dropped` counts the elements the HTML conversion of its
    text left out, as `(kind, count)` pairs in order of kind (`html_text.DROPPED_KINDS`);
    empty for a document no conversion made. `original` names the file a document is
    read from, which the turn uploads in place of `text`; None for a document of text."""

    id: str
    title: str
    text: str
    link: str
    revision: str
    modified_at: str
    tags: tuple[str, ...] = ()
    mime_type: str = "text/plain"
    access: SyncAccess | None = None
    created_at: str = ""
    author: str = ""
    fields_digest: str = ""
    links: tuple[LinkOut, ...] = ()
    facets: tuple[FacetOut, ...] = ()
    entry_links: tuple[Mapping[str, Any], ...] = ()
    entry_facets: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    links_invalid: int = 0
    facets_invalid: int = 0
    labels: tuple[str, ...] | None = None
    derived_from_run: str = ""
    dropped: tuple[tuple[str, int], ...] = ()
    original: OriginalRow | None = None


class ObjectMissing(Exception):
    """The store holds no object at the row's key."""


class ObjectMismatch(Exception):
    """The object is not the file its row states: its size or SHA-256 differs, or the
    store serves it under a content encoding. `what` says which."""

    def __init__(self, what: Literal["size", "sha256", "encoding"]) -> None:
        self.what = what
        super().__init__(what)


class ObjectRefused(Exception):
    """The store refused to serve the object to the worker, with an answer it gives again
    at the next read: its policy's, or one about how it keeps the object. The object may
    still be there."""


class SignatureRefused(ObjectRefused):
    """The store refused the signature of a read before it took any read the turn's
    credential signed, by serving it or by refusing it with a code other than the
    signing's: a wrong secret, which every read gets, or a key whose path the store
    writes otherwise than the signer, which only that key's reads get."""


@dataclass(frozen=True)
class ToolDefinition:
    """A tool as `tools/list` advertises it, without its description."""

    name: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any] | None
    read_only: bool


@dataclass(frozen=True, repr=False)
class ToolResult:
    """A `tools/call` result: its structured content and the text of each content block."""

    structured: Any
    texts: list[str]
    is_error: bool


class ToolCaller(Protocol):
    """The whole of a reader's reach. A failed listing or call raises `ReaderError`;
    `deadline` is when one ends at the latest, on the running loop's clock."""

    async def list_tools(self, *, deadline: float) -> list[ToolDefinition]: ...

    async def call_tool(
        self, name: str, arguments: dict[str, Any], *, deadline: float
    ) -> ToolResult: ...


@runtime_checkable
class ServesVersion(Protocol):
    """A `ToolCaller` whose session learns the version its server names when it opens
    (`serverInfo.version`). A host's channel and a recording name none."""

    async def server_version(self, deadline: float) -> str:
        """The version the server named, the session opened first; '' for none."""
        ...


class SourceReader(Protocol):
    # True: the turn paces each step of the reader (a page, a fetch, a removal or move
    # check) to its share of the source's upstream budget. False, for an upstream that
    # answers no rate limit to learn from, such as a database: the reader is paced only
    # when a namespace admin declared the source's rate, and paces itself otherwise.
    budgeted: ClassVar[bool]
    # True: a document a complete full listing no longer names is reported absent, and
    # its copy retired. False, for an upstream that marks each removed document and may
    # drop a row it no longer keeps: only a document the upstream reports gone is.
    absence_retires: bool

    def list_since(
        self, checkpoint: str | None, *, full: bool, deadline: float
    ) -> AsyncIterator[Page]: ...

    async def fetch(self, document_id: str, *, deadline: float) -> SyncDocument:
        """The document `document_id`. One answered under another id moved there: the
        engine compares it with the copy at that id, and once the source holds it
        reports the copy at `document_id` gone. A reader answers the id it was asked
        for unless the upstream itself says the document lives elsewhere, and one that
        may answer another id is a `FollowsMoves`."""
        ...

    async def removed(
        self, document_id: str, *, deadline: float
    ) -> Literal["gone", "present", "unknown"]:
        """Whether the upstream still has the document `document_id`. A failure is
        `unknown`, but for the upstream's rate limit, which raises `rate_limited` and
        ends the turn as at any step."""
        ...


@dataclass(frozen=True, repr=False)
class IdentityUser:
    """One upstream user: its id, display name and email, and whether the upstream
    verified that email. A directory also gives the user's other addresses (`emails`) and
    whether it lists the user as deactivated (`active` false); Loom reads those two only
    from the org's identity source."""

    id: str
    name: str = ""
    email: str = ""
    email_verified: bool = False
    emails: tuple[str, ...] = ()
    active: bool = True


@dataclass(frozen=True, repr=False)
class IdentityGroup:
    """One upstream group: its id, which is the name access lists use for it, and the
    verified emails of its members. `complete` is false when not every member was read.
    A directory also gives the group's display name, its own addresses (`emails`) and the
    ids of the groups it holds (`member_groups`), whose members are its members too; Loom
    reads those three only from the org's identity source."""

    id: str
    members: tuple[str, ...] = ()
    complete: bool = True
    display_name: str = ""
    emails: tuple[str, ...] = ()
    member_groups: tuple[str, ...] = ()


@dataclass(frozen=True, repr=False)
class IdentityPage:
    """What one upstream call of an identity read answered."""

    users: tuple[IdentityUser, ...] = ()
    groups: tuple[IdentityGroup, ...] = ()


class IdentityReader(Protocol):
    """The users and groups of a source's upstream, read only in an identity turn."""

    def identities(self, *, deadline: float) -> AsyncIterator[IdentityPage]:
        """The source's users and groups, one page an upstream call. Every user comes
        before any group. A member is a verified email of a user read in this pass; a
        member without one is left out. A failure raises `ReaderError`."""
        ...


@runtime_checkable
class CallsPerStep(Protocol):
    """A reader whose one step (a page, a fetch) may send the upstream more than one
    call, such as a listing level or a follow-up. The turn sets `before_call` to wait for
    its share of the upstream budget, and the reader awaits it before each call of a step
    after the first, which the turn's own step allowed: every call the upstream gets is
    then one step of the share. A removal check is no step of the turn: the reader awaits
    `before_call` before its first call too, so a check that calls nothing spends none.
    `calls` counts the calls it handed on to be sent (a mapped reader's to its binder),
    which the turn's log line names."""

    before_call: Callable[[], Awaitable[None]]
    calls: int


@runtime_checkable
class Paced(Protocol):
    """A reader with a pace of its own, which ends a step whose next request it would
    start only past the step's deadline (`StepSpent`). `paced_s` grows by the pace's
    interval with each request the reader starts: over a run of requests, how long
    after the first of them the pace alone lets the next start at the soonest."""

    def paced_s(self) -> float: ...


@runtime_checkable
class OriginalReader(Protocol):
    """A reader whose documents may name an original (`SyncDocument.original`), each of
    them when `reads_files` is True. Each listed document that may name one carries its
    own checkpoint (`Listed.checkpoint`), so a turn that gives up a file can resume the
    listing after it."""

    reads_files: bool

    def open_original(
        self, original: OriginalRow, *, deadline: float
    ) -> AbstractAsyncContextManager[AsyncIterator[bytes]]:
        """The bytes of `original`, a chunk at a time, read once the context is entered.
        Entering raises `ObjectMissing` or `ObjectRefused` for an object the store does
        not serve, `ObjectMismatch` for one whose size is not the row's or that the store
        serves encoded, and `ReaderError` for any other failure; the chunks raise
        `ObjectMismatch` for bytes that are not the row's, before the last chunk is
        given, so a body that carries them ends short."""
        ...


@runtime_checkable
class ReportsOptions(Protocol):
    """A reader that reports its profile's options and its own counts for the turn,
    which the turn's last commit carries for the source's readers to see. Neither holds
    a credential or a document's id, title or text.

    The server refuses the whole commit when either breaks the commit op's bounds, and
    the turn then ends `stopped` without its last commit. Each holds at most 16 keys,
    a lower-case letter then up to 39 lower-case letters, digits or `_`. A count is a
    whole number of 0 or more. An option is a bool, a whole number from 0 to
    10,000,000, a text of at most 200 characters, None, or one level of nesting: a map
    of such values other than None, under keys of the same form. The options are at
    most 4,096 bytes as JSON."""

    def options(self) -> dict[str, Any]: ...

    def counters(self) -> dict[str, int]: ...


@runtime_checkable
class ReportsContract(Protocol):
    """A reader that declares the table contract it reads under and what the turn's
    contract checks found: every last commit of the turn reports `contract_summary()`,
    the commit's `table_contract`, so a refused grant reaches the source's row. A
    check's text names a column, a type or a grant, never a value."""

    def contract_summary(self) -> dict[str, Any]: ...


@runtime_checkable
class Profiled(Protocol):
    """A reader that reads each record through a field profile before it builds the
    record's document: `fields_digest` names the profile, '' for none, and each document
    it builds carries it; `field_counts` is what the profile did over the turn's
    fetches."""

    fields_digest: str
    field_counts: FieldCounts


@runtime_checkable
class RevisionCarriesAccess(Protocol):
    """A reader whose listed revision names when each document's access list was read
    upstream, when `revision_carries_access` is True: a list read again is a new
    revision, so a copy at the listed revision holds the newest list the upstream has,
    and a mirrored turn never fetches it again only to read its list."""

    revision_carries_access: bool


@runtime_checkable
class RemovalNeedsProof(Protocol):
    """A reader whose answers prove a removal only once the conformance harness proved
    them for its spec, when `removal_needs_proof` is True. The turn acts on its `gone`
    answers, `removed`'s and a page's, only when its claim names `removal_evidence`
    proven, and retires a copy its complete listing leaves unnamed (`absence_retires`)
    only when the claim names `complete_enumeration`."""

    removal_needs_proof: bool


@runtime_checkable
class ReadsMailboxes(Protocol):
    """A reader that reports the evidence of the mailboxes its mapping names: each one's
    `address`, `type`, `converted_from` and `credential_scope`, '' when unreported, or
    `failed` when its read failed. The server decides from it which mailboxes the
    source may read."""

    async def mailbox_evidence(self, *, deadline: float) -> list[dict[str, Any]]: ...


@runtime_checkable
class FollowsMoves(Protocol):
    """A reader whose `fetch` may answer a document under another id than the one it
    was listed at, when `follows_moves` answers True. A listing names where a document
    was, so the id it moved to is known only from the upstream. A fetch that failed
    after the move still names the id through `moved_to`. A listed document that holds
    no copy and gets no put, after `over_cap` or `over_budget`, or older than the turn's
    item floor, is not fetched: when a full listing leaves a copy unnamed, the engine
    asks `locate` where such documents live instead, about those the floor kept out
    only while `removed` does not report the unnamed copy gone."""

    def follows_moves(self) -> bool: ...

    async def locate(self, document_id: str, *, deadline: float) -> str | None:
        """The id the document `document_id` moved to, as its fetch would answer it,
        from the fewest requests that tell; None when it did not move. A failure raises
        `ReaderError` as `fetch` does, and `moved_to` then names a move found first."""
        ...

    def moved_to(self, document_id: str) -> str | None:
        """The id this turn's fetch or `locate` of `document_id` found the document
        moved to, also when that call failed there; None when it found no move, or
        found nothing at that id."""
        ...


@runtime_checkable
class ConfirmsAbsence(Protocol):
    """A reader whose complete listing may leave out a document that moved while it ran,
    as a walk newest first leaves out a row an edit moved above its cursor. Before the
    engine reports absent the copies a full listing did not name, it asks `still_held`
    about them, one of `held_batches` a call, and reports only those the upstream no
    longer holds."""

    def held_batches(self, document_ids: list[str]) -> Iterator[list[str]]:
        """`document_ids` in order, cut into batches that one request to the upstream
        can name, each of one id at least."""
        ...

    async def still_held(self, document_ids: list[str], *, deadline: float) -> set[str]:
        """The ids of `document_ids` the upstream still holds, in one request. A
        failure raises `ReaderError`, which ends the turn as at any step."""
        ...
