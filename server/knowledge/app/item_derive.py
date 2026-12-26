"""The re-derivation of a source's stored items after a profile change
(`knowledge_item_derive`; docs/architecture/links.md#re-deriving-after-a-profile-change).

A profile apply, or a build that applies a profile class the last lap did not, starts a
lap over the source's live items in address order (`domain.item_derive.due`). A page's
own reads take keys, revisions and derivation records, never text; each item whose
record is behind is derived again from its stored row, read under its claim
(`item_links_write.catch_up`): no upstream fetch. An item behind on its key outputs
whose strip rules changed too is stripped again first (`boilerplate.restrip`), a write
that keys its chunks. Any other behind on its key outputs has its text read first: one
whose chunks already hold the profile's keys is derived with that check, and any other
is written again through the write path with its stored vectors reused (`_rewrite`), so
its chunks take the keys. The lap's state, a cursor and its counts, is a
`loom.code_index_state` row its turn lease holder writes; a namespace admin's cancel or
resume is a row of its own beside it (`set_derivation`).

A settled source reads no item text: a pass costs one state read and one profile read an
org, and at most once per `REPAIR_EVERY_S` the source's turn lease, a read of its rows,
its highest document version and a state write, then, when the version moved, a page of
the records a failed wave left `pending`, a check a page, until one comes back short.
Only the end of a lap reads which records are still behind. After the source rounds, the
pass gives the items stored before the link writers ran that no lap walks their lookup
alias, one namespace at a time, once (`_alias_round`).

A mirrored source is handled inside its private diagnostic scope, as the turn backfill
handles it: a failure leaves only the code `SYNC_FAILED`, and its counts are no pass's.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import logging
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from itertools import batched, chain
from typing import Any, Final, Literal

from server.auth.machines import rollout_refusal
from server.code.app.index.pass_budget import rotate_to
from server.core import leases, org_registry
from server.core.ch import sequential_reads
from server.core.ch_errors import store_wide
from server.core.error_summary import error_summary
from server.core.errors import LoomServerError, PreconditionFailedError
from server.core.naming import is_mirror_name
from server.embedding.embedder import get_embedder
from server.knowledge.api.models_sources import KnowledgeSourceDerivation
from server.knowledge.app import (
    anchoring,
    boilerplate,
    copy_rewrite,
    item_links_write,
    key_outputs,
    mirrors,
    private_sync,
    source_profile,
)
from server.knowledge.app.source_sync import SourceTally
from server.knowledge.domain.item_derive import (
    BUSY,
    REFETCH_PENDING,
    RETRY_KEPT,
    TEXT_CHECK_ITEMS,
    AliasOrgRow,
    Control,
    DeriveState,
    Phase,
    behind,
    due,
    repair_due,
    text_check_due,
    text_check_from,
    wire_state,
)
from server.knowledge.domain.item_links import AliasReason, LiveAlias
from server.knowledge.domain.legal_holds import source_names_of
from server.knowledge.domain.source_profile import (
    KEYS_CLASS,
    ProfileUnreadable,
    StoredProfile,
    digest_parts,
    needs_refetch,
    strip_entries,
    stripped_by,
    with_text,
)
from server.knowledge.domain.sources import (
    DERIVE_ALIAS_REPAIR_KEY,
    DERIVE_ALIASES_KEY,
    MIRRORED_ACCESS,
    NAMESPACE_ACCESS,
    SYNC_WORKER_ACTOR,
    TURN_LEASE_TTL_S,
    KnowledgeSource,
    governed,
    home,
    item_derive_keys,
    json_object,
    mirror_synced,
    served,
    source_key,
    turn_lease_name,
)
from server.knowledge.store import chunks as chunks_store
from server.knowledge.store import discussion_turns
from server.knowledge.store import documents as documents_repo
from server.knowledge.store import item_derive as store
from server.knowledge.store import item_links as item_links_store
from server.knowledge.store import sources as source_store
from server.knowledge.store.documents import DocumentRow
from server.knowledge.store.item_derive import KeyRow, NamespaceKey
from server.knowledge.store.item_links import DerivationRecord
from server.llm import customer
from server.memory.app.provenance import writer_actor
from server.memory.domain.provenance import pipeline_actor
from server.observability.metrics import record_links_deferred
from server.settings import settings
from server.workers import pass_context
from server.workers.status import set_worker_identity

log = logging.getLogger("loom.knowledge.item_derive")

WORKER: Final = "knowledge_item_derive"
KEYS_PER_READ: Final = 2_000  # not a setting: keys one page read returns (keys, no text)
TEXT_BATCH: Final = 50  # not a setting: stored rows one read returns (about 2.5 MB)
# The share of the pass deadline in which pages start; the rest is the margin for the
# page under way.
_BUDGET_SHARE: Final = 0.8  # not a setting: the shape of every cursor-resumed worker
# How much longer each next key read of a turn is than the last, while the reads find
# too few items behind.
_GROWTH: Final = 4


@dataclass
class Tally:
    """What a pass did to the namespace-access sources and the alias catch-up."""

    sources: int = 0  # sources a page ran for
    examined: int = 0  # page keys the laps walked past
    derived: int = 0  # items derived again under their claims
    rewritten: int = 0  # items written again for their key outputs
    key_texts_read: int = 0  # stored rows read to compare their key outputs
    strip_texts_read: int = 0  # stored rows read to strip them again
    unprocessed: int = 0  # items the laps gave up on
    busy: int = 0  # items left for the next pass: their claims held, or the time spent
    aliases_written: int = 0  # items no lap walks given their lookup alias

    def any(self) -> bool:
        return any(dataclasses.astuple(self))


@dataclass
class DerivePassResult:
    """One pass. A mirrored source adds only to `failed` and `errors`, as `SYNC_FAILED`."""

    private_work: bool = False  # a mirrored source was reached
    counted: Tally = field(default_factory=Tally)
    leased: int = 0  # sources whose turn lease another holder kept
    failed: int = 0
    errors: list[str] = field(default_factory=list)
    sources: SourceTally = field(default_factory=SourceTally)


@dataclass
class _Work:
    """A source with page work this pass: its profile, the class digests this build
    applies under it, whether its first page of the pass ran, and the addresses its pages
    tried this pass, which wait for the next one so an attempt counts a pass."""

    src: KnowledgeSource
    profile: StoredProfile
    wanted: dict[str, str]
    turned: bool = False
    tried: set[str] = field(default_factory=set)


class _Rows:
    """The pass's read of every re-derivation row (`store.read_states`): what decides
    whether a source has page work; a page reads its source's rows whole."""

    def __init__(self, rows: Sequence[Mapping[str, Any]]) -> None:
        self.keyed: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.by_id: dict[tuple[str, str], dict[str, Any]] = {}
        for r in rows:
            org, ns, key = str(r["org"]), str(r["namespace"]), str(r["state_key"])
            self.keyed[(org, ns, key)] = self.by_id[(org, key)] = r["detail"]

    def of(self, src: KnowledgeSource, key: str) -> dict[str, Any]:
        """A row of `src`: under its namespace, or a mirrored source's, keyed by its id,
        under whichever mirror holds it."""
        if src.access == MIRRORED_ACCESS:
            return self.by_id.get((src.org, key), {})
        return self.keyed.get((src.org, src.namespace, key), {})

    def aliases(self) -> dict[str, _AliasOrg]:
        """Each org's alias catch-up as its org row holds it (`AliasOrgRow`). Where an
        org under way stands is its namespace rows' (`_place`)."""
        return {
            org: _AliasOrg(org, AliasOrgRow.of(detail))
            for (org, ns, key), detail in self.keyed.items()
            if key == DERIVE_ALIASES_KEY and not ns
        }


def _cursor_of(src: KnowledgeSource) -> str:
    return source_key(src.org, src.namespace, src.name)


def _wanted(
    stored: StoredProfile, kind: str, *, links: bool, served_text_open: bool
) -> dict[str, str]:
    """The class digests this build applies under `stored`, a source of `kind`'s
    (`item_links_write.applied_digests`): the derive's with the kind's default rules under
    its gate's answer `links` (`source_profile.applied_profile`), and the write path's
    under `stored` alone, as a write keys its chunks, with the `text` part once every
    replica derives from the text a read serves (`served_text_open`:
    `item_links_write.served_open`). A lap that targets that part is foreign to a process
    whose answer still reads closed (`domain.item_derive.due`), so only a process that
    compares it walks the lap."""
    applied = source_profile.applied_profile(stored, kind, links=links).profile
    digests = item_links_write.applied_digests(stored.profile, applied)
    return with_text(digests, served_text_open)


async def run_pass(*, deadline_s: float) -> DerivePassResult:
    """Round-robin pages over the sources with page work, from where the last pass
    stopped, then the alias catch-up; no page starts past `_BUDGET_SHARE` of
    `deadline_s`. Before every live replica runs the link writers nothing runs. The
    counts are declared on every pass, outside every private scope, zeros included."""
    result = DerivePassResult()
    stop_at = time.monotonic() + deadline_s * _BUDGET_SHARE
    left: list[_Work] = []
    try:
        if not await item_links_write.links_open():
            pass_context.mark_idle()
            return result
        refused = await org_registry.work_refused()
        found = [
            s
            for s in await source_store.all_active_sources()
            if governed(s) and org_registry.takes_work(s.org, refused)
        ]
        inactive = await source_store.inactive_namespaces(
            sorted({(s.org, s.namespace) for s in found})
        )
        found = [s for s in found if (s.org, s.namespace) not in inactive]
        rows = _Rows(await store.read_states())
        work = await _with_work(found, rows, result)
        left = await _rounds(work, result, stop_at)
        if time.monotonic() < stop_at:
            await _alias_round(refused, rows, _lapped(found), result, stop_at)
        result.sources.note("item_derive", {s.org for s in found})
    finally:
        pass_context.public_counts(**dataclasses.asdict(result.counted))
    # A pass that reached a mirror is never idle: the schedule would carry a bit of it.
    if not (left or result.private_work or result.counted.any() or result.failed):
        pass_context.mark_idle()
    return result


async def _with_work(
    found: Sequence[KnowledgeSource], rows: _Rows, result: DerivePassResult
) -> list[_Work]:
    """The sources of `found` with page work, a repair or a served-text check due, from
    where the last pass stopped: their profiles read in one statement an org, never one a
    source."""
    by_org: dict[str, list[KnowledgeSource]] = defaultdict(list)
    for s in found:
        by_org[s.org].append(s)
    profiles: dict[str, StoredProfile] = {}
    for org, srcs in sorted(by_org.items()):
        try:
            profiles |= await source_profile.read_org(org, srcs)
        except Exception as e:  # noqa: BLE001 — one org's profile read must not stop the others
            result.failed += len(srcs)
            result.errors.append(f"{org}: profiles: {type(e).__name__}")
    # each kind's gate once: while one cannot be read, no derive of its sources runs
    gates = await source_profile.kind_gates(s.kind for s in found)
    now = time.time()
    served_text_open = await item_links_write.served_open()
    work = []
    for s in found:
        if (stored := profiles.get(s.source_id)) is None or (links := gates[s.kind]) is None:
            continue
        wanted = _wanted(stored, s.kind, links=links, served_text_open=served_text_open)
        key, control_key = item_derive_keys(s)
        state = DeriveState.of(rows.of(s, key), s.source_id)
        control = Control.of(rows.of(s, control_key), s.source_id)
        d = due(state, control, stored.version, wanted, now)
        if d.work or repair_due(d.state, now) or text_check_due(d.state, wanted, now):
            work.append(_Work(s, stored, wanted))
    return rotate_to(work, pass_context.resume_cursor(), key=lambda w: _cursor_of(w.src))


async def _rounds(work: list[_Work], result: DerivePassResult, stop_at: float) -> list[_Work]:
    """Rounds of one page a source until no source has page work or the time is spent;
    the sources left."""
    exhausted = functools.partial(_spent, stop_at)
    while work:
        kept: list[_Work] = []
        for i, w in enumerate(work):
            if exhausted():
                pass_context.set_cursor(_cursor_of(w.src))
                return [*kept, *work[i:]]
            # A pass stopped inside this page resumes at the next source.
            pass_context.set_cursor(_cursor_of(work[(i + 1) % len(work)].src))
            pass_context.check_stop()
            if await _turn(w, result, exhausted):
                kept.append(w)
            w.turned = True
        work = kept
    return work


def _spent(stop_at: float) -> bool:
    return time.monotonic() >= stop_at or pass_context.stop_requested()


async def _turn(w: _Work, result: DerivePassResult, exhausted: Callable[[], bool]) -> bool:
    """One page of `w`'s source under its turn lease; whether it has more page work."""
    if mirror_synced(w.src):
        result.private_work = True
        with private_sync.scope():
            return await _mirrored_turn(w, result, exhausted)
    try:
        async with _source_lease(w.src):
            more = await _source_page(w, result.counted, exhausted)
    except (leases.LeaseBusy, leases.LeaseLost):
        result.leased += 1
        return False
    except Exception as e:  # noqa: BLE001 — one source's failure must not stop the others
        result.sources.handled(w.src, kind=type(e).__name__)
        result.failed += 1
        result.errors.append(f"{_cursor_of(w.src)}: {type(e).__name__}")
        log.warning("%s: %s failed: %s", WORKER, _cursor_of(w.src), error_summary(e))
        return False
    if not w.turned:
        result.sources.handled(w.src)
        result.counted.sources += 1
    return more


async def _mirrored_turn(w: _Work, result: DerivePassResult, exhausted: Callable[[], bool]) -> bool:
    """A mirrored source's page, inside its private scope: the mirror is read under it,
    its figures go to a tally nobody reads, and any failure is one `SYNC_FAILED` with no
    log record."""
    try:
        if not w.src.mirror:
            mirror = await mirrors.live_mirror(w.src.org, w.src.namespace)
            if not mirror:
                return False
            w.src = replace(w.src, mirror=mirror)
        async with _source_lease(w.src):
            more = await _source_page(w, Tally(), exhausted)
    except (leases.LeaseBusy, leases.LeaseLost):
        return False
    except Exception:  # noqa: BLE001 — one source's failure must not stop the others; a code only
        result.sources.handled(w.src, kind="SYNC_FAILED")
        result.failed += 1
        result.errors.append(f"{_cursor_of(w.src)}: SYNC_FAILED")
        return False
    if not w.turned:
        result.sources.handled(w.src)
    return more


@contextlib.asynccontextmanager
async def _source_lease(src: KnowledgeSource) -> AsyncIterator[None]:
    """The lease every sync turn of `src` takes, so the sync and the re-derivation never
    write one source at once; its writes are the sync's, as the items are
    (`pipeline_actor`), and its model calls and statements are its org's, as a sync
    turn's are (`customer.for_org`). The registration's namespace is on the pass row."""
    pass_context.set_namespace(src.namespace)
    set_worker_identity(WORKER, org=src.org, namespace=src.namespace)
    async with leases.cluster_lease(
        turn_lease_name(src.org, src.namespace, src.name), ttl_s=TURN_LEASE_TTL_S
    ):
        with customer.for_org(src.org, namespace=src.namespace), pipeline_actor(SYNC_WORKER_ACTOR):
            yield


async def _source_page(w: _Work, figures: Tally, exhausted: Callable[[], bool]) -> bool:
    """One page of the source's lap, or its repair check, with its state and control rows
    read again under the lease, whose holder alone writes the state; the state filed when
    it changed. An idle source's check for items a build that derives from the stored
    text derived (`_Page.unstamped`) starts a catch-up lap when it finds one. Whether the
    lap has more page work."""
    src = w.src
    namespace, tag = home(src)
    key, control_key = item_derive_keys(src)
    with sequential_reads():
        held = await store.read_keyed(src.org, [(namespace, key), (namespace, control_key)])
    was = DeriveState.of(held.get((namespace, key), {}), src.source_id)
    control = Control.of(held.get((namespace, control_key), {}), src.source_id)
    now = time.time()
    st, work, started = due(was, control, w.profile.version, w.wanted, now)
    page = _Page(namespace, tag, w, st, figures)
    if not work and text_check_due(st, w.wanted, now) and await page.unstamped(now):
        st.start(Phase.CATCH_UP, w.profile.version, w.wanted, now)
        work = started = True
    if started:
        st.total = await store.live_count(src.org, namespace, tag)
    lost = sum(st.unprocessed.values())
    more = False
    if work:
        more = await page.run(exhausted=exhausted)
    elif repair_due(st, now):
        await page.repair(now)
    figures.unprocessed += max(0, sum(st.unprocessed.values()) - lost)
    if st.stored() != was.stored():
        await source_store.write_backfill_state(src.org, namespace, key, st.stored())
    return more


@dataclass
class _Page:
    """One page of a source's lap: its home, its work (the source and its profile) and
    its state."""

    namespace: str
    tag: str
    work: _Work
    st: DeriveState
    figures: Tally
    # the copies the page leaves to try again: a claim held, a wave failed, the time left,
    # a write refused
    unsettled: set[str] = field(default_factory=set)
    # the copies the page derived or wrote that a changed strip rule left lacking text
    # only a fetch restores
    refetch: set[str] = field(default_factory=set)

    def _due(self, k: KeyRow, recs: Mapping[str, DerivationRecord]) -> bool:
        return behind(recs.get(k.source_uri), k.revision, self.work.wanted) and not (
            self.st.given_up(k.source_uri, k.revision)
        )

    def _on_keys(self, rec: DerivationRecord | None) -> bool:
        """Whether the item's record is behind on the key outputs: its text decides
        whether its chunks take other keys."""
        held = digest_parts(rec.profile_digest if rec else "").get(KEYS_CLASS, "")
        return held != self.work.wanted.get(KEYS_CLASS, "")

    async def run(self, *, exhausted: Callable[[], bool]) -> bool:
        """The addresses to try again that no page of this pass tried (so an attempt
        counts a pass), then the next keys of the lap (`_walk`): each item behind derived
        again, up to the sync's documents a turn. Whether the source has more page work
        this pass: keys to walk, the lap's end check to read, or addresses to try again
        that no page of this pass tried."""
        org, ns, tag, st = self.work.src.org, self.namespace, self.tag, self.st
        tried = self.work.tried
        per_turn = settings.knowledge_source_sync_documents_per_turn
        retry = [u for u in st.retry if u not in tried][:per_turn]
        taken = set(retry)
        st.retry = [u for u in st.retry if u not in taken]
        tried |= taken
        recs: dict[str, DerivationRecord] = {}
        todo: list[KeyRow] = []
        gone: list[str] = []
        if retry:
            with sequential_reads():
                live = await store.keys_at(org, ns, tag, retry)
                recs = await item_links_store.derivation_records(
                    org, ns, [k.source_uri for k in live]
                )
            st.forget_moved(dict.fromkeys(taken, 0) | {k.source_uri: k.revision for k in live})
            todo = [k for k in live if self._due(k, recs)]
            # A retried address with no live copy was deleted: its catch-up retracts it,
            # unless the retract was given up on (at revision 0).
            gone = sorted(
                u for u in taken.difference(k.source_uri for k in live) if not st.given_up(u, 0)
            )
        if st.lap and not st.walked:
            todo += await self._walk(per_turn - len(todo), recs)
        revisions = {k.source_uri: k.revision for k in todo}
        tried.update(revisions)
        keyed: list[KeyRow] = []
        plain: list[str] = []
        for k in todo:
            if self._on_keys(recs.get(k.source_uri)):
                keyed.append(k)
            else:
                plain.append(k.source_uri)
        restrips = boilerplate.Restrips()
        checked = await self._keyed(keyed, exhausted, restrips)
        await self._catch_up([*plain, *checked, *gone], revisions, checked, exhausted, restrips)
        self.figures.strip_texts_read += restrips.texts_read
        self._note_later(restrips, revisions)
        self._count_kept(restrips)
        if self.refetch:
            st.count(REFETCH_PENDING, len(self.refetch))
        await self._lap_end()
        untried = any(u not in tried for u in st.retry)
        keys_left = st.lap and not st.walked
        end_check_next = st.lap and st.walked and not st.retry
        return untried or keys_left or end_check_next

    async def _walk(self, room: int, recs: dict[str, DerivationRecord]) -> list[KeyRow]:
        """The lap's next items behind, up to `room`, from reads of the keys past the
        cursor with their records (into `recs`): the first `room` keys long, each next
        `_GROWTH` times the last while they find too few, at most KEYS_PER_READ keys a
        turn. An address a page of this pass took from the retry list is passed over, so
        an attempt counts a pass. The cursor stops at the last key examined, the last
        item taken, so a lap where every item is behind reads each key once, and one
        where few are reads KEYS_PER_READ keys a turn in a few statements."""
        org, ns, tag, st = self.work.src.org, self.namespace, self.tag, self.st
        tried = self.work.tried
        found: list[KeyRow] = []
        read, n = 0, room
        while len(found) < room and not st.walked and read < KEYS_PER_READ:
            n = min(n, KEYS_PER_READ - read)
            with sequential_reads():
                rows = await store.page_keys(org, ns, tag, after=st.cursor, n=n)
                recs |= await item_links_store.derivation_records(
                    org, ns, [k.source_uri for k in rows]
                )
            read += len(rows)
            examined = 0
            for k in rows:
                if len(found) >= room:
                    break
                examined += 1
                if k.source_uri not in tried and self._due(k, recs):
                    found.append(k)
            self._advance(rows, examined, asked=n)
            n *= _GROWTH
        return found

    async def _keyed(
        self,
        rows: Sequence[KeyRow],
        exhausted: Callable[[], bool],
        restrips: boilerplate.Restrips,
    ) -> dict[str, tuple[int, str]]:
        """By TEXT_BATCH, strip again the items behind on their key outputs whose strip
        rules changed too (`boilerplate.restrip`, into `restrips`): that write keys their
        chunks and derives them, and one whose write a later try may pass is neither
        checked nor written (`_note_later`). Then read the text of the others: one whose
        live chunks hold the keys a write under the profile gives them is checked, by
        revision and `keys` digest, for its derive to stamp; any other is written again,
        and joins `refetch` once written when a changed strip rule left it lacking text
        only a fetch restores. Once `exhausted()`, no text is read and nothing is
        written: the items not reached are tried first next pass, so the page ends and
        files its state. The ones checked."""
        if not rows:
            return {}
        src, ns = self.work.src, self.namespace
        stored = self.work.profile
        strips = strip_entries(stored.profile)
        model = get_embedder().model_name
        # The extractors with a key output, compiled off the event loop as a write's are.
        loaded = await asyncio.to_thread(
            source_profile.compiled_extractors, stored.profile, keys=True
        )
        digest = self.work.wanted.get(KEYS_CLASS, "")
        checked: dict[str, tuple[int, str]] = {}
        unreached: list[str] = []
        for batch in batched(rows, TEXT_BATCH):
            if exhausted():
                unreached += [k.source_uri for k in batch]
                continue
            await boilerplate.restrip(src, stored, ns, [k.source_uri for k in batch], restrips)
            at: dict[str, int] = {}
            for k in batch:
                if k.source_uri in restrips.written:  # its write derived it
                    self.st.settled(k.source_uri, k.revision)
                    self.figures.rewritten += 1
                elif k.source_uri not in restrips.later:
                    at[k.source_uri] = k.revision
            if not at:
                continue
            # not served: the text keys each item's chunks or is written again as stored;
            # only revisions and digests leave

            # A copy written since the page's read was derived by that write.
            docs = [
                r
                for r in await documents_repo.get_many_by_uris(src.org, ns, list(at))
                if at.get(r.source_uri) == r.revision
            ]
            self.figures.key_texts_read += len(docs)
            held = await chunks_store.live_keys_by_uri(
                src.org, ns, [r.source_uri for r in docs], embedding_model=model
            )
            # The highest numbers a range check of a key output reads, as a write reads them.
            known = await source_profile.known_numbers(
                src.org,
                ns,
                stored.profile,
                loaded,
                [item_links_write.owner_address(r.source_uri) for r in docs],
            )
            keys = await anchoring.off_loop(
                sum(len(r.content) for r in docs),
                functools.partial(_document_keys, stored, loaded.compiled, known, docs),
            )
            for r in docs:
                if keys[r.source_uri] == held.get(r.source_uri, frozenset()):
                    checked[r.source_uri] = (r.revision, digest)
                elif exhausted():
                    unreached.append(r.source_uri)
                elif await self._rewrite(r) and needs_refetch(
                    stripped_by(json_object(r.metadata)), strips
                ):
                    self.refetch.add(r.source_uri)
        self._defer_busy(unreached)
        return checked

    async def _rewrite(self, row: DocumentRow) -> bool:
        """Write the stored row again through the write path, for its chunks to take the
        profile's keys (`copy_rewrite.rewrite`): the same text as the sync's, its author
        kept, over the version read, with its stored vectors reused. A write that took
        the item since derived it. A failure of the store (`store_wide`) raises; any
        other (`too_large`, a required suite's checks, a statement past its deadline)
        counts against the item's revision alone, and the page goes on. Whether this
        write landed."""
        try:
            # its source link and date included
            landed = await copy_rewrite.rewrite(
                row,
                content=row.content,
                description=row.description,
                metadata=json_object(row.metadata),
            )
        except Exception as e:  # re-raised if the store failed; else it fails this item alone
            if store_wide(e):
                raise
            if not isinstance(e, LoomServerError) and not mirror_synced(self.work.src):
                # The source, never the item's address.
                log.warning(
                    "%s: %s: a rewrite failed: %s",
                    WORKER,
                    _cursor_of(self.work.src),
                    error_summary(e),
                )
            self.st.note_failure(row.source_uri, row.revision, copy_rewrite.refusal(e))
            self.unsettled.add(row.source_uri)
            return False
        if landed:
            self.st.settled(row.source_uri, row.revision)
            self.figures.rewritten += 1
        return landed

    async def _catch_up(
        self,
        uris: Sequence[str],
        revisions: Mapping[str, int],
        checked: Mapping[str, tuple[int, str]],
        exhausted: Callable[[], bool],
        restrips: boilerplate.Restrips,
    ) -> None:
        """Derive `uris` again under their claims, under the page's profile, each copy
        `restrips` names not stripped again, with no read of the source's other `pending`
        records: the lap's end check and the repair read those. The ones a claim held, or
        the pass's time left, are tried first next pass, and so are those of a wave a
        failure of the store stopped (`store_wide`), with every wave still to run. A wave
        that fails on one item's text, which no retry would pass, `catch_up` splits down
        to the item that fails, which it answers as a wave of one. One that fails past
        its statement deadline, which an item's own size can cause, does not say which
        of its items failed: each runs again in a wave of its own. A wave of one that
        fails counts a failed pass of its item at its revision in `revisions`, 0 for a
        deleted one. An item that failed a pass before starts in a wave of its own, so
        it fails no other item's wave again, and one a wave derived or retracted keeps no
        failed pass; one whose re-strip a later try may pass is not derived
        (`_note_later`). A copy a changed strip rule left without text only a fetch
        restores joins `refetch` once derived: the sync fetches it the next time a
        listing names it."""
        st = self.st
        waves: deque[list[str]] = deque()
        rest: list[str] = []
        for uri in uris:
            if st.has_failed(uri, revisions.get(uri, 0)):
                waves.append([uri])
            else:
                rest.append(uri)
        if rest:
            waves.appendleft(rest)
        busy: list[str] = []
        refetch: list[str] = []
        while waves:
            asked = waves.popleft()
            done = await item_links_write.catch_up(
                self.work.src,
                asked,
                exhausted,
                keys_checked=checked,
                pending=False,
                refetch=refetch,
                restrips=restrips,
                profile=self.work.profile,
            )
            self.figures.derived += done.derived
            busy += done.left
            failed = (wave for wave, _e in done.failed)
            for uri in set(asked).difference(done.left, restrips.later, *failed):
                st.settled(uri, revisions.get(uri, 0))
            for wave, error in done.failed:
                if store_wide(error):
                    busy += [*wave, *chain.from_iterable(waves)]
                    waves.clear()
                elif len(wave) > 1:
                    waves.extend([u] for u in wave)
                else:
                    st.note_failure(wave[0], revisions.get(wave[0], 0), copy_rewrite.refusal(error))
                    self.unsettled.add(wave[0])
        self._defer_busy(busy)
        self.refetch.update(refetch)

    def _note_later(self, restrips: boilerplate.Restrips, revisions: Mapping[str, int]) -> None:
        """Count a failed pass of each copy whose re-strip a later try may pass, under its
        reason, as a failed key rewrite counts one: the page neither wrote nor derived
        it, so it is tried again first next pass until the lap gives it up. The re-strip
        marked its record `pending`, so once given up the sync's catch-up of any source
        kind strips it at a later turn: FAILED_RETRY_S after its last try when its failure
        was its own (`boilerplate.restrip`)."""
        for uri, reason in restrips.later.items():
            self.st.note_failure(uri, revisions.get(uri, 0), reason)
            self.unsettled.add(uri)

    def _count_kept(self, restrips: boilerplate.Restrips) -> None:
        """Count each copy a re-strip kept at its stored text under its reason
        (`copy_rewrite.refusal`: `checks_required`, the write path's refusal or a
        program's own error's type, as a failed key rewrite counts) once the page
        derived or wrote it: one the page leaves to try again counts at the page that
        settles it, and one whose key rewrite was refused, or whose wave failed, counts
        under that error alone, once given up."""
        for uri, reason in restrips.kept.items():
            if uri not in self.unsettled:
                self.st.count(reason)

    def _defer_busy(self, uris: Sequence[str]) -> None:
        """Try `uris` first next pass: a claim held them, or the time or a failure of the
        store left them."""
        self.unsettled.update(uris)
        for uri in uris:
            self.st.defer(uri, BUSY)
        self.figures.busy += len(uris)

    def _advance(self, rows: Sequence[KeyRow], examined: int, *, asked: int) -> None:
        """The cursor past the first `examined` of `rows`, a read of `asked` keys: the
        lap walked the source's last key once a read that came back short is examined
        to its end."""
        st = self.st
        if examined:
            st.cursor = rows[examined - 1].source_uri
            st.done += examined
            st.total = max(st.total, st.done)
            self.figures.examined += examined
        if examined == len(rows) < asked:
            st.walked = True

    async def _lap_end(self) -> None:
        """Once the lap walked the source's last key and nothing is left to try again: a
        read of up to RETRY_KEPT items still behind (a sync wrote them under the old
        profile in a pass that started before the apply), past the last address the read
        before found, tried again first; the lap ends once a read comes back short and
        its items were tried. Since each read starts past the last, an item that stays
        behind is tried once more, and the lap ends however many do."""
        st = self.st
        if not (st.lap and st.walked) or st.retry:
            return
        org, ns, tag = self.work.src.org, self.namespace, self.tag
        if not st.swept:
            # Sequential: it reads the records this page's derives just wrote.
            with sequential_reads():
                found = await store.behind_uris(
                    org, ns, tag, self.work.wanted, after=st.swept_to, n=RETRY_KEPT
                )
            st.retry = [u for u, revision in found if not st.given_up(u, revision)]
            st.swept_to = found[-1][0] if found else st.swept_to
            st.swept = len(found) < RETRY_KEPT
        if st.swept and not st.retry:
            st.finish(time.time())

    async def unstamped(self, now: float) -> bool:
        """Whether a build that derives from the stored text derived an item of the
        source, as one does after a rollback below the gate: no lap finds it, since the
        lap's target holds the `text` part already. A read, with no FINAL, of up to
        TEXT_CHECK_ITEMS record versions without the part past `text_check_from`, by
        (version, address), then of the live keys and newest records of the items they
        name, as a lap's page reads them: an item behind there that the last lap did not
        give up on starts a catch-up lap. A full page with none, of versions a later
        one replaced or of items given up on, leaves the next pass to read past it
        (`DeriveState.text_checked`). A failed check waits its hour as one that ended, so
        the repair still runs; it logs the source, never an address."""
        st, src = self.st, self.work.src
        try:
            with sequential_reads():
                found = await item_links_write.unstamped_since(
                    src, self.namespace, text_check_from(st), limit=TEXT_CHECK_ITEMS
                )
                behind_any = bool(found) and await self._behind_among([u for u, _v in found])
        except Exception as e:  # noqa: BLE001 — a failed check must not hold the repair
            st.text_checked_at = now
            if not mirror_synced(src):
                log.warning(
                    "%s: %s: the served-text check failed: %s",
                    WORKER,
                    _cursor_of(src),
                    error_summary(e),
                )
            return False
        full = len(found) >= TEXT_CHECK_ITEMS and not behind_any
        st.text_checked(now, (found[-1][1], found[-1][0]) if full else None)
        return behind_any

    async def _behind_among(self, uris: Sequence[str]) -> bool:
        """Whether one of `uris` is a live item behind at its newest record that the
        last lap did not give up on (`_due`)."""
        org, ns = self.work.src.org, self.namespace
        live = await store.keys_at(org, ns, self.tag, sorted(set(uris)))
        recs = await item_links_store.derivation_records(org, ns, [k.source_uri for k in live])
        return any(self._due(k, recs) for k in live)

    async def repair(self, now: float) -> None:
        """An idle source's check for derives a failed wave left `pending`, a deleted
        item's included: a read of them all starts only when a document of the source
        changed since the last one started, so a settled source costs one read, and reads
        a page of RETRY_KEPT records a check, past the last page, until one comes back
        short; records the lap gave up on never hide those behind them. It reads the
        records the sync's catch-up sets aside after a derive that failed alone too, since
        the failed passes bound what the pass tries again. What it finds is tried again
        first, and counts its failures as a lap's items do; the failed passes of the
        addresses the page spans that it did not find are dropped, since no derive of
        theirs waits (`forget_unpending`)."""
        st, src = self.st, self.work.src
        st.checked_at = now
        with sequential_reads():
            if not st.repaired_to:
                top = await discussion_turns.source_max_version(src.org, self.namespace, self.tag)
                if top == st.done_at:
                    return
                st.done_at = top
            pending = await item_links_write.pending_of(
                src, self.namespace, after=st.repaired_to, limit=RETRY_KEPT
            )
        upto = pending[-1] if len(pending) == RETRY_KEPT else None
        st.forget_unpending(set(pending), after=st.repaired_to, upto=upto)
        st.retry = list(pending)
        st.repaired_to = upto or ""


def _document_keys(
    stored: StoredProfile,
    extractors: Sequence[Any],
    known: Mapping[str, int],
    docs: Sequence[DocumentRow],
) -> dict[str, frozenset[str]]:
    return {
        r.source_uri: key_outputs.document_keys(stored, extractors, r, known_numbers=known)
        for r in docs
    }


# ---- the alias catch-up of items no lap walks ----


@dataclass
class _AliasOrg:
    """An org's alias catch-up: its org row, the namespace under way and its cursor, the
    greatest namespace done, and whether this pass read where it stands."""

    org: str
    row: AliasOrgRow = field(default_factory=AliasOrgRow)
    namespace: str = ""
    cursor: str = ""
    after: str = ""
    placed: bool = False


def _lapped(found: Iterable[KnowledgeSource]) -> dict[tuple[str, str], frozenset[str]]:
    """The names of the namespace sources whose laps this pass runs, by (org, namespace):
    their copies take their aliases from their own derives."""
    out: dict[tuple[str, str], set[str]] = defaultdict(set)
    for s in found:
        if s.access == NAMESPACE_ACCESS:
            out[(s.org, s.namespace)].add(s.name)
    return {k: frozenset(v) for k, v in out.items()}


def _in_a_lap(k: NamespaceKey, names: Set[str]) -> bool:
    """Whether a lap walks the item: a copy the sync wrote under the tag of one of
    `names` (`store.page_keys`)."""
    return k.actor == SYNC_WORKER_ACTOR and not names.isdisjoint(source_names_of(k.tags))


async def _alias_round(
    refused: Sequence[str] | None,
    rows: _Rows,
    lapped: Mapping[tuple[str, str], frozenset[str]],
    result: DerivePassResult,
    stop_at: float,
) -> None:
    """Rounds of one page an org over the orgs whose catch-up is under way or whose
    repair is due, until the time is spent. An org done reads nothing more but its
    repair, at most once per REPAIR_EVERY_S. A page's statements and model calls are
    its org's (`customer.for_org`)."""
    known = rows.aliases()
    now = time.time()
    orgs = [o for o in await store.directory_orgs() if org_registry.takes_work(o, refused)]
    work = [known.get(o) or _AliasOrg(o) for o in orgs]
    work = [a for a in work if not a.row.done or a.row.repair_due(now)]
    exhausted = functools.partial(_spent, stop_at)
    while work:
        kept: list[_AliasOrg] = []
        for a in work:
            if exhausted():
                return
            pass_context.check_stop()
            set_worker_identity(WORKER, org=a.org)
            try:
                with customer.for_org(a.org):
                    more = await _alias_page(a, lapped, result.counted, exhausted)
            except Exception as e:  # noqa: BLE001 — one org's alias catch-up must not stop the others
                result.failed += 1
                result.errors.append(f"{a.org}: aliases: {type(e).__name__}")
                log.warning("%s: aliases in %s failed: %s", WORKER, a.org, error_summary(e))
                more = False
            if more:
                kept.append(a)
        work = kept


async def _alias_page(
    a: _AliasOrg,
    lapped: Mapping[tuple[str, str], frozenset[str]],
    figures: Tally,
    exhausted: Callable[[], bool],
) -> bool:
    """The org's repair when due, then one page of the namespace under way, or the next
    namespace found. Whether the org has more pages. A repair that fails raises, and
    waits its hour as one that ran, so the next pass walks; the next check starts where
    the last one filed (`_repair_start`)."""
    if a.row.repair_due(time.time()):
        try:
            await _alias_repair(a, figures, exhausted)
        finally:
            a.row.checked_at = time.time()
            await _file_org(a)
    if a.row.done:
        return False
    if not a.placed:
        await _place(a)
        # A namespace under way since an earlier pass may have been deactivated since:
        # it is checked again once a pass.
        if a.namespace and await _left(a):
            return True
    if not a.namespace:
        a.namespace, a.cursor = await store.next_namespace(a.org, a.after), ""
        if not a.namespace:
            a.row.done = True
            await _file_org(a)
            return False
        if await _left(a):
            return True
    keys = await store.page_all_keys(a.org, a.namespace, after=a.cursor, n=KEYS_PER_READ)
    names = lapped.get((a.org, a.namespace), frozenset())
    owners = [k.source_uri for k in keys if not _in_a_lap(k, names)]
    held = await item_links_store.live_aliases(a.org, a.namespace, owners) if owners else {}
    missing = [u for u in owners if not _has_lookup(held.get(u, {}).values())]
    written, stopped = await catch_up_aliases(a.org, a.namespace, missing, exhausted)
    figures.aliases_written += written
    if stopped is not None:
        # The cursor stops before the first item it did not reach: the next pass reads it.
        a.cursor = max((k.source_uri for k in keys if k.source_uri < stopped), default=a.cursor)
        await _file_namespace(a, done=False)
        return False
    if len(keys) < KEYS_PER_READ:
        await _file_namespace(a, done=True)
        a.after, a.namespace, a.cursor = max(a.after, a.namespace), "", ""
        return True
    a.cursor = keys[-1].source_uri
    await _file_namespace(a, done=False)
    return True


async def _place(a: _AliasOrg) -> None:
    """Where the org's catch-up stands, from the row of the greatest namespace it
    reached (`store.alias_position`): that namespace under way at its cursor, or done."""
    a.placed = True
    found = await store.alias_position(a.org)
    if found is None:
        return
    namespace, detail = found
    if detail.get("done") is True:
        a.after = max(a.after, namespace)
    else:
        a.namespace, a.cursor = namespace, str(detail.get("cursor") or "")


async def _left(a: _AliasOrg) -> bool:
    """Whether the org's catch-up passes over the namespace it reached: a mirror holds
    only its sources' copies, which their laps derive, and a deactivated namespace is
    being removed, so nothing is written into it."""
    left = is_mirror_name(a.namespace) or bool(
        await source_store.inactive_namespaces([(a.org, a.namespace)])
    )
    if left:
        a.after, a.namespace, a.cursor = a.namespace, "", ""
    return left


def _has_lookup(aliases: Iterable[LiveAlias]) -> bool:
    return any(x.reason == AliasReason.LOOKUP_FORM and not x.removed for x in aliases)


async def catch_up_aliases(
    org: str, namespace: str, uris: Sequence[str], exhausted: Callable[[], bool]
) -> tuple[int, str | None]:
    """Give each of `uris`, items no lap walks, its lookup alias, in waves under their
    claims (`item_links_write.catch_up_wave`), which read each head again: one a source
    wrote is derived, which writes its alias, and one deleted since is retracted. The
    items reached, and the first address of the wave a claim held or the time stopped,
    None when every wave ran; the waves run in address order, so each address before it
    was reached. A failure of the store (`store_wide`) raises: the caller runs the wave
    again at a later pass. A wave that fails in any other way, such as past its
    statement deadline or on one item's text, does not say which item failed: its items
    run again in waves of one, and one that still fails is passed over, left to the
    repair, which its `pending` record reaches, so no item holds the caller in place."""
    written = 0
    waves: deque[list[str]] = deque(list(w) for w in batched(uris, item_links_write.WAVE_MAX))
    while waves:
        wave = waves.popleft()
        if exhausted():
            return written, wave[0]
        try:
            n = await item_links_write.catch_up_wave(org, namespace, wave)
        except Exception as e:  # re-raised if the store failed; else the wave's own
            if store_wide(e):
                raise
            if len(wave) > 1:
                waves.extendleft([u] for u in reversed(wave))
            else:
                record_links_deferred(1)
                log.warning("the alias of an item in %s deferred: %s", org, type(e).__name__)
            continue
        if n is None:
            return written, wave[0]
        written += n
    return written, None


async def _alias_repair(a: _AliasOrg, figures: Tally, exhausted: Callable[[], bool]) -> None:
    """The records a failed wave left `pending` on items no source wrote, read a page
    past the last in key order, from where the org's last check stopped, until a page
    comes back short, a claim is held or the time is spent: each still pending by its
    keyed record is caught up under its claim, so a live item takes its alias and a
    `current` record and a deleted one is retracted. A check cut short files where it
    stopped (`_repair_stopped`), so items whose waves fail at every check never hold the
    next one in place. One that read to the last record leaves the next to start from
    the first. The pages move past the versions another part already replaced, so those
    never hide the records behind them."""
    org = a.org
    after = await _repair_start(a)
    walked: set[str] = set()  # the namespaces of the last page caught up
    while not exhausted():
        found = await store.pending_unsourced(org, after=after, n=KEYS_PER_READ)
        by_namespace: dict[str, list[str]] = defaultdict(list)
        for ns, uri in found:
            if not is_mirror_name(ns):  # a mirror's copies are their sources' laps'
                by_namespace[ns].append(uri)
        inactive = await source_store.inactive_namespaces([(org, ns) for ns in by_namespace])
        walked = {ns for ns in by_namespace if (org, ns) not in inactive}
        for ns in sorted(walked):
            uris = by_namespace[ns]
            recs = await item_links_store.derivation_records(org, ns, uris)
            # A pending version another part already replaced reads current by its key.
            still = sorted(
                u for u in uris if (r := recs.get(u)) and r.state == "pending" and not r.source_name
            )
            written, stopped = await catch_up_aliases(org, ns, still, exhausted)
            figures.aliases_written += written
            if stopped is not None:
                start = after[1] if after[0] == ns else ""
                reached = max((u for u in uris if u < stopped), default=start)
                await _repair_stopped(a, ns, reached, walked=True)
                return
        if len(found) < KEYS_PER_READ:
            a.row.repair_from = ""
            return
        after = found[-1]
    await _repair_stopped(a, *after, walked=after[0] in walked)


async def _repair_start(a: _AliasOrg) -> tuple[str, str]:
    """Where the org's repair check starts: past the address its last check reached in
    the namespace it stopped in (`AliasOrgRow.repair_from`), from that namespace's own
    row; from the org's first record when none stopped."""
    ns = a.row.repair_from
    if not ns:
        return "", ""
    held = await store.read_keyed(a.org, [(ns, DERIVE_ALIAS_REPAIR_KEY)])
    return ns, str(held.get((ns, DERIVE_ALIAS_REPAIR_KEY), {}).get("after") or "")


async def _repair_stopped(a: _AliasOrg, namespace: str, reached: str, *, walked: bool) -> None:
    """File where a repair check cut short stopped: the last address it reached, on a
    row under `namespace`, which the namespace's erasure deletes with it, then the
    namespace on the org's row, which the caller files and which holds no address. A
    namespace the check passed over, a mirror or one being removed, takes no row: the
    next check reads it from its first record and passes over it again."""
    if walked:
        await source_store.write_backfill_state(
            a.org, namespace, DERIVE_ALIAS_REPAIR_KEY, {"after": reached}
        )
    a.row.repair_from = namespace


async def _file_namespace(a: _AliasOrg, *, done: bool) -> None:
    await source_store.write_backfill_state(
        a.org, a.namespace, DERIVE_ALIASES_KEY, {"cursor": "" if done else a.cursor, "done": done}
    )


async def _file_org(a: _AliasOrg) -> None:
    await source_store.write_backfill_state(a.org, "", DERIVE_ALIASES_KEY, a.row.stored())


# ---- what the source operations answer and write ----


async def _homes(org: str, sources: Sequence[KnowledgeSource]) -> dict[str, str]:
    """Where each of the governed `sources`' copies and rows live, by name (`home`; a
    mirrored source whose row names no mirror, its namespace's live mirror, read once for
    them all); a source with none is left out."""
    unhomed = sorted({s.namespace for s in sources if s.access == MIRRORED_ACCESS and not s.mirror})
    found = await mirrors.live_mirrors(org, unhomed) if unhomed else {}
    out: dict[str, str] = {}
    for s in sources:
        if s.access == MIRRORED_ACCESS and not s.mirror:
            at = found.get(s.namespace, "")
        else:
            at = home(s)[0]
        if at:
            out[s.name] = at
    return out


def shown(state: DeriveState, *, counts: bool) -> KnowledgeSourceDerivation:
    """The state as the source operations answer it; its counts only with `counts`."""
    out = KnowledgeSourceDerivation(
        profile_version=state.profile_version, state=wire_state(state.phase)
    )
    if counts:
        out.done, out.total = state.done, state.total
        out.unprocessed = dict(sorted(state.unprocessed.items()))
        out.started_at = _iso(state.started_at)
        out.finished_at = _iso(state.finished_at)
    return out


def _iso(at: float) -> str:
    return datetime.fromtimestamp(at, UTC).isoformat() if at else ""


async def current_states(
    org: str,
    sources: Sequence[KnowledgeSource],
    profiles: Mapping[str, StoredProfile],
    *,
    wanted: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, tuple[str, DeriveState]]:
    """Each source's home and state by name, with its control row and its profile
    (`profiles`, by name) applied as its next page would apply them (`due`, nothing
    written): one keyed read for all of them. `wanted`: the class digests the caller took
    of each source by name (`_wanted`); without them each kind's gate is read once here.
    None before every live replica runs the link writers, when no lap runs, and none for
    a source this build does not re-derive, whose copies have no home or whose kind's
    gate cannot be read."""
    known = [s for s in sources if governed(s) and s.name in profiles]
    if not known or not await item_links_write.links_open():
        return {}
    if wanted is None:
        gates = await source_profile.kind_gates(s.kind for s in known)
        served_text_open = await item_links_write.served_open()
        wanted = {
            s.name: _wanted(
                profiles[s.name], s.kind, links=links, served_text_open=served_text_open
            )
            for s in known
            if (links := gates[s.kind]) is not None
        }
    if not (known := [s for s in known if s.name in wanted]):
        return {}
    homes = await _homes(org, known)
    keys = [(homes[s.name], k) for s in known if s.name in homes for k in item_derive_keys(s)]
    with sequential_reads():
        held = await store.read_keyed(org, keys)
    now = time.time()
    out = {}
    for s in known:
        if (at := homes.get(s.name)) is None:
            continue
        key, control_key = item_derive_keys(s)
        state = DeriveState.of(held.get((at, key), {}), s.source_id)
        control = Control.of(held.get((at, control_key), {}), s.source_id)
        version = profiles[s.name].version
        out[s.name] = (at, due(state, control, version, wanted[s.name], now).state)
    return out


async def shown_derivation(
    src: KnowledgeSource, stored: StoredProfile, *, counts: bool
) -> KnowledgeSourceDerivation | None:
    """The source's derivation as `knowledge.source.inspect` answers it; None where
    `current_states` holds none."""
    found = (await current_states(src.org, [src], {src.name: stored})).get(src.name)
    return shown(found[1], counts=counts) if found is not None else None


async def set_derivation(
    src: KnowledgeSource, action: Literal["cancel", "resume"]
) -> KnowledgeSourceDerivation:
    """Cancel the source's running lap, or resume a cancelled one, by its control row,
    which the next page applies (`due`): the answer is the state with it applied, and
    nothing else is written. Refused before every live replica runs the link writers and
    while the source kind's gate cannot be read (503), with 409 when no lap runs to
    cancel or none is cancelled to resume, and with
    409 `profile_unreadable` over a stored profile row this build cannot decode, whose
    laps only the release that wrote it runs. The caller checked the namespace admin."""
    if not await item_links_write.links_open():
        raise item_links_write.not_ready()
    try:
        stored = await source_profile.read(src)
    except ProfileUnreadable as e:
        raise source_profile.unreadable_refusal(e.row) from e
    if (links := await source_profile.kind_gate(src.kind)) is None:
        raise rollout_refusal()
    wanted = _wanted(
        stored, src.kind, links=links, served_text_open=await item_links_write.served_open()
    )
    states = await current_states(src.org, [src], {src.name: stored}, wanted={src.name: wanted})
    at, state = states.get(src.name) or ("", DeriveState(src.source_id))
    if action == "cancel" and not state.lap:
        raise PreconditionFailedError(
            "the source has no re-derivation to cancel", reason="derivation_not_running"
        )
    if action == "resume" and state.phase is not Phase.CANCELLED:
        raise PreconditionFailedError(
            "the source has no cancelled re-derivation to resume",
            reason="derivation_not_cancelled",
        )
    control = Control(src.source_id, action, state.profile_version, writer_actor(), time.time())
    _key, control_key = item_derive_keys(src)
    await source_store.write_backfill_state(src.org, at, control_key, control.stored())
    applied = due(state, control, stored.version, wanted, time.time()).state
    # Counts only for a source every reader of its namespace is shown, as inspect answers.
    return shown(applied, counts=served(src))
