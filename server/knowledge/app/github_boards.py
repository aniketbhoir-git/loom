"""The board step of a `github` source's sync turn (`source_sync_github.turn`): the boards
its repository items select become `member_of` links from each board item the source
stores to the board, and its board rules' matches are proposed for approval
(`server.knowledge.domain.kinds.github_boards`).

Each turn proposes boards when due (`_propose`), then lists each selected board due a
listing whole (`_list`, `_refresh`) and writes its members' links as the source's asserter
of that board, which owns neither another board's rows nor those another source of the
namespace writes for the same board (`item_links_write.assert_batch`). A board no item
selects any more has its links retracted and its entry dropped, so a board's entry is
stored before its first listing. Without the installation's organization projects read,
no board is read, every selected board reads `no_permission`, and nothing is removed but
the links of a board no item selects any more.

The state of the boards is the source's own row (`store.source_boards`), read on every
replica's writes and written only when the step changed it (`_save`); whether it holds
anything is kept in the sync state (HELD), so a source with no board reads no row.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from datetime import datetime
from typing import Any, Final

from server.clients import github_issues
from server.clients.github_issues import Installation
from server.core import ch_params, label_scope
from server.core.ch import query_step_tag, sequential_reads
from server.core.datetimes import parse_iso_aware, utc_now
from server.core.errors import OverloadedError
from server.knowledge.app import item_links_read, item_links_write
from server.knowledge.app import source_sync as sync
from server.knowledge.app import sources as source_ops
from server.knowledge.app.item_links_read import OwnedEnd
from server.knowledge.domain import kinds
from server.knowledge.domain.item_links import (
    INVALIDS,
    REFUSALS,
    Authority,
    Basis,
    ItemRef,
    LinkAssertion,
    WriteCounts,
    Writer,
)
from server.knowledge.domain.kinds import github, github_boards
from server.knowledge.domain.kinds.github_boards import BoardId
from server.knowledge.domain.sources import SYNC_WORKER_ACTOR, KnowledgeSource
from server.knowledge.store import documents as documents_store
from server.knowledge.store import source_boards
from server.knowledge.store.source_boards import BoardsState
from server.observability.metrics import record_board_items
from server.settings import settings

log = logging.getLogger("loom.knowledge.source_sync")

# The sync, as it writes the source's documents: what every board link is written as.
BOARD_WRITER: Final = Writer(actor=SYNC_WORKER_ACTOR, source_class="imported")
# The sync-state key of whether the board state holds a board or a proposal.
HELD: Final = "github_boards_held"
NO_PERMISSION_NOTE: Final = "boards: organization projects read missing"
# The columns of a board item's head its link is written with: the revision asserted at,
# and the label columns every row derived from the item copies.
_HEAD_COLUMNS: Final = ("revision", *label_scope.DEPENDENT_COLUMNS)
_closed_logged = False  # the links' write gate read closed: logged once a process


def due(at: Any, interval_s: int, now: datetime) -> bool:
    """Whether a listing started at `at` (ISO, '' for none) is `interval_s` old."""
    started = parse_iso_aware(at) if isinstance(at, str) else None
    return started is None or (now - started).total_seconds() >= interval_s


async def step(
    src: KnowledgeSource,
    inst: Installation,
    inside: frozenset[str],
    detail: Mapping[str, Any],
    run: sync.Pass,
    result: sync.TurnResult,
    *,
    complete: bool,
) -> None:
    """The turn's board step, after its repositories: `inside` are the repositories known
    inside the installation, the source's own not withdrawn and those the installation's
    list named, `owner/name` lower-cased, `complete` whether that list named every
    repository of the installation, and `detail` the sync state. Its statements are
    tagged as the turn's, with the step after the turn's id."""
    chosen = github_boards.selected(src.items)
    rules: tuple[str, ...] = tuple(kinds.option(src, github.BOARD_RULES.key) or ())
    if not chosen and not rules and not detail.get(HELD):
        return
    with query_step_tag("knowledge.github_boards"):
        with sequential_reads():  # a replica behind the last turn's write would undo it
            state = await source_boards.read(src.org, src.namespace, src.name, src.source_id)
        if source_boards.written_later(state):
            # A later build's state, which this build would write over with less: its
            # boards and its links are that build's turn's.
            result.kind_state[HELD] = True
            return
        before = source_boards.encoded(state)
        boards = state["boards"]
        fresh = {b.text() for b in chosen} - boards.keys()
        for text in fresh:
            boards[text] = {"status": "pending", "listed_at": ""}
        state["proposed"] = github_boards.open_proposals(state["proposed"], chosen)
        if not rules:
            state.update(
                BoardsState(
                    proposed=[], capped_by_owner={}, proposal_rules=[], proposals_tried_at=""
                )
            )
        if not github.boards_readable(inst.permissions):
            for b in chosen:
                boards[b.text()]["status"] = "no_permission"
            result.note = "; ".join(filter(None, [result.note, NO_PERMISSION_NOTE]))
        else:
            # A deselection finds a board's links through its stored entry alone: a board
            # first selected is listed once its entry is stored.
            if fresh and await _save(src, state):
                before, fresh = source_boards.encoded(state), set()
            listed = [b for b in chosen if b.text() not in fresh]
            if await _propose(src, inst, chosen, rules, state, run, result):
                await _list(src, inst, inside, listed, state, run, result, complete=complete)
        await _deselected(src, set(boards) - {b.text() for b in chosen}, state)
        if source_boards.encoded(state) != before:
            await _save(src, state)
    result.kind_state[HELD] = bool(state["boards"] or state["proposed"])


async def _save(src: KnowledgeSource, state: BoardsState) -> bool:
    """Write the board state under the namespace's sources lease while the source is still
    registered: a removal empties the state under that lease once it retired the row
    (`source_boards.forget`), so a turn still running then writes none of it back. A lease
    or a store busy past its wait writes nothing: the next turn lists the boards again,
    and writes their links only where they changed. True once written."""
    try:
        async with source_ops.sources_lease(src.org, src.namespace):
            with sequential_reads():
                if await source_ops.current_native_source(src) is None:
                    return False
            await source_boards.write(src.org, src.namespace, src.name, state)
            return True
    except OverloadedError:
        log.info("github boards: %s/%s: state not written, busy", src.namespace, src.name)
        return False


async def _list(
    src: KnowledgeSource,
    inst: Installation,
    inside: frozenset[str],
    listed: Sequence[BoardId],
    state: BoardsState,
    run: sync.Pass,
    result: sync.TurnResult,
    *,
    complete: bool,
) -> None:
    """Refresh each board of `listed`, the selected boards whose entry is stored, due a
    listing, the one whose last listing started longest ago first, while the pass has
    time and no rate limit ended the step."""
    now = utc_now()
    boards = state["boards"]
    order = sorted(listed, key=lambda b: (str(boards[b.text()].get("tried_at") or ""), b))
    for b in order:
        if run.cut_by():
            return
        if due(boards[b.text()].get("tried_at"), github_boards.BOARD_REFRESH_S, now):
            entry = boards[b.text()]
            if not await _refresh(src, inst, b, inside, entry, run, result, complete=complete):
                return


async def _propose(
    src: KnowledgeSource,
    inst: Installation,
    chosen: Sequence[BoardId],
    rules: Sequence[str],
    state: BoardsState,
    run: sync.Pass,
    result: sync.TurnResult,
) -> bool:
    """When the rules changed since the last listing or it is PROPOSAL_REFRESH_S old,
    propose each open board of the repositories' owners whose title a rule matches and
    that no item selects, titles only, up to the room selection leaves
    (`knowledge_boards_per_source_max`); the rest are counted by owner in
    `capped_by_owner`. A board kept proposed keeps its `first_seen`. An owner the
    installation cannot see proposes nothing, and one with more boards than
    OWNER_LIST_PAGES pages proposes none past them. An owner whose list fails, or that the
    pass's time leaves unlisted, keeps the stored proposals the rules still match and its
    count of capped boards, and a listing the pass cut short leaves `proposal_rules` as
    they were, so changed rules list the owners again at the next turn.
    `proposals_tried_at` is stamped once an owner is asked, so a pass already cut leaves
    the proposals due. False when a rate limit ended the step."""
    if not rules or (
        state["proposal_rules"] == list(rules)
        and not due(state["proposals_tried_at"], github_boards.PROPOSAL_REFRESH_S, utc_now())
    ):
        return True
    now = utc_now().isoformat()
    taken = set(chosen)
    found: list[tuple[BoardId, str, str]] = []
    kept: set[str] = set()  # owners whose stored proposals stay
    unlisted = 0
    cut = False
    owners = github_boards.owners(src.items)
    for i, owner in enumerate(owners):
        if run.cut_by():
            cut = True
            kept.update(owners[i:])
            break
        state["proposals_tried_at"] = now
        try:
            matched, more = await _owner_proposals(inst, owner, rules, taken)
        except github_issues.NotFound:
            continue
        except github_issues.RateLimited:
            result.fail("rate_limited", "rate_limited")
            return False
        except github_issues.VendorError as e:
            log.info("github boards: %s/%s proposals of %s: %s", src.namespace, src.name, owner, e)
            kept.add(owner)
            continue
        found += matched
        unlisted += more
    if unlisted:
        log.info(
            "github boards: %s/%s proposals: %d owners hold boards past the listing's bound",
            src.namespace,
            src.name,
            unlisted,
        )
    for p in state["proposed"]:
        b = BoardId(p["owner"], p["number"])
        if b.owner in kept and (rule := github_boards.matching_rule(rules, p["title"])):
            found.append((b, p["title"], rule))
    seen = {(p["owner"], p["number"]): p["first_seen"] for p in state["proposed"]}
    room = max(0, int(settings.knowledge_boards_per_source_max) - len(chosen))
    ranked = sorted(found)
    state["proposed"] = [
        {
            "owner": b.owner,
            "number": b.number,
            "title": title,
            "rule": rule,
            "first_seen": seen.get((b.owner, b.number)) or now,
        }
        for b, title, rule in ranked[:room]
    ]
    # A kept owner's capped matches were not listed again: its stored count stays.
    capped = Counter(b.owner for b, _, _ in ranked[room:])
    capped.update({o: n for o, n in state["capped_by_owner"].items() if o in kept})
    state["capped_by_owner"] = dict(sorted(capped.items()))
    if not cut:
        state["proposal_rules"] = list(rules)
    return True


async def _owner_proposals(
    inst: Installation, owner: str, rules: Sequence[str], taken: Collection[BoardId]
) -> tuple[list[tuple[BoardId, str, str]], bool]:
    """The open boards of `owner` a rule matches that no item selects, each (board,
    title, rule), and whether the owner holds boards past OWNER_LIST_PAGES pages. Raises
    the client's errors."""
    found: list[tuple[BoardId, str, str]] = []
    after = ""
    for _ in range(github_boards.OWNER_LIST_PAGES):
        page = await github_issues.board_list(inst, owner, after=after)
        for ref in page.boards:
            b = BoardId(owner, ref.number)
            rule = github_boards.matching_rule(rules, ref.title)
            if rule and not ref.closed and b not in taken:
                found.append((b, ref.title, rule))
        if not (after := page.next_cursor):
            break
    return found, bool(after)


async def _listing(
    inst: Installation, b: BoardId, entry: dict[str, Any], run: sync.Pass
) -> github_issues.BoardPage | None:
    """Every page of the board, as one page holding every item; None when the listing
    ended incomplete, with the board's status set (`no_access`, `failed`, `too_large`)
    unless the pass cut it, which leaves the entry as it was. A board whose item count is
    past the pages' bound is `too_large` at its first page. RateLimited goes on."""
    bound = github_boards.BOARD_ITEM_PAGES * github_issues.BOARD_ITEM_PAGE
    items: list[github_issues.BoardItem] = []
    after = ""
    try:
        for _ in range(github_boards.BOARD_ITEM_PAGES):
            page = await github_issues.board_page(inst, b.owner, b.number, after=after)
            if page.total > bound:
                break
            items += page.items
            if not (after := page.next_cursor):
                return github_issues.BoardPage(page.title, page.fields, items, "", page.total)
            if run.cut_by():
                return None
    except github_issues.NotFound:
        entry.update(status="no_access", error="")
        return None
    except github_issues.RateLimited:
        raise
    except github_issues.VendorError as e:
        entry.update(status="failed", error=sync.client_error(e))
        return None
    entry.update(status="too_large", error="")
    return None


async def _refresh(
    src: KnowledgeSource,
    inst: Installation,
    b: BoardId,
    inside: frozenset[str],
    entry: dict[str, Any],
    run: sync.Pass,
    result: sync.TurnResult,
    *,
    complete: bool,
) -> bool:
    """List the board whole and write its members' links (`_written`); False when a rate
    limit ended the step. The listing's start is the entry's `tried_at` however it ends,
    so a board whose listing never completes is asked for no more often than one that
    does. A repository not `inside` is outside the installation when its list was
    `complete`; after a list that stopped early, only one the board's last listing
    counted so is, and the others are `not_indexed`, so the counts do not move between
    turns that read the list whole and turns that do not. The heads of the board's items
    and of its live links' owners are read once, for what the source stores and the label
    columns each link carries."""
    started = utc_now()
    entry["tried_at"] = started.isoformat()
    try:
        page = await _listing(inst, b, entry, run)
    except github_issues.RateLimited:
        result.fail("rate_limited", "rate_limited")
        return False
    if page is None:
        return True
    readable = github.pulls_readable(inst.permissions)
    indexed = {
        key: readable and github.takes_pulls(item)
        for key, item in github.repositories_of(src).items()
    }
    wanted = github_boards.candidates(page.items, inside, indexed)
    board, cls = github_boards.board_address(b), github_boards.asserter(src.name, b)
    try:
        if (live := await _live(src, board, cls)) is None:
            entry.update(status="too_large", error="")
            return True
        heads = await _heads(src, {*wanted, *live})
        planned = github_boards.plan(
            page.items,
            fields=page.fields,
            inside=inside,
            indexed=indexed,
            stored=frozenset(u for u, h in heads.items() if h.get("superseded_at") is None),
            attribute_cap=settings.knowledge_relation_attributes_max,
            outside=None if complete else frozenset(entry.get("withheld_by_repository") or ()),
        )
        counts = await _written(src, board, cls, planned, live, heads)
    except OverloadedError:
        _log_closed()
        entry.update(status="pending", error="")
        return True
    carried = {
        fid: name
        for fid, (name, data_type) in page.fields.items()
        if data_type in github_boards.CARRIED_TYPES
    }
    # Links the writer refused, such as attributes a namespace's own `member_of` does not
    # declare, fail the board, naming why, though the listing was complete.
    refused = _refused(counts)
    entry.update(
        title=page.title,
        status="failed" if refused else "ok",
        error=f"links refused: {refused}" if refused else "",
        listed_at=started.isoformat(),
        fields=carried,
        counts=dict(planned.counts),
        withheld_by_repository=dict(planned.withheld_by_repository),
    )
    record_board_items("member", planned.counts["member"])
    record_board_items("withheld", planned.counts["withheld"])
    log.info(
        "github boards: %s/%s board %s: %d members, %d withheld, %d written, %d retracted%s",
        src.namespace,
        src.name,
        b.text(),
        planned.counts["member"],
        planned.counts["withheld"],
        counts.written,
        counts.retracted,
        f", refused: {refused}" if refused else "",
    )
    return True


def _refused(counts: WriteCounts) -> str:
    """The reasons the link writer refused assertions for, sorted and comma separated;
    '' when it refused none."""
    return ", ".join(sorted(r for r in counts.reasons if r in INVALIDS or r in REFUSALS))


async def _written(
    src: KnowledgeSource,
    board: str,
    cls: str,
    planned: github_boards.Plan,
    live: Mapping[str, OwnedEnd],
    heads: Mapping[str, Mapping[str, Any]],
) -> WriteCounts:
    """Write the members whose link is new, or whose attributes or head's label columns
    changed, and tombstone the `live` links of items the listing no longer holds, an item
    listed but not stored yet (`pending`) excepted, and of members held back until every
    live build copies their label columns (`_held_owners`): the writer's counts."""
    owners = {uri: _owner(src, uri, heads.get(uri)) for uri in {*planned.members, *live}}
    held = await _held_owners(src.namespace, [owners[uri] for uri in planned.members])
    members = {uri: attrs for uri, attrs in planned.members.items() if uri not in held}
    owned = [
        item_links_write.Asserted(
            owners[uri],
            [
                LinkAssertion(
                    github_boards.RELATION,
                    uri,
                    board,
                    Basis.DECLARED,
                    Authority.STRONG,
                    cls,
                    attrs,
                    authority_rule=github_boards.AUTHORITY_RULE,
                )
            ],
        )
        for uri, attrs in members.items()
        if not _holds(live.get(uri), attrs, owners[uri])
    ]
    owned += [
        item_links_write.Asserted(owners[uri], ())
        for uri in live
        if uri not in members and uri not in planned.pending
    ]
    return await item_links_write.assert_batch(owned, writer=BOARD_WRITER, asserters=cls)


def _holds(end: OwnedEnd | None, attrs: Mapping[str, str], owner: ItemRef) -> bool:
    """Whether the live link `end` carries `attrs` under its owner head's label columns."""
    return end is not None and (end.attributes, end.label_set_id, end.reach_removed) == (
        attrs,
        owner.label_set_id,
        owner.reach_removed,
    )


async def _held_owners(namespace: str, owners: Sequence[ItemRef]) -> frozenset[str]:
    """The members whose links wait until every live build copies an owner head's label
    columns onto the rows derived from it, as `item_links_write` holds such an item's
    other links back (`item_links_write.held_positions`)."""
    held = await item_links_write.held_positions(
        [{"namespace": namespace, **o.label_columns()} for o in owners]
    )
    return frozenset(owners[i].owner_uri for i in held)


async def _live(src: KnowledgeSource, board: str, cls: str) -> dict[str, OwnedEnd] | None:
    """Each live link of the source's asserter of the board, by owner; None when the
    board holds as many as one read returns, so not every one was read."""
    found = await item_links_read.owned_ends(
        src.org,
        src.namespace,
        [board],
        relation=github_boards.RELATION,
        direction="in",
        asserters=cls,
    )
    rows = found.get(board, [])
    if len(rows) >= item_links_read.OWNED_ENDS_MAX:
        return None
    return {r.owner_uri: r for r in rows}


async def _heads(src: KnowledgeSource, uris: Collection[str]) -> dict[str, dict[str, Any]]:
    """The newest head of each of `uris` in the source's namespace, a deleted one too, its
    address, version, `superseded_at` and `_HEAD_COLUMNS`: one read per form field's
    worth of addresses."""
    found: dict[str, dict[str, Any]] = {}
    for part in ch_params.chunks(sorted(uris)):
        found |= await documents_store.head_columns(
            src.org, src.namespace, part, _HEAD_COLUMNS, deleted=True
        )
    return found


def _owner(src: KnowledgeSource, uri: str, head: Mapping[str, Any] | None) -> ItemRef:
    """The item that owns a board link, at its head's revision and with the head's label
    columns, which its links and their tombstones copy; revision 0 and none for an item
    with no stored row."""
    label = label_scope.carried(head or {}, label_scope.DEPENDENT_COLUMNS)
    return ItemRef(
        src.org,
        src.namespace,
        uri,
        int((head or {}).get("revision") or 0),
        src.name,
        label_set_id=label["label_set_id"],
        reach_removed=tuple(label["reach_removed"]),
    )


async def _deselected(src: KnowledgeSource, gone: set[str], state: BoardsState) -> None:
    """Retract the links of each board no item selects any more, each tombstone with its
    owner head's label columns, and drop its entry; one whose links cannot be written
    yet, or that holds more than one read returns, keeps its entry for a later turn."""
    for text in sorted(gone):
        b = github_boards.board_of(text)
        if b is None:
            state["boards"].pop(text)
            continue
        board, cls = github_boards.board_address(b), github_boards.asserter(src.name, b)
        live = await _live(src, board, cls)
        if live is None:
            continue
        heads = await _heads(src, live)
        owned = [item_links_write.Asserted(_owner(src, uri, heads.get(uri)), ()) for uri in live]
        try:
            await item_links_write.assert_batch(owned, writer=BOARD_WRITER, asserters=cls)
        except OverloadedError:
            _log_closed()
            continue
        state["boards"].pop(text)


def _log_closed() -> None:
    global _closed_logged
    if not _closed_logged:
        _closed_logged = True
        log.info("github boards: links are not written until every replica runs their writers")


__all__ = ["BOARD_WRITER", "HELD", "NO_PERMISSION_NOTE", "due", "step"]
