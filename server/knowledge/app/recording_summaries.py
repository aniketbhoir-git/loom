"""The meeting store's summary of a recorded meeting, copied beside its transcript by a
`recording` source with `summaries` on.

A summary lives at its transcript's address with the last path segment `meeting_summary`
in place of `recordings` (`recording_copies.summary_address`), and is written only while
its transcript copy is live: as a machine-authored derived document (`author_kind` `bot`,
class `derived`) whose `derived_from` names the transcript at the revision read after the
transcript's write. Its metadata keeps that revision (`source_transcript_revision`), so a
summary is sent again once its transcript moves to another revision. It is never mined
(`source_sync.UNMINED_FORMATS`), and it retires with its transcript: a privacy removal of
the transcript takes it (`document_removals.privacy_remove`), and a recording turn ends by
retiring the summaries whose transcript holds no live copy, a turn that did not read every
copy at most once every SWEEP_EVERY_S (`sweep`). A new summary takes
room under the source's document bound as a new transcript does, and judging a
meeting's summary costs one of the pass bound. A meeting whose summary was judged with
nothing to write is judged again only once its transcript or its listed summary moves, or
in the next full listing (`judged_of`).

A summary is free text that neither the speaker suppression nor the opt-out relabel can
rewrite, so a meeting that names a person either list holds has no summary written
(`_Lists.withheld`): a person a speaker erasure keeps out of the namespace's writes, whose
meeting's stored summary is then retired as the erasure decided, or a person on the
attribution opt-out list. A stored transcript keeps neither the turns nor the name of a
person the suppression took out, so its meeting is also withheld while a turn of it reads
the suppression's placeholder (`_lost_turns`). An erasure's rewrite of a stored
transcript leaves its summary built from an older revision: while an entry is active,
the sweep retires such a summary when the rewritten map shows the person
(`_retire_erased`). Both lists are the ones the turn's transcript writes apply
(`discussion_writes.turn_suppressor`, `discussion_writes.turn_optout`). A summary written
before the person joined the opt-out list stays until its address is excluded. Neither
the summary's text nor either list is logged.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, Literal

from server.clients import recording
from server.core.ch import decision_reads, own_write_reads
from server.core.datetimes import parse_iso_aware
from server.erasure.domain.speaker_match import match_turn_map
from server.knowledge.api.models_anchors import DerivedFromIn
from server.knowledge.app import attribution_optout, discussion_writes, suppression
from server.knowledge.app import source_sync as sync
from server.knowledge.domain import access_list, recording_copies
from server.knowledge.domain.attribution_optout import OptOut
from server.knowledge.domain.discussion import ItemMeta, Participant, TurnMap
from server.knowledge.domain.recording_copies import (
    SUMMARY_FORMAT,
    clean,
    meeting_id_metadata,
    summary_address,
    summary_revision,
)
from server.knowledge.domain.removals import Decided
from server.knowledge.domain.sources import KnowledgeSource, home
from server.knowledge.domain.speaker_text import PLACEHOLDER
from server.knowledge.domain.transcripts import OPTED_OUT_LABEL
from server.knowledge.store import discussion_turns, documents
from server.knowledge.store import sources as store
from server.knowledge.store.discussion_turns import MapKey

log = logging.getLogger("loom.knowledge.source_sync")

ORPHANS_PER_TURN = 500  # not a setting: the orphaned summaries one statement lists
MOVED_PER_TURN = 100  # not a setting: the summaries behind their transcript one page lists
# not a setting: how often a turn that did not read every copy looks for summaries to
# retire, each look two statements over every copy of the source.
SWEEP_EVERY_S = 3600
# The sync-state keys: the meetings whose summary was judged with nothing to write, each
# at what it was judged on (`judged_key`), and the listing they were judged in
# (`judged_of`); when the last sweep ran; and the page of moved summaries the last sweep
# by statement reached.
JUDGED_KEY, JUDGED_IN_KEY = "summaries_judged", "summaries_judged_in"
SWEPT_AT_KEY, MOVED_AFTER_KEY = "summaries_swept_at", "summaries_moved_after"
# The sync-state counts of a turn's summaries: written, read as gone (a 404, the stored
# copy kept) and withheld for a person a speaker erasure or the opt-out list holds.
COUNTS = ("summaries_written", "summary_gone", "summary_withheld")
# Why a meeting's summary is not copied: a speaker erasure's entry names one of its
# people, a person on the opt-out list does, or a list or the stored map cannot be read.
Withheld = Literal["", "erased", "opted_out", "unread"]
# Reads a meeting instance's participants as the store gives them now.
People = Callable[[], Awaitable[Sequence[Participant]]]
# What judging a meeting's summary came to: `written`; `settled`, nothing to write (the
# meeting withheld for a person, the summary gone at the store, refused by the gate, the
# exclusion list, the secret policy or the write, or unchanged); `held`, a new summary
# waiting for room, with nothing read; '' when it is to be judged again (no live
# transcript copy, a list or map that cannot be read).
Judged = Literal["written", "settled", "held", ""]


def covered(optout: OptOut, turn_map: TurnMap, *, stored: bool) -> bool:
    """Whether a meeting's map names a person on the opt-out list: a turn or participant
    the relabel rewrites (`attribution_optout.relabel`), or in a `stored` map a turn an
    earlier write relabelled already (a map just rendered names its speakers as the
    store does). Decided at write time and never stored."""
    if stored and any(t.speaker == OPTED_OUT_LABEL for t in turn_map.turns):
        return True
    if optout.empty():
        return False
    matched = match_turn_map(optout.person(), turn_map, "", selected=None)
    return bool(matched.turn_ids or matched.participants)


@dataclass(frozen=True, slots=True)
class _Lists:
    """The speaker suppression and attribution opt-out list the turn's transcript writes
    apply."""

    suppressor: suppression.Suppressor
    optout: OptOut

    def withheld(self, turn_map: TurnMap, address: str, *, stored: bool) -> Withheld:
        """Why the summary of the meeting whose transcript is at `address` and has the map
        `turn_map` (`stored`, or just rendered) is not copied; '' when it may be. A speaker
        erasure's entry names a person by a speaker key or the topic
        (`Suppressor.named_in`), wherever the erasure selected their turns: a summary
        cannot keep some of them out."""
        if self.suppressor.named_in(turn_map, "", address):
            return "erased"
        return "opted_out" if covered(self.optout, turn_map, stored=stored) else ""

    def may_name(self) -> bool:
        """Whether either list names anyone."""
        return bool(self.suppressor.entries) or not self.optout.empty()


async def _lost_turns(src: KnowledgeSource, transcript_uri: str, turn_map: TurnMap) -> bool:
    """Whether the stored transcript at `transcript_uri`, of map `turn_map`, holds a turn the
    speaker suppression or an erasure's rewrite took out: the renderer leaves it as its
    placeholder paragraph with no speaker (`speaker_text.remove_turns`). The text is read
    only when the map holds a turn of that shape."""
    spans = [
        (t.char_start, t.char_end)
        for t in turn_map.turns
        if not t.speaker and t.char_end - t.char_start == len(PLACEHOLDER)
    ]
    if not spans:
        return False
    # not served: the summary step reads its own source's transcript; the answer decides
    # what an erasure keeps out
    with own_write_reads(), decision_reads():
        doc = await documents.get_one(src.org, home(src)[0], transcript_uri)
    return doc is not None and any(doc.content[a:b] == PLACEHOLDER for a, b in spans)


async def _stored_maps(org: str, keys: Sequence[MapKey]) -> dict[MapKey, TurnMap]:
    """The stored maps of `keys` that have one: the answer decides what a speaker erasure
    or the opt-out list withholds and retires."""
    with decision_reads():
        return await discussion_turns.turn_maps_many(org, keys)


async def _lists(src: KnowledgeSource) -> _Lists | None:
    """The turn's lists; None when either cannot be read, so nothing is copied that it
    may hold."""
    try:
        return _Lists(
            await discussion_writes.turn_suppressor(src), await discussion_writes.turn_optout(src)
        )
    except (suppression.SuppressionUnreadable, attribution_optout.OptOutUnreadable):
        return None


def _count(turn: sync.TurnResult, key: str) -> None:
    turn.kind_state[key] = turn.kind_state.get(key, 0) + 1


async def _withhold(
    src: KnowledgeSource,
    address: str,
    kept: dict[str, str] | None,
    why: Withheld,
    turn: sync.TurnResult,
) -> None:
    """Count a withheld summary; one a speaker erasure withholds retires its stored copy,
    as a sync write the erasure holds does (`sync.retire_kept_out`)."""
    _count(turn, "summary_withheld")
    if why == "erased" and kept is not None:
        turn.addresses_touched.add(address)
        await sync.retire_kept_out(src, address)


async def write_summary(
    src: KnowledgeSource,
    token: str,
    uuid: str,
    transcript_uri: str,
    *,
    meeting_id: str,
    start: datetime,
    turn: sync.TurnResult,
    turn_map: TurnMap | None = None,
    people: People | None = None,
    copies: Mapping[str, dict[str, str]] | None = None,
    permissions: access_list.AccessList | None = None,
) -> Judged:
    """Copy the summary of the meeting instance `uuid` beside its live transcript copy at
    `transcript_uri`, titled by the map's topic, and answer what that came to. `turn_map`:
    the map the transcript was just written from, before the speaker suppression and the
    opt-out relabel; None reads the stored one, from which they took the people they
    remove, so it is judged with `people` too, read only when the map alone does not
    withhold the summary, a list names anyone, and there is room for a new summary.
    `copies`: the transcript's and the summary's stored copies by address, as the turn
    read them; None reads them, with the transcript's own write in view. `permissions`:
    the access list the transcript was just written with (`unread` for a namespace
    source's, which every reader of the namespace reads); None takes the stored
    transcript's (`_transcript_list`), so a mirrored summary is read by whoever reads its
    transcript.

    In order: no live transcript copy writes nothing; a meeting withheld on its map (a
    stored one also when it holds a turn the suppression took out while an entry is
    active, `_lost_turns`) counts `summary_withheld` and asks the store nothing
    (`_withhold`); a summary the turn's gate keeps out, or whose address another writer
    holds or the source's exclusion list names, is not fetched (`sync.fetch_refused`); a
    new summary past the source's document bound waits for room, counted `held` and
    answered `held` (`sync.room_for_new`); a meeting withheld on its people counts as on
    its map; a summary the store does not have counts `summary_gone` and keeps a stored
    copy (only evidence of its deletion retires it); a stored copy at the summary's
    revision built from the transcript's live revision is left; else the summary is
    written, counted `summaries_written`."""
    address = summary_address(transcript_uri)
    if address is None:
        return ""
    namespace, tag = home(src)
    if copies is None:
        with own_write_reads():  # the transcript's revision is the one just written
            copies = {
                d["source_uri"]: d
                for d in await store.revisions_at(
                    src.org, namespace, tag, [transcript_uri, address], access=permissions is None
                )
            }
    transcript = copies.get(transcript_uri)
    if transcript is None:
        return ""
    kept = copies.get(address)
    revision = int(transcript["revision"])
    stored = turn_map is None
    if stored:
        key = (namespace, transcript_uri, revision)
        turn_map = (await _stored_maps(src.org, [key])).get(key)
    lists = await _lists(src)
    if lists is None or turn_map is None:
        await _withhold(src, address, kept, "unread", turn)
        return ""
    why = lists.withheld(turn_map, transcript_uri, stored=stored)
    if not why and stored and lists.suppressor.entries:
        why = "erased" if await _lost_turns(src, transcript_uri, turn_map) else ""
    if why:
        await _withhold(src, address, kept, why, turn)
        return "settled"
    topic = turn_map.topic
    title = f"Summary: {topic or f'Meeting {meeting_id}'} · {start:%Y-%m-%d %H:%M} UTC"
    item = {"id": f"{uuid}/summary", "name": title, "createdTime": start.isoformat()}
    meta = ItemMeta(
        item_id=item["id"],
        address=address,
        item_type="other_document",
        item_time=start,
        title=title,
        topic=topic,
        meeting_id=meeting_id,
        starts_at=start,
    )
    status = turn.status
    if await sync.fetch_refused(src, item, address, kept, turn, meta=meta):
        # Refused for good, unless an exclusion list that cannot be read failed the turn.
        return "settled" if turn.status == status else ""
    new = kept is None
    if new and not await sync.room_for_new(src, turn):
        return "held"
    if people is not None and lists.may_name():
        joined = replace(turn_map, participants=(*turn_map.participants, *await people()))
        if why := lists.withheld(joined, transcript_uri, stored=True):
            await _withhold(src, address, kept, why, turn)
            return "settled"
    found_summary = await recording.summary(token, uuid)
    if found_summary is None:
        _count(turn, "summary_gone")
        return "settled"
    changed = summary_revision(found_summary.modified_at or start)
    built_from = str(revision)
    if kept is not None and (kept["source_revision"], kept["transcript_revision"]) == (
        changed,
        built_from,
    ):
        return "settled"
    if permissions is None:
        permissions = await _transcript_list(src, transcript_uri, transcript)
    item["modifiedTime"] = changed
    written = await sync.write_document(
        src,
        item,
        address,
        clean(found_summary.markdown),
        ingested_format=SUMMARY_FORMAT,
        extra_metadata={
            **meeting_id_metadata(meeting_id),
            "source_transcript_uri": transcript_uri,
            "source_transcript_revision": built_from,
        },
        source_date=changed,
        item_meta=meta,
        derived_from=[DerivedFromIn(source_uri=transcript_uri, revision=revision)],
        source_class="derived",
        author_kind="bot",
        permissions=permissions,
    )
    if not written:
        return "settled"
    turn.addresses_touched.add(address)
    _count(turn, "summaries_written")
    if new:
        sync.took_room(turn)
    return "written"


async def _transcript_list(
    src: KnowledgeSource, transcript_uri: str, transcript: Mapping[str, str]
) -> access_list.AccessList:
    """The access list of the stored transcript copy `transcript`: the one its read took,
    else read now, since an incremental turn's copies hold none. A copy gone meanwhile
    answers an unread list, which admits nobody."""
    raw = transcript.get("access_json")
    if raw is None:
        found = await store.revisions_at(src.org, *home(src), [transcript_uri], access=True)
        raw = found[0]["access_json"] if found else ""
    return access_list.from_json(raw)


def judged_key(f: Mapping[str, Any]) -> str:
    """What a listed meeting's summary is judged on: its transcript's revision and, when a
    summaries listing named the summary, the summary's (`summary_revision`)."""
    listed = f.get("summary_revision")
    return str(f["modifiedTime"]) if listed is None else f"{f['modifiedTime']} {listed}"


def judged_of(detail: Mapping[str, Any], listing: str | None) -> dict[str, str]:
    """The meetings whose summary was judged with nothing to write in `listing`, the full
    listing a turn belongs to (None for a turn outside one), from the source's sync state
    `detail`: meeting id -> `judged_key`. A map judged outside the listing is dropped, so a
    full listing judges once more a meeting an incremental turn judged before it began."""
    stored = detail.get(JUDGED_KEY)
    if not isinstance(stored, dict) or detail.get(JUDGED_IN_KEY) != listing:
        return {}
    return {k: v for k, v in stored.items() if isinstance(v, str)}


def keep_judged(
    turn: sync.TurnResult, judged: dict[str, str], listing: str | None, *, listing_ended: bool
) -> None:
    """Record `judged` in the turn's sync state with the listing it was judged in; empty
    once the turn ended a full listing, so the next full listing asks once again for a
    summary the store did not have, or that a list held."""
    turn.kind_state |= {JUDGED_KEY: {} if listing_ended else judged, JUDGED_IN_KEY: listing}


def _sweep_due(detail: Mapping[str, Any], now: datetime) -> bool:
    swept = parse_iso_aware(detail.get(SWEPT_AT_KEY))
    return swept is None or (now - swept).total_seconds() >= SWEEP_EVERY_S


async def sweep(
    src: KnowledgeSource,
    run: sync.Pass,
    turn: sync.TurnResult,
    detail: Mapping[str, Any],
    *,
    summaries: bool,
) -> None:
    """End a turn by retiring the summaries their transcript no longer stands behind,
    while the pass bound holds, each costing one of it: those whose transcript address
    holds no live copy (a person's delete, a retirement), then those an erasure's rewrite
    of their transcript left retelling a person it took out (`_retire_erased`). A bound
    that stops it marks the turn cut, and a later turn sweeps again.

    A turn that read every copy (`turn.copies`) finds both among them with no statement,
    once it found a summary there, leaving what it wrote or retired since to a later
    sweep. Any other turn of a source with `summaries` on sends a statement of each at
    most once every SWEEP_EVERY_S (SWEPT_AT_KEY): up to ORPHANS_PER_TURN orphans, the
    store's answer looked up now, and a page of moved summaries (`_moved_page`). So a
    summary whose transcript a person deleted retires within SWEEP_EVERY_S of a turn, and
    a source that never had summaries sends no statement for them."""
    now = datetime.now(UTC)
    copies = turn.copies
    if copies is None:
        if not summaries or not _sweep_due(detail, now):
            return
    elif not any(d["ingested_format"] == SUMMARY_FORMAT for d in copies):
        turn.kind_state[SWEPT_AT_KEY] = now.isoformat()  # none among them to look at
        return
    if run.cut_by():
        return
    namespace, tag = home(src)
    if copies is not None:
        touched = turn.addresses_touched
        orphans = recording_copies.orphaned(copies, touched)
        moved: list[dict[str, str]] | None = recording_copies.moved(copies, touched)
    else:
        orphans = await store.summary_orphans(src.org, namespace, tag, limit=ORPHANS_PER_TURN)
        moved = None
    retired, bound = await sync.retire_within(
        src, orphans, cause="store_retired", decided=Decided("lookup"), run=run
    )
    turn.removed += retired
    if retired:
        log.info(
            "recording source %s: %d summaries retired with their transcript",
            src.source_id,
            retired,
        )
    if not bound:
        bound = await _retire_erased(src, run, turn, detail, moved)
    if bound:
        turn.mark(sync.TurnMark.PASS_BOUND, bound=bound)
    else:
        turn.kind_state[SWEPT_AT_KEY] = now.isoformat()


def _moved_after(detail: Mapping[str, Any]) -> tuple[datetime, str] | None:
    """The write time and address of the last moved summary the previous page reached."""
    after = detail.get(MOVED_AFTER_KEY)
    if not isinstance(after, list) or len(after) != 2:
        return None
    at = parse_iso_aware(after[0])
    return None if at is None else (at, str(after[1]))


async def _moved_page(
    src: KnowledgeSource, turn: sync.TurnResult, detail: Mapping[str, Any]
) -> list[dict[str, str]]:
    """The next page of MOVED_PER_TURN summaries built from another revision of their
    transcript than its live one (`store.summaries_moved`), the latest rewrites first,
    past the last one the previous page reached (MOVED_AFTER_KEY): the next page starts
    past this one, and after a short page the walk starts from the latest again, so a
    summary the map does not decide keeps no other from being reached. The position moves
    only once its page was judged (`_retire_erased`)."""
    namespace, tag = home(src)
    moved = await store.summaries_moved(
        src.org, namespace, tag, after=_moved_after(detail), limit=MOVED_PER_TURN
    )
    last = moved[-1] if len(moved) == MOVED_PER_TURN else None
    turn.kind_state[MOVED_AFTER_KEY] = (
        [last["ingested_at"], last["source_uri"]] if last is not None else None
    )
    return moved


async def _retire_erased(
    src: KnowledgeSource,
    run: sync.Pass,
    turn: sync.TurnResult,
    detail: Mapping[str, Any],
    moved: Sequence[dict[str, str]] | None,
) -> str:
    """While a speaker erasure's entry is active in the namespace, judge the summaries
    built from another revision of their transcript than its live one, `moved` or else a
    page the store lists (`_moved_page`), on the live revision's map: one whose meeting an
    entry names there, or whose map holds a turn the erasure took out (`_lost_turns`), is
    retired as the erasure decided and counted `summary_withheld`. One the map does not
    decide, such as that of a person who never spoke, waits for a listing that reads its
    summary. Answers the pass bound that stopped it, '' when none did; a stopped page is
    read again."""
    try:
        suppressor = await discussion_writes.turn_suppressor(src)
    except suppression.SuppressionUnreadable:
        return ""  # nothing is decided on a list that cannot be read
    if not suppressor.entries:
        return ""
    if moved is None:
        moved = await _moved_page(src, turn, detail)
    namespace = home(src)[0]
    keys = {d["source_uri"]: (namespace, d["transcript_uri"], int(d["revision"])) for d in moved}
    maps = await _stored_maps(src.org, list(keys.values()))
    for address, key in keys.items():
        turn_map = maps.get(key)
        if turn_map is None or not (
            suppressor.named_in(turn_map, "", key[1]) or await _lost_turns(src, key[1], turn_map)
        ):
            continue
        if bound := run.cut_by():
            turn.kind_state.pop(MOVED_AFTER_KEY, None)  # the page is read again
            return bound
        run.left -= 1
        _count(turn, "summary_withheld")
        turn.addresses_touched.add(address)
        await sync.retire_kept_out(src, address)
    return ""


__all__ = [
    "COUNTS",
    "JUDGED_IN_KEY",
    "JUDGED_KEY",
    "MOVED_AFTER_KEY",
    "MOVED_PER_TURN",
    "ORPHANS_PER_TURN",
    "SWEEP_EVERY_S",
    "SWEPT_AT_KEY",
    "Judged",
    "People",
    "Withheld",
    "covered",
    "judged_key",
    "judged_of",
    "keep_judged",
    "sweep",
    "write_summary",
]
