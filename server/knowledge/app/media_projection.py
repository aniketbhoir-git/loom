"""What transcribing a source's audio and video would take, projected by the dry run of an
add and by a check: the hours of media one window transcribes, whether the namespace's
daily quota covers them, how long the first sync (a Drive source) or the first backfill (a
recording source) takes at that quota, and what a priced remote transcriber charges. A
rolling Drive source transcribes each file again at its copy's re-derive age, and its
files fit the quota when it transcribes them all before a copy's expire age
(server/knowledge/domain/rolling.py); one whose copies are not derived again (a strict
window, or none) transcribes each file once, so only its first sync is projected. A Drive
source counts only the files its turns' gate lets through: its retention and exclusion
rules keep the others from being fetched (server/knowledge/app/source_gate.py).

The projection runs right after the probe, within what is left of its bound
(`Probe.deadline`), and starts from what the probe read: a recording source's count of
people and the newest window of the first of them are never read again. Every further read
draws in the caller's upstream budget scope. Past the deadline, once the budget or the
store refuses a read for its rate, or when the store refuses a recording listing's page
token, it answers what it read, marked `cut`: the hours are then a floor, as they are when
a file or meeting the store gives neither a length nor a size for counts as none. Hours
scaled from the people read to a recording scope's whole count are marked `estimated`, as
lengths estimated from file size are, and never `cut`, whatever stopped the listings: the
people not read may hold more or less than those read, so a scaled figure is an estimate.
Any other failed read answers None, and the probe's own answer stands: the projection
never fails the dry run or the check.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from server.clients import gdrive, recording, upstream_draw
from server.clients._vendor import RateLimited, VendorError
from server.core import instances, upstream_budget
from server.core.datetimes import utc_now
from server.core.document_formats import routed_format_of
from server.knowledge.api.models_sources import KnowledgeSourceTranscription
from server.knowledge.app import (
    extractors,
    source_controls,
    source_gate,
    source_probes,
    source_rules,
    source_sync,
    source_sync_recording,
)
from server.knowledge.domain import media, recording_scope, rolling
from server.knowledge.domain.legal_holds import HeldSet
from server.knowledge.domain.media import MediaCapabilities
from server.knowledge.domain.source_controls import Controls, ControlsUnreadable
from server.knowledge.domain.source_rules import RuleSet, RulesUnreadable
from server.knowledge.domain.sources import (
    GDRIVE_MEDIA_KINDS,
    KnowledgeSource,
    include_in,
    include_media_prefixes,
    media_kind_of,
)
from server.settings import settings

log = logging.getLogger(__name__)

PROJECTION_FILES = 2000  # not a setting: the files or meetings one projection counts
ASSUMED_BYTES_PER_S = 16_000  # not a setting: 128 kbit/s, for media the store gives no length
# What a Drive file's length is read from (a video's own, else its size), and what the
# gate judges it by (`source_gate.meta_of`).
_FILE_FIELDS = "id,name,mimeType,modifiedTime,webViewLink,size,videoMediaMetadata(durationMillis)"
# The pages of one person's dated listing it reads.
_PAGES = recording.recordings_pages(PROJECTION_FILES)

Route = Literal["local", "remote", "none", "unpriced", "unread"]
# Each format's route capabilities, by the format and the URL of its route.
Routes = dict[tuple[str, str], MediaCapabilities]


@dataclass(slots=True)
class _Read:
    """What the projection counted so far, kept as it reads, so a cut keeps it."""

    seconds: float = 0.0
    files: int = 0
    estimated: bool = False
    cut: bool = False
    scaled: bool = False
    users_read: int = 0
    routes: Routes = field(default_factory=dict)  # as `_route` read them

    def full(self) -> bool:
        """Whether `PROJECTION_FILES` are counted: nothing more is, and the answer is cut."""
        return self.files >= PROJECTION_FILES

    def add(self, seconds: float, *, estimated: bool = False) -> None:
        """One file or meeting of `seconds`, `estimated` when the store gave no length."""
        self.files += 1
        self.seconds += seconds
        self.estimated = self.estimated or estimated

    def scale(self, users_in_scope: int) -> float:
        """The factor from the people read to a scope's `users_in_scope`, marking the count
        by it: more people than were read (past `source_probes.PROJECTION_USERS`, or a cut)
        scale it, an estimate (`scaled`, `estimated`) and never a floor; with no one read,
        the count is cut, its hours a floor."""
        if users_in_scope <= self.users_read:
            return 1.0
        if not self.users_read:
            self.cut = True
            return 1.0
        self.scaled = self.estimated = True
        return users_in_scope / self.users_read

    def max_seconds(self, fmt: str, media_type: str) -> int:
        """The longest media a job of `fmt`, routed by `media_type`, takes: the lower of
        knowledge_stt_max_media_seconds and its route's bound, as every job path caps it
        (`media.effective_max_seconds`); the setting alone when no route was read for it."""
        setting = int(settings.knowledge_stt_max_media_seconds)
        caps = self.routes.get((fmt, extractors.endpoint_for(fmt, media_type))) if fmt else None
        return setting if caps is None else media.effective_max_seconds(setting, caps)


async def project(
    src: KnowledgeSource,
    credential: str,
    probe: source_probes.Probe,
    governance: tuple[Controls, RuleSet] | None = None,
) -> KnowledgeSourceTranscription | None:
    """The projection of `src`, a source that transcribes (`media_sources.transcribes`),
    read with its shared `credential` from what `probe` read and within its deadline; None
    when a read failed but for the deadline, a rate limit, a refused page token or a shared
    drive or file item the store no longer finds. A Drive source's gate is `governance`,
    the retention controls and exclusion rules an add sets, else the stored source's."""
    # A recording source that transcribes holds a config this build reads (`transcribes`).
    rs = recording_scope.parse(src.config)[0] if src.kind == "recording" else None
    read = _Read()
    route: Route = "unread"
    backend = ""
    # The probe's listing of the first person, never listed again: counted at its routes'
    # bounds once they are read, else, past the deadline, at the setting's.
    first: Iterable[Mapping[str, Any]] = ()
    if rs is not None and rs.scope != "ids":
        read.cut = probe.listed_cut
        first = probe.listed
        read.users_read = int(bool(probe.scope_users))
    left_s = probe.deadline - asyncio.get_running_loop().time()
    try:
        with upstream_draw.step(deadline=time.monotonic() + left_s):
            async with asyncio.timeout_at(probe.deadline):
                route, backend, read.routes = await _route(src)
                _count_meetings(first, read)
                first = ()
                if rs is None:
                    await _drive(src, credential, read, await _gate(src, governance))
                else:
                    await _recording(rs, credential, probe, read)
    except (TimeoutError, RateLimited):
        read.cut = True
    except (VendorError, upstream_budget.Unavailable, ControlsUnreadable, RulesUnreadable) as e:
        log.info("transcription projection of a %s source not read: %s", src.kind, type(e).__name__)
        return None
    _count_meetings(first, read)  # still held only when the deadline cut the routes' read
    if rs is None:
        return _drive_answer(src, read, route, backend)
    return _recording_answer(rs, probe, read, route, backend)


def _drive_answer(
    src: KnowledgeSource, read: _Read, route: Route, backend: str
) -> KnowledgeSourceTranscription:
    """A Drive source's projection from the files `read`. A window that derives again
    asks for each file again at its copy's re-derive age: `days / rederive age` times a
    window of `days` days. The files fit when the quota transcribes them all within a
    copy's expire age: a job it holds then waits past the re-derive age but never past the
    copy's life, so a window transcribes no more than the quota does in it. Any other
    source transcribes each file once, as it is new or changed."""
    window = rolling.rolling_of(src)
    if window is None or not window.rederive:
        return _answer(read, route, backend, backfill_s=read.seconds, fits=True)
    margin = timedelta(hours=int(settings.knowledge_source_rolling_margin_hours))
    window_s = read.seconds * (timedelta(days=window.days) / window.rederive_age(margin))
    fits = _fits(read.seconds, window.expire_age / timedelta(days=1))
    if fits:
        window_s = min(window_s, int(settings.knowledge_stt_daily_audio_seconds) * window.days)
    return _answer(
        read,
        route,
        backend,
        window_s=window_s,
        window_days=window.days,
        backfill_s=read.seconds,
        fits=fits,
    )


def _recording_answer(
    rs: recording_scope.RecordingScope,
    probe: source_probes.Probe,
    read: _Read,
    route: Route,
    backend: str,
) -> KnowledgeSourceTranscription:
    """A recording source's projection from the meetings `read`: a month's meetings, the
    backfill's months, and `meeting_transcripts` when it keeps the store's own meeting
    transcripts (`transcripts: all`, with the credential's scope for them)."""
    # Scale the listed days to a 30-day window: a backfill under 30 days lists fewer days.
    listed_days = (
        source_sync_recording.ZOOM_LISTING_DAYS
        if rs.scope == "ids"
        else recording_scope.window_days(
            recording_scope.plan_windows(datetime.now(UTC), rs.backfill_days)[0]
        )
    )
    seconds = read.seconds * recording_scope.WINDOW_DAYS / listed_days
    if rs.scope != "ids":
        seconds *= read.scale(probe.users or 0)
    return _answer(
        read,
        route,
        backend,
        window_s=seconds,
        window_days=recording_scope.WINDOW_DAYS,
        backfill_s=seconds * rs.backfill_days / recording_scope.WINDOW_DAYS,
        backfill_days=rs.backfill_days,
        fits=_fits(seconds, recording_scope.WINDOW_DAYS),
        meeting_transcripts=rs.transcripts == "all"
        and all(m.get("feature") != "meeting_transcripts" for m in probe.missing_scopes),
    )


async def _route(src: KnowledgeSource) -> tuple[Route, str, Routes]:
    """The route the source's media goes to, read once before any listing, the backend
    its cost is read for, and each format's route capabilities: `none` when no route takes
    any format it transcribes, or before every live replica transcribes a source's media;
    `unread` when the replicas or a route's capabilities could not be read; `unpriced` for
    a remote route with no price set, else `remote` or `local`. A remote route among the
    formats' routes decides the cost."""
    fleet = await instances.fleet_state_cached(media.SOURCE_MEDIA_MIGRATION)
    if fleet is None:
        return "unread", "", {}
    if not fleet:
        return "none", "", {}
    try:
        routes = {
            (fmt, extractors.endpoint_for(fmt, mt)): r
            for fmt, mt in _formats(src)
            if (r := await extractors.media_route(fmt, mt))
        }
    except extractors.ExtractorUnavailable:
        return "unread", "", {}
    if not routes:
        return "none", "", {}
    remote = next((r.backend for r in routes.values() if r.backend != "local"), None)
    if remote is None:
        return "local", "local", routes
    if settings.knowledge_stt_price_per_minute_usd is None:
        return "unpriced", remote, routes
    return "remote", remote, routes


def _formats(src: KnowledgeSource) -> list[tuple[str, str]]:
    """The formats the source transcribes, each with a media type it is routed by: a
    recording's audio and video files; each media kind a Drive source includes, alone and
    with each media type a route is keyed by that names the kind, since a Drive file goes
    by its own media type when its kind has no route (`extractors.endpoint_for`)."""
    if src.kind == "recording":
        return list(recording.MEDIA_FILE_TYPES.values())
    keys = settings.document_extractor_routes()
    return [
        (kind, media_type)
        for kind in include_in(src.config)
        if kind in GDRIVE_MEDIA_KINDS
        for media_type in ("", *(key for key in keys if routed_format_of(key) == kind))
    ]


async def _gate(
    src: KnowledgeSource, governance: tuple[Controls, RuleSet] | None
) -> source_gate.Gate:
    """The gate a turn of `src` opens, over `governance`, else the source's stored
    retention controls and exclusion rules (ControlsUnreadable, RulesUnreadable when they
    cannot be read), with nothing kept before and no legal hold: deciding a listed item
    reads neither."""
    controls, rules = governance or (
        await source_controls.controls_of(src),
        await source_rules.rules_of(src),
    )
    return source_gate.Gate(src, controls, HeldSet({}, {}), utc_now(), {}, {}, rules=rules)


async def _drive(
    src: KnowledgeSource, credential: str, read: _Read, gate: source_gate.Gate
) -> None:
    """Count the audio and video files of the source's items that `gate` lets through:
    one query of every folder item (`gdrive.MAX_PARENTS` a query), one of each shared
    drive and filter, each of files changed since the source's retention cutoff when it
    keeps older files out, then each file item's metadata, until `PROJECTION_FILES`. A
    recursive folder's subfolders are not walked: the count is cut. A shared drive or file
    item the account no longer finds counts nothing, as a turn notes it and lists the
    rest; any other listing it does not find fails the projection, as it fails a turn."""
    token = await gdrive.access_token(gdrive.parse_service_account(credential))
    include = include_in(src.config)
    read.cut = any(i["type"] == "folder" and i.get("recursive") for i in src.items)
    after = _retained_after(gate)
    seen: set[str] = set()
    for query, drive_id in _drive_queries(src.items, include):
        if read.full():
            return
        left = PROJECTION_FILES - read.files
        try:
            found, whole = await gdrive.list_query(
                token,
                query,
                drive_id=drive_id,
                modified_after=after,
                fields=_FILE_FIELDS,
                limit=left,
            )
        except gdrive.NotFound:
            if not drive_id:
                raise
            continue  # a shared drive the account left
        # More than `left` files: the listing may have stopped with pages left, which a
        # count of files not yet seen can stay under.
        read.cut = read.cut or not whole or len(found) > left
        _count_files(found, seen, read, gate)
    prefixes = tuple(include_media_prefixes(include))
    for item in src.items:
        if item["type"] != "file" or item["id"] in seen or read.full():
            continue
        try:
            meta = await gdrive.file_meta(token, item["id"], fields=_FILE_FIELDS)
        except gdrive.NotFound:
            continue  # the add refused it; a turn notes it
        if not meta.get("trashed") and str(meta.get("mimeType") or "").startswith(prefixes):
            _count_files([meta], seen, read, gate)


def _retained_after(gate: source_gate.Gate) -> str:
    """The modification stamp a listing asks for files changed after: the source's
    retention cutoff when its scope covers a file that is no Google Doc, as every media
    file is (`source_gate.meta_of` types it `other_document`), so the gate keeps an older
    one out; '' with none. To the second below the cutoff, so the gate decides the rest."""
    cutoff = gate.controls.cutoff(gate.now)
    if cutoff is None or not gate.controls.in_scope(gate.src.kind, "other_document"):
        return ""
    return cutoff.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _drive_queries(items: list[dict[str, Any]], include: list[str]) -> list[tuple[str, str]]:
    """The (query, shared drive id) of each listing of media files the items make: every
    folder's own files, each shared drive's and each filter's whose kinds name media."""
    prefixes = include_media_prefixes(include)
    folders = [i["id"] for i in items if i["type"] == "folder"]
    queries = [
        (gdrive.folder_query(folders[n : n + gdrive.MAX_PARENTS], [], prefixes), "")
        for n in range(0, len(folders), gdrive.MAX_PARENTS)
    ]
    for item in items:
        if item["type"] == "shared_drive":
            queries.append((gdrive.drive_query([], prefixes), item["id"]))
        elif item["type"] == "filter" and (
            kinds := include_media_prefixes(include, item.get("kinds"))
        ):
            queries.append((gdrive.filter_query(item, [], kinds), ""))
    return queries


def _count_files(
    found: Iterable[dict[str, Any]], seen: set[str], read: _Read, gate: source_gate.Gate
) -> None:
    """Count each file of `found` not yet `seen` that `gate` lets through, as a turn's
    does before it fetches the file, and that a job may transcribe (`_transcribable`),
    until `PROJECTION_FILES`: a video of its own length, any other of its size at
    `ASSUMED_BYTES_PER_S`, estimated, and one the store gives neither for as none, a floor
    (`_count_by_size`)."""
    for f in found:
        file_id = str(f.get("id") or "")
        if file_id in seen:
            continue
        if read.full():
            return
        seen.add(file_id)
        if gate.check(source_gate.meta_of(gate.src, f, source_sync.source_uri_of(f)), final=False):
            continue  # past the retention, or excluded by a rule: never fetched
        meta = f.get("videoMediaMetadata")
        millis = _whole(meta.get("durationMillis")) if isinstance(meta, Mapping) else None
        seconds = None if millis is None else millis / 1000
        size = source_sync.listed_size(f)
        mime = str(f.get("mimeType") or "")
        if not _transcribable(seconds, size, read.max_seconds(media_kind_of(mime), mime)):
            continue
        if seconds is not None:
            read.add(seconds)
        else:
            _count_by_size(size, read)


async def _recording(
    rs: recording_scope.RecordingScope,
    credential: str,
    probe: source_probes.Probe,
    read: _Read,
) -> None:
    """Count a recording source's meetings with no transcript: for an id list, each
    meeting its probe listed, read one at a time; for a scope, the dated listing of each
    person after the first, in the probe's order, up to `source_probes.PROJECTION_USERS`
    read in all. A person the store does not know counts as read, with no meeting, as a
    turn counts them."""
    ids = probe.listed_ids if rs.scope == "ids" else []
    others = probe.scope_users[1 : source_probes.PROJECTION_USERS] if rs.scope != "ids" else []
    if not (ids or others):
        return
    token = (await source_sync_recording.open_session(rs.provider, credential)).token
    for uuid in ids:
        if read.full():
            return
        found = await recording.zoom_recording(token, uuid)
        if found is not None:
            _count_meetings([found], read)
    start, end = recording_scope.plan_windows(datetime.now(UTC), rs.backfill_days)[0]
    for user in others:
        if read.full():
            return
        try:
            listing = await recording.user_recordings(
                token, user, start=start, end=end, max_pages=_PAGES
            )
        except recording.UserGone:
            read.users_read += 1
            continue
        except recording.PageTokenExpired:
            read.cut = True  # walked again by a turn; the projection stops
            return
        read.users_read += 1
        read.cut = read.cut or listing.cut
        _count_meetings(listing.meetings, read)


def _count_meetings(meetings: Iterable[Mapping[str, Any]], read: _Read) -> None:
    """Count each meeting a transcriber would take: one with a media file and no completed
    transcript file, that a job may transcribe (`_transcribable`), of its listed length in
    minutes, else its media file's size at `ASSUMED_BYTES_PER_S` (`_count_by_size`)."""
    for m in meetings:
        files = source_sync_recording.media_files(m)
        if not files or source_sync_recording.has_transcript(m):
            continue
        if read.full():
            return
        minutes = _whole(m.get("duration"))
        seconds = minutes * 60.0 if minutes else None
        fmt, media_type = recording.MEDIA_FILE_TYPES[files[0].file_type]
        if not _transcribable(seconds, files[0].size, read.max_seconds(fmt, media_type)):
            continue
        if seconds is not None:
            read.add(seconds)
        else:
            _count_by_size(files[0].size, read)


def _transcribable(seconds: float | None, size: int | None, max_seconds: int) -> bool:
    """Whether a turn hands a file of `seconds` (None: not known) and `size` bytes (None:
    not known) to a job that may transcribe it: one past knowledge_stt_max_media_bytes is
    given up `too_large` before any job, and a job fails one past `max_seconds`
    (`_Read.max_seconds`) `too_long`."""
    return (size is None or size <= settings.knowledge_stt_max_media_bytes) and (
        seconds is None or seconds <= max_seconds
    )


def _count_by_size(size: int | None, read: _Read) -> None:
    """One file or meeting the store gave no length for, counted from its `size` at
    `ASSUMED_BYTES_PER_S`, estimated; with no size it counts as none, and the hours are a
    floor (`cut`)."""
    if size is None:
        read.add(0.0)
        read.cut = True
    else:
        read.add(size / ASSUMED_BYTES_PER_S, estimated=True)


def _whole(raw: object) -> int | None:
    """A whole number at or above 0 the store sent as a number or a string; else None."""
    if isinstance(raw, bool):
        return None
    try:
        value = int(raw) if isinstance(raw, int | str) else None
    except ValueError:
        return None
    return value if value is not None and value >= 0 else None


def _fits(seconds: float, days: float) -> bool:
    """Whether the daily quota transcribes `seconds` within `days`, the seconds rounded to
    0.1 h as the lines print them."""
    return _hours(seconds) * 3600 <= int(settings.knowledge_stt_daily_audio_seconds) * days


def _hours(seconds: float) -> float:
    """`seconds` in hours rounded to 0.1 h, as the projection answers them."""
    return round(seconds / 3600, 1)


def _answer(
    read: _Read,
    route: Route,
    backend: str,
    *,
    backfill_s: float,
    fits: bool,
    window_s: float | None = None,
    window_days: int | None = None,
    backfill_days: int | None = None,
    meeting_transcripts: bool = False,
) -> KnowledgeSourceTranscription:
    """The projection of `window_s` a window of `window_days` (None for a source that
    transcribes each file once, which no window outruns) and `backfill_s` for the first
    sync or backfill: hours rounded to 0.1 h, costs to 0.01 USD, both from the rounded
    hours, so the figures agree as printed."""
    quota_s = int(settings.knowledge_stt_daily_audio_seconds)
    backfill = _hours(backfill_s)
    hours = _hours(window_s) if window_s is not None else None
    price = settings.knowledge_stt_price_per_minute_usd

    def cost(h: float | None) -> float | None:
        if route != "remote" or h is None:
            return None
        return round(media.stt_cost_usd(h * 3600, backend, price), 2)

    return KnowledgeSourceTranscription(
        audio_hours_per_window=hours,
        window_days=window_days,
        daily_quota_hours=_hours(quota_s),
        fits=fits,
        files_counted=read.files,
        estimated=read.estimated,
        cut=(read.cut or read.full()) and not read.scaled,
        backfill_hours=backfill,
        backfill_days=backfill_days,
        backfill_days_at_quota=math.ceil(backfill * 3600 / quota_s) if quota_s else None,
        cost_usd_per_window=cost(hours),
        backfill_cost_usd=cost(backfill),
        route=route,
        meeting_transcripts=meeting_transcripts,
    )


__all__ = [
    "ASSUMED_BYTES_PER_S",
    "PROJECTION_FILES",
    "Route",
    "project",
]
