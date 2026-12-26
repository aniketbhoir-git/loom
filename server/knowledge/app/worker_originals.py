"""A source worker's originals in its turn: `knowledge.source.worker.put` with
`payload_kind` `original` or `transcript`, once every live process takes them
(`worker_originals.WORKER_ORIGINALS_MIGRATION`).

A file the worker uploaded under its turn's claim (POST /v1/knowledge.upload with
`source` and the claim header) is stored where the source's copies live, the namespace
or a mirrored source's mirror (`original_home`), by an upload row whose actor is the
sync's, so no other writer's upload is put as a source's copy. A put with no `upload_id`
asks whether the bytes are needed (`probe`): a copy read from the same bytes, a
transcription of them still open, or one that ended failed or cancelled and is not
submitted again yet, answers without an upload. With the `upload_id` (`put_original`) a
document is extracted in the put and stored as the copy with the file as its original;
an audio or video file is queued as a source media job of kind `table`
(`media_sources.TableMedia`), whose transcript the ingest worker writes as the copy; a
transcript file is converted here, held in the claim upload pool while it is read. A
put of a transcript in Loom's JSON form (`put_transcript`) is converted here too.

Every copy is written by `source_worker_turns.write_copy`, as a text put's is, with the
pages its links point to quoted after its text under the source's unfurl option, and a
transcript after the speaker suppression and the attribution opt-out
(`discussion_writes.suppressed_for_write`). A transcript's copy keeps no original: the
file holds the turns and the names the suppression and the opt-out took out. Nothing
here logs an address, a name or a title: only ids and codes.
"""

from __future__ import annotations

import asyncio
import functools
import logging
from datetime import datetime
from typing import Any, NamedTuple

from server.core import admission, instances
from server.core.ch import own_write_reads, sequential_reads
from server.core.datetimes import to_naive_utc
from server.core.diagnostics import codes_only
from server.core.document_formats import format_of
from server.core.errors import BackendUnavailableError, ValidationError
from server.knowledge.api.models_source_worker import (
    KnowledgeSourceWorkerPutInput,
    KnowledgeSourceWorkerPutOutput,
)
from server.knowledge.app import (
    attribution_optout,
    catalog_tags,
    discussion_writes,
    extractors,
    ingest,
    ingest_jobs,
    media_sources,
    suppression,
)
from server.knowledge.app import source_worker_turns as turns
from server.knowledge.app.mcp_worker_read import MAX_LIVE_TEXT_BYTES
from server.knowledge.domain import access_list, convert, hidden_text, media, transcript_upload
from server.knowledge.domain.assigned_source import assigned_uri, copy_uri
from server.knowledge.domain.discussion import DiscussionItem, ItemMeta
from server.knowledge.domain.ingest_states import OPEN_STATES
from server.knowledge.domain.item_links import WriteCounts
from server.knowledge.domain.legal_holds import HoldsUnreadable
from server.knowledge.domain.media import MediaCapabilities, MediaSourceRef
from server.knowledge.domain.source_fields import BYTES_KEY
from server.knowledge.domain.sources import SYNC_WORKER_ACTOR, json_object, retention_governed
from server.knowledge.domain.unfurl import Sections
from server.knowledge.domain.worker_originals import ObjectKind, kind_of
from server.knowledge.store import blobs
from server.knowledge.store import documents as documents_repo
from server.knowledge.store import sources as store
from server.memory.app import labels as write_labels
from server.observability.budget_shape import note_budget_shape
from server.settings import settings

log = logging.getLogger(__name__)

Answer = KnowledgeSourceWorkerPutOutput

# Why a transcript's put waits: a governance read its write needs did not answer, and a
# transcript is never written without the namespace's speaker rules.
RULES_UNREAD = "the namespace's speaker rules could not be read; send the document again later"
_RULES_UNREAD_ERRORS = (
    suppression.SuppressionUnreadable,
    attribution_optout.OptOutUnreadable,
    HoldsUnreadable,
)


async def put(
    turn: turns.Turn,
    input: KnowledgeSourceWorkerPutInput,
    declared: write_labels.Declared,
    now: datetime,
) -> Answer:
    """A put of an original (`probe` without an `upload_id`, else `put_original`) or of a
    transcript (`put_transcript`), labelled from `declared` as a text put's copy is. Its
    answer counts the declared links and facet values its copy does not keep, and what its
    copy's derive in the put did not store, as a text put's does
    (`turns.counted_answer`): a probe's `upload_required` counts none, so the put that
    sends the bytes counts them once."""
    checked = turns.checked_upload(input)
    derive_counts: dict[str, WriteCounts] = {}
    with turns.derive_counted(turn, derive_counts):
        if input.payload_kind == "transcript":
            answer = await put_transcript(turn, input, checked, declared, now)
        elif not input.upload_id:
            answer = await probe(turn, input, checked, declared, now)
        else:
            answer = await put_original(turn, input, checked, declared, now)
    return turns.counted_answer(answer, checked, derive_counts)


async def original_home(turn: turns.Turn) -> str:
    """Where a claim upload of the turn is stored: where the source's copies live, the
    namespace of a namespace source, a mirrored source's mirror (made now when it has
    none, under the turn proved again) for every format. A document's original lives
    beside its copy, and an audio or video file beside its media job, which runs there."""
    return (await turns.with_mirror(turn)).home


class Plan(NamedTuple):
    """What a put of an original resolved before any write: the turn it is stored under
    (with its mirror for a list), the copy as it will be written but for its text, how it
    is written, the format the file is read as, and its transcription options. A
    transcript put names no file: no format, and no options."""

    turn: turns.Turn
    copy: turns.Copy
    kind: ObjectKind
    fmt: str = ""
    options: media.MediaOptions = media.MediaOptions()


def _answer(status: str, plan: Plan | None = None, **fields: Any) -> Answer:
    return Answer(status=status, format=plan.fmt if plan is not None else "", **fields)


async def _plan(
    turn: turns.Turn, input: KnowledgeSourceWorkerPutInput, checked: turns.Upload, now: datetime
) -> Plan | Answer:
    """The put's original checked and placed, writing nothing; the first answer of these,
    in order, wins: invalid input (no field echoed), `too_large` past
    knowledge_source_worker_max_original_bytes, `unchanged` for an address the exclusion
    list names, `access_missing`, `unchanged` for an upload the source's retention or
    first-run window keeps out. `checked`: the put's upload (`checked_upload`)."""
    try:
        options = media.parse_media_options(
            {
                "participants": [p.model_dump() for p in input.participants],
                "recording_link": input.recording_link,
                "started_at": input.started_at or None,
            }
        )
    except media.MediaOptionsInvalid as e:
        raise ValidationError(str(e)) from None
    try:
        fmt = format_of(input.filename, input.media_type)
    except ValueError:
        raise ValidationError(
            "filename, media_type: a format this server reads", field="filename"
        ) from None
    if input.size_bytes > settings.knowledge_source_worker_max_original_bytes:
        return Answer(status="too_large", format=fmt)
    kind = kind_of(fmt)
    placed = await _placed(
        turn,
        input,
        checked,
        now,
        fmt=fmt,
        ingested_format="transcript" if kind == "media" else fmt,
    )
    if isinstance(placed, Answer):
        return placed
    turn, copy = placed
    copy.metadata[BYTES_KEY] = input.content_sha256
    return Plan(turn, copy, kind, fmt, options)


async def _placed(
    turn: turns.Turn,
    input: KnowledgeSourceWorkerPutInput,
    checked: turns.Upload,
    now: datetime,
    *,
    fmt: str,
    ingested_format: str,
) -> tuple[turns.Turn, turns.Copy] | Answer:
    """Where a put of an original or a transcript writes its copy, and the copy but for
    its text, writing nothing: `unchanged` for an address the exclusion list names, then
    `access_missing`, then `unchanged` for an upload the source's retention or first-run
    window keeps out (`kept_by_controls`). The turn is `put_home`'s, with its mirror for a
    list."""
    src = turn.src
    uri = copy_uri(src, input.document_id)
    if await turns.excluded(turn, assigned_uri(src.source_id, input.document_id)):
        await turns.admitted(turn, uri)
        return Answer(status="unchanged", source_uri=uri, format=fmt)
    homed = await turns.put_home(turn, input, now)
    if isinstance(homed, Answer):
        return homed
    turn, access, home = homed
    # As a put answers it: a copy past retention is left to the governance pass. A
    # mirrored source takes no retention, so nothing reads its mirror outside the scope.
    if retention_governed(src) and await turns.kept_by_controls(
        turn,
        checked.date,
        copy_held=functools.partial(turns.holds_copy, src, home, uri, input.moved_from),
    ):
        await turns.admitted(turn, uri)
        return Answer(status="unchanged", source_uri=uri, format=fmt)
    tags, metadata = turns.upload_fields(
        turn,
        input,
        checked,
        uri,
        await catalog_tags.wanted_for(turn.src),
        ingested_format=ingested_format,
    )
    copy = turns.Copy(
        uri=uri,
        home=home,
        title=checked.title,
        text="",
        revision=input.revision,
        tags=tags,
        metadata=metadata,
        access=access,
    )
    return turn, copy


async def _refresh(
    plan: Plan,
    input: KnowledgeSourceWorkerPutInput,
    held: dict[str, Any] | None,
    declared: write_labels.Declared,
    now: datetime,
) -> Answer | None:
    """The answer for a copy that can be searched and was read from the put's bytes,
    which are then not read again; None for any other. At the put's revision, title and
    list nothing is written (`unchanged`); with the same title and tags its row alone is
    (`keeps_chunks`, `unchanged`); else the copy's own text, before the pages it quotes,
    is written again under the new title or tags, screened under the source's policy now,
    its original, hidden passages and turn map carried, its description built again
    without those passages and its links quoted as a text put's are (`write_copy`),
    unless a person erasure's keep-out holds the new title (`unchanged`, the copy retired,
    as a text put's is). A transcript file's put that names no title keeps the copy's."""
    if held is None or not held["searchable"] or held["bytes_sha256"] != input.content_sha256:
        return None
    if plan.kind == "transcript" and not plan.copy.title:
        # A put naming none titles the copy by the file (`_put_transcript_file`), which is
        # not read again here: the title the copy holds stands.
        plan = plan._replace(copy=plan.copy._replace(title=held["title"]))
    turn, copy = plan.turn, plan.copy
    src = turn.src
    same = held["title"] == copy.title and turns.same_copy(
        turn.bound_s, held, copy.revision, copy.access, now
    )
    if same or await turns.keeps_chunks(
        src,
        copy.home,
        functools.partial(turns.commit_guard, turn),
        copy.uri,
        (copy.title, None, copy.tags),
        {**copy.metadata, "source_worker_subject": src.worker_subject},
        access=copy.access,
    ):
        await turns.admitted(turn, copy.uri)
        return _answer("unchanged", plan, source_uri=copy.uri)
    # not served: the copy's own text is screened and written again as the copy, and the
    # put answers a status alone
    with own_write_reads():
        live = await documents_repo.get_one(src.org, copy.home, copy.uri)
    if live is None or live.actor != SYNC_WORKER_ACTOR:
        return None
    sections = Sections.from_json(live.unfurl_json, live.content)
    own = sections.item_text(live.content) if sections is not None else live.content
    address = assigned_uri(src.source_id, input.document_id)
    if (kept := await _keep_out(plan, address, own)).held:
        return _answer("unchanged", plan, source_uri=copy.uri)
    stored = json_object(live.metadata)
    reading = {key: stored[key] for key in turns.READING_KEYS if key in stored}
    again = copy._replace(text=own, metadata={**copy.metadata, **reading})
    # The head's extraction marks and turn map go with its own text, which comes before
    # every page, so they are moved onto the screened text even where the policy now
    # masks more of it: the write keeps a head's own only for the same text. The write's
    # screen finds its own marks again.
    status = await turns.write_copy(
        await turns.turn_writer(turn, declared, now),
        again,
        quoting=(address, kept.erased),
        hidden=hidden_text.without_screen(hidden_text.carried(live, live.content)),
        turn_map=await discussion_writes.carried_map(live, live.content, again.metadata),
    )
    return _written(plan, status)


def _written(plan: Plan, status: turns.CopyStatus) -> Answer:
    """A put's answer for what `write_copy` did."""
    uri = plan.copy.uri if status in ("stored", "unchanged") else ""
    return _answer(status, plan, source_uri=uri)


class _Served(NamedTuple):
    """Whether this deployment reads an original now: the answer when it cannot, and the
    route an audio or video file goes to when it can."""

    refused: Answer | None
    route: MediaCapabilities | None = None


async def _unserved(plan: Plan, input: KnowledgeSourceWorkerPutInput) -> _Served:
    """`no_extractor`, `too_large` or `extractor_unavailable` when this deployment cannot
    read the original now. An audio or video file needs every live process to transcribe
    a source's media and a route that declares its format (answered when it has both),
    and is bounded by knowledge_stt_max_media_bytes; a document needs an extractor that
    declares its format, and is bounded by that extractor's `max_bytes`; a transcript is
    read whole in the put, as a plain upload of one is read whole, and is bounded as one
    (knowledge_upload_max_bytes)."""
    fmt, size = plan.fmt, input.size_bytes
    try:
        if plan.kind == "media":
            if not await instances.fleet_at_cached(media.SOURCE_MEDIA_MIGRATION):
                return _Served(_answer("no_extractor", plan))
            route = await extractors.media_route(fmt, input.media_type)
            if route is None:
                return _Served(_answer("no_extractor", plan))
            if size > settings.knowledge_stt_max_media_bytes:
                return _Served(_answer("too_large", plan))
            return _Served(None, route)
        if plan.kind == "transcript":
            if size > settings.knowledge_upload_max_bytes:
                return _Served(_answer("too_large", plan))
            return _Served(None)
        url = extractors.endpoint_for(fmt, input.media_type)
        if not url:
            return _Served(_answer("no_extractor", plan))
        caps = await extractors.capabilities(url)
        if fmt not in caps.formats:
            return _Served(_answer("no_extractor", plan))
        if size > caps.max_bytes:
            return _Served(_answer("too_large", plan))
    except extractors.FormatUnavailable:
        return _Served(_answer("no_extractor", plan))
    except extractors.ExtractorUnavailable:
        return _Served(_answer("extractor_unavailable", plan))
    return _Served(None)


async def _full(plan: Plan, held: dict[str, Any] | None) -> bool:
    """Whether a new copy would pass the source's `max_documents`. An audio or video
    file's copy is written only once its transcription ends, so the source's media items
    whose jobs are still open count as copies too, but for this address's, which the put
    replaces, so a put queues no transcription whose copy would find the source full. A
    job that writes over a copy counts twice until it ends: the source reads full early
    rather than late."""
    if held is not None:
        return False
    turn, copy = plan.turn, plan.copy
    src, probe_uri = turn.src, turns.probe_uri(turn)
    if copy.uri == probe_uri:
        return False
    cap = turn.config.max_documents
    with sequential_reads():  # a replica behind the turn's own writes would say room
        found = await store.count_assigned_copies(
            src.org, copy.home, src.source_id, besides=probe_uri
        )
        if plan.kind == "media" and found < cap:
            found += await ingest_jobs.open_media_items(
                src.org, copy.home, src.source_id, besides=_job_uri(plan)
            )
    return found >= cap


def _job_uri(plan: Plan) -> str:
    return media.job_uri(plan.turn.src.source_id, plan.copy.uri)


async def _transcription_settled(
    plan: Plan, input: KnowledgeSourceWorkerPutInput, route: MediaCapabilities, now: datetime
) -> Answer | None:
    """For an audio or video original, the answer its latest media job of the same bytes
    gives without an upload: `queued` while it is open; `extraction_failed` with its code
    when it ended failed or cancelled and is not submitted again at `now` under the bounds
    of `route` and this deployment (`media.resubmits`, as a full listing reads it: a code
    that fails for good never, a bound once it rose, any other a day after). None for no
    such job."""
    src, copy = plan.turn.src, plan.copy
    latest = await ingest_jobs.latest_for_uri(src.org, copy.home, _job_uri(plan))
    if latest is None or latest["sha256"] != input.content_sha256:
        return None
    if latest["state"] in OPEN_STATES:
        return _answer("queued", plan, source_uri=copy.uri)
    if latest["state"] not in ("failed", "cancelled"):
        return None
    if media.resubmits(
        latest,
        full=True,
        now=to_naive_utc(now),
        max_seconds=media.effective_max_seconds(settings.knowledge_stt_max_media_seconds, route),
        max_bytes=settings.knowledge_stt_max_media_bytes,
    ):
        return None
    return _answer("extraction_failed", plan, reason=str(latest["error_code"] or "failed"))


async def probe(
    turn: turns.Turn,
    input: KnowledgeSourceWorkerPutInput,
    checked: turns.Upload,
    declared: write_labels.Declared,
    now: datetime,
) -> Answer:
    """Whether the original's bytes are needed: an answer that no upload changes
    (`_plan`'s, a copy read from the same bytes, what this deployment cannot read, a
    transcription settled for them, `over_cap`), else `upload_required`, once the copy's
    label is computed from `declared` (`upload_label`), so a declaration the put refuses
    is refused before the bytes are sent."""
    plan = await _plan(turn, input, checked, now)
    if isinstance(plan, Answer):
        return plan
    # An original's list is counted once, by its probe, which the put that sends the
    # bytes follows; and before the mirror's scope, which drops the request's metrics.
    turns.note_stale(plan.turn, plan.copy.access, now)
    async with turns.mirror_scope(plan.turn.src, plan.copy.home):
        held = await turns.held_copy(plan.turn.src.org, plan.copy)
        if (found := await _refresh(plan, input, held, declared, now)) is not None:
            return found
        served = await _unserved(plan, input)
        if served.refused is not None:
            return served.refused
        if served.route is not None:
            settled = await _transcription_settled(plan, input, served.route, now)
            if settled is not None:
                return settled
        if await _full(plan, held):
            return _answer("over_cap", plan)
        await turns.upload_label(plan.turn.src.org, plan.copy.home, declared)
        return _answer("upload_required", plan)


async def put_original(
    turn: turns.Turn,
    input: KnowledgeSourceWorkerPutInput,
    checked: turns.Upload,
    declared: write_labels.Declared,
    now: datetime,
) -> Answer:
    """The original the claim upload `upload_id` holds put as the source's copy:
    `upload_required` for an upload that is missing, expired or not a claim upload of
    the namespace, `object_mismatch` for one whose size or SHA-256 is not the put's (it
    expires unused), then as `probe` answers, and last the copy written: a document
    extracted (`_extract_document`), an audio or video file queued (`_queue_media`), a
    transcript converted."""
    plan = await _plan(turn, input, checked, now)
    if isinstance(plan, Answer):
        return plan
    src, copy = plan.turn.src, plan.copy
    upload = await ingest.find_upload(src.org, copy.home, input.upload_id, actor=SYNC_WORKER_ACTOR)
    if upload is None:
        return _answer("upload_required", plan)
    if upload["sha256"] != input.content_sha256 or int(upload["size"]) != input.size_bytes:
        return _answer("object_mismatch", plan)
    if upload["format"] != plan.fmt:
        raise ValidationError("filename, media_type: not the upload's format", field="filename")
    async with turns.mirror_scope(src, copy.home):
        held = await turns.held_copy(src.org, copy)
        if (found := await _refresh(plan, input, held, declared, now)) is not None:
            return found
        if (refused := (await _unserved(plan, input)).refused) is not None:
            return refused
        if await _full(plan, held):
            return _answer("over_cap", plan)
        if plan.kind == "media":
            return await _queue_media(plan, input, upload, declared)
        if plan.kind == "transcript":
            return await _put_transcript_file(plan, input, upload, declared, now)
        return await _extract_document(plan, input, upload, declared, now)


async def _extract_document(
    plan: Plan,
    input: KnowledgeSourceWorkerPutInput,
    upload: dict[str, Any],
    declared: write_labels.Declared,
    now: datetime,
) -> Answer:
    """The document's text, extracted in the put from the stored upload as a sync reads
    a file, written as the copy with the file as its original and the passages it hid:
    `no_extractor`, `extractor_unavailable`, `extraction_failed` with the extractor's
    code, `too_large` past the text a copy may hold."""
    note_budget_shape("original")
    src, copy = plan.turn.src, plan.copy
    stored = await _stored(plan, upload)
    if isinstance(stored, Answer):
        return stored
    # The extractor reads the format from the name: a deployment that keeps names out of
    # its diagnostics sends one that names the format alone.
    name = f"source.{plan.fmt}" if codes_only() else input.filename
    async with blobs.stream(src.org, copy.home, upload["sha256"], stored=stored) as parts:
        try:
            artifact = await extractors.extract(
                parts,
                size=stored.size,
                name=name,
                media_type=input.media_type,
                declared_format=plan.fmt,
            )
        except extractors.FormatUnavailable:
            return _answer("no_extractor", plan)
        except extractors.ExtractorUnavailable:
            return _answer("extractor_unavailable", plan)
        except extractors.ExtractionFailed as e:
            log.info(
                "knowledge.source.worker.put: extraction failed: source_id=%s code=%s",
                src.source_id,
                e.code,
            )
            return _answer("extraction_failed", plan, reason=e.code)
    rendered = convert.artifact_markdown(artifact)
    if len(rendered.content.encode("utf-8")) > MAX_LIVE_TEXT_BYTES:
        return _answer("too_large", plan)
    address = assigned_uri(src.source_id, input.document_id)
    if (kept := await _keep_out(plan, address, rendered.content)).held:
        return _answer("unchanged", plan, source_uri=copy.uri)
    hidden = hidden_text.HiddenMarks(rendered.spans, artifact.attrs.get("hidden_checked") is True)
    # How much of the file the text holds, as a sync's extracted copy records it, so a
    # partial extraction is never read as the whole file.
    metadata = {**copy.metadata, "extraction_coverage": convert.coverage_of(artifact)}
    status = await turns.write_copy(
        await turns.turn_writer(plan.turn, declared, now),
        copy._replace(text=rendered.content, metadata=metadata),
        quoting=(address, kept.erased),
        hidden=hidden,
        stored_original=(
            upload["sha256"],
            int(upload["size"]),
            str(upload["content_type"] or input.media_type),
            input.filename,
        ),
    )
    return _written(plan, status)


async def _stored(plan: Plan, upload: dict[str, Any]) -> blobs.Stored | Answer:
    """Where the claim upload's bytes are stored, located where the upload just wrote them,
    maybe on another replica; `upload_required` once they are gone."""
    with own_write_reads():
        stored = await blobs.locate(plan.turn.src.org, plan.copy.home, upload["sha256"])
    return _answer("upload_required", plan) if stored is None else stored


async def _keep_out(plan: Plan, address: str, text: str) -> turns.KeepOut:
    """A person erasure's keep-out read for this version under the copy's title, its
    document at the namespace address `address` (`turns.keep_out`, which retires a copy it
    holds): a put whose version it holds answers `unchanged` and its document leaves the
    turn's record, as a text put's does."""
    turn, copy = plan.turn, plan.copy
    kept = await turns.keep_out(turn, address, copy.uri, copy.title, text)
    if kept.held:
        await turns.admitted(turn, copy.uri)
    return kept


async def _queue_media(
    plan: Plan,
    input: KnowledgeSourceWorkerPutInput,
    upload: dict[str, Any],
    declared: write_labels.Declared,
) -> Answer:
    """The audio or video file queued for transcription as a source media job of kind
    `table` where the copy lives (`media_sources.submit`), holding the upload, the copy
    the put resolved and its label, computed now from `declared` as a text put's copy is
    (`upload_label`, which refuses what it refuses): `queued`, or `no_extractor` when the
    fleet gate refuses the submit (`_unserved` read the route). An open job of the same
    bytes is the file's already, and reads no label; once the new job is queued, one of
    other bytes is asked to stop, so the newest bytes are the ones transcribed and a
    refused submit leaves the older one running. The submit and the stop run under the
    turn proved again (`commit_guard`), as the copy's writes do."""
    src, copy = plan.turn.src, plan.copy
    jobs = await ingest_jobs.open_at(src.org, copy.home, [_job_uri(plan)])
    if any(job["sha256"] == upload["sha256"] for job in jobs):
        return _answer("queued", plan, source_uri=copy.uri)
    label = await turns.upload_label(src.org, copy.home, declared)
    ref = MediaSourceRef(
        kind=media_sources.TABLE,
        source_id=src.source_id,
        item_id=input.document_id,
        file_id=str(upload["upload_id"]),
        revision=input.revision,
        size_bytes=int(upload["size"]),
        address=copy.uri,
    )
    worker = media_sources.WorkerCopy(
        upload_id=str(upload["upload_id"]),
        sha256=str(upload["sha256"]),
        title=copy.title,
        tags=copy.tags,
        metadata=copy.metadata,
        transcription=plan.options.to_json(),
        access_json=access_list.to_json(copy.access) if copy.access is not None else "",
        label=label,
    )
    async with turns.commit_guard(plan.turn):
        job_id = await media_sources.submit(
            src, ref, fmt=plan.fmt, media_type=input.media_type, worker=worker
        )
        if job_id is None:
            return _answer("no_extractor", plan)
        await turns.cancel_jobs(src.org, copy.home, jobs)
    return _answer("queued", plan, source_uri=copy.uri)


async def put_transcript(
    turn: turns.Turn,
    input: KnowledgeSourceWorkerPutInput,
    checked: turns.Upload,
    declared: write_labels.Declared,
    now: datetime,
) -> Answer:
    """A transcript in Loom's JSON form (`payload`) written as the source's copy, its
    speakers' names and emails tying their turns to its participants: invalid input for
    a payload the form refuses (the message names a path, never a value), `too_large`,
    `unchanged` for an address the exclusion list names, `access_missing`, then as
    `write_copy` answers."""
    placed = await _placed(turn, input, checked, now, fmt="", ingested_format="transcript")
    if isinstance(placed, Answer):
        return placed
    turn, copy = placed
    inflated = turns.upload_text(input)
    if inflated is None:
        return Answer(status="too_large")
    text, _size = inflated
    turns.note_stale(turn, copy.access, now)
    converted, title = await _converted(text.encode("utf-8"), "transcript.json", "", "payload")
    plan = Plan(turn, copy._replace(title=copy.title or title), "transcript")
    async with turns.mirror_scope(turn.src, copy.home):
        return await _write_converted(plan, input, converted, declared, now)


async def _put_transcript_file(
    plan: Plan,
    input: KnowledgeSourceWorkerPutInput,
    upload: dict[str, Any],
    declared: write_labels.Declared,
    now: datetime,
) -> Answer:
    """A transcript file's original (WebVTT, or Loom's JSON form), read whole from the
    stored upload (`_read_transcript`) and written as a transcript put writes one, titled
    by the file when the put names no title."""
    read = await _read_transcript(plan, input, upload)
    if isinstance(read, Answer):
        return read
    converted, title = read
    plan = plan._replace(copy=plan.copy._replace(title=plan.copy.title or title))
    return await _write_converted(plan, input, converted, declared, now)


async def _read_transcript(
    plan: Plan, input: KnowledgeSourceWorkerPutInput, upload: dict[str, Any]
) -> tuple[transcript_upload.Converted, str] | Answer:
    """The transcript file's text, turn map and title, its bytes (no more than `_unserved`
    lets through) read whole and converted while the claim pool holds them as it holds a
    claim upload of their size (`admission.holding`), so puts reading at once are bounded
    as the uploads are: `upload_required` once the bytes are gone."""
    stored = await _stored(plan, upload)
    if isinstance(stored, Answer):
        return stored
    held = admission.UPLOAD_PEAK_FACTOR * stored.size
    with admission.holding(admission.CLAIM_UPLOAD_BYTES, held):
        with own_write_reads():
            data = await blobs.read(
                plan.turn.src.org, plan.copy.home, upload["sha256"], stored=stored
            )
        if data is None:
            return _answer("upload_required", plan)
        return await _converted(data, input.filename, input.media_type, "original")


async def _converted(
    data: bytes, name: str, media_type: str, field: str
) -> tuple[transcript_upload.Converted, str]:
    """A transcript's text and turn map, and the title it gives (`transcript_upload.convert`),
    converted off the event loop: a recording of hours is many turns. Invalid input names
    `field` and the path the form refuses, never a value."""
    convert = functools.partial(
        transcript_upload.convert,
        data,
        name=name,
        media_type=media_type,
        threshold=settings.knowledge_transcript_low_confidence,
    )
    try:
        return await asyncio.to_thread(convert)
    except transcript_upload.TranscriptInvalid as e:
        raise ValidationError(f"{field}: {e}", field=field) from None


async def _write_converted(
    plan: Plan,
    input: KnowledgeSourceWorkerPutInput,
    converted: transcript_upload.Converted,
    declared: write_labels.Declared,
    now: datetime,
) -> Answer:
    """A converted transcript written as the copy: after the speaker suppression and the
    attribution opt-out (`discussion_writes.suppressed_for_write`; a rule that cannot be
    read answers 503 and the worker sends the document again later), with its turn map
    and no original."""
    note_budget_shape("transcript")
    turn, copy = plan.turn, plan.copy
    if len(converted.text.encode("utf-8")) > MAX_LIVE_TEXT_BYTES:
        return _answer("too_large", plan)
    meta = ItemMeta(
        item_id=input.document_id,
        address=copy.uri,
        item_type="meeting_transcript",
        item_time=converted.turn_map.item_time,
        title=copy.title,
        starts_at=converted.turn_map.item_time,
    )
    item = DiscussionItem(meta, copy.title, converted.text, converted.turn_map, {})
    try:
        suppressed = await discussion_writes.suppressed_for_write(turn.src, item)
    except _RULES_UNREAD_ERRORS as e:
        raise BackendUnavailableError(RULES_UNREAD) from e
    written = suppressed.result.item
    address = assigned_uri(turn.src.source_id, input.document_id)
    if (kept := await _keep_out(plan, address, written.text)).held:
        return _answer("unchanged", plan, source_uri=copy.uri)
    status = await turns.write_copy(
        await turns.turn_writer(turn, declared, now),
        copy._replace(text=written.text),
        quoting=(address, kept.erased),
        turn_map=written.turn_map,
    )
    if status == "stored":
        await discussion_writes.after_written(turn.src, copy.uri, suppressed)
    return _written(plan, status)


__all__ = [
    "RULES_UNREAD",
    "Plan",
    "original_home",
    "probe",
    "put",
    "put_original",
    "put_transcript",
]
