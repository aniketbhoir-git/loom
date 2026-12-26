"""A `recording` source with `summaries` on: the store's summary of each meeting is copied
beside its transcript as a derived, machine-authored document, is never mined, and retires
with its transcript; a meeting the summary listing names with no cloud recording is read
from its meeting transcript first. Over the in-memory registry and documents of
test_knowledge_source_sync and the meeting stores of test_knowledge_source_recordings and
tests/fixtures/recording_store.py. Every summary here is invented."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from server.clients import recording
from server.core.datetimes import parse_iso_aware
from server.core.errors import SecretRefusedError, ValidationError
from server.core.secrets_at_rest import seal
from server.erasure.app import speaker_entries
from server.erasure.domain import scopes
from server.erasure.domain import speaker_match as sm
from server.knowledge.app import link_targets, recording_summaries, source_sync, writes
from server.knowledge.domain import access_list, media, recording_copies, speaker_text
from server.knowledge.domain.recording_copies import summary_address, transcript_address
from server.knowledge.domain.recording_scope import walk_order
from server.knowledge.domain.sources import SYNC_WORKER_ACTOR, KnowledgeSource
from server.knowledge.store import sources as source_store
from server.memory.app.provenance import acting_as
from server.memory.domain.provenance import pipeline_actor_var
from server.settings import settings
from tests.fixtures.built_from_writes import BuiltFromWrites, plan
from tests.fixtures.recording_store import SCOPES, RecordingStore
from tests.unit import clickhouse_local
from tests.unit.test_knowledge_source_recordings import (  # noqa: F401
    MEETING,
    PARTICIPANTS_SCOPE,
    ZOOM_KEY,
    ZOOM_SCOPES,
    _ago,
    _source,
    _Stores,
    _zoom_recording,
    stores,
)
from tests.unit.test_knowledge_source_sync import (  # noqa: F401
    NS,
    ORG,
    _detail,
    _World,
    world,
)

SUMMARY_SCOPE = "meeting:read:summary:admin"
MEETING_TRANSCRIPT_SCOPE = "cloud_recording:read:meeting_transcript:admin"
TRANSCRIPT = "https://api.zoom.us/v2/meetings/rec1/recordings"
SUMMARY = "https://api.zoom.us/v2/meetings/rec1/meeting_summary"
MARKDOWN = (
    "## Decisions\n\nThe index rebuild goes before the migration.\n\n"
    "## Next steps\n\nThe team drafts the rollout plan."
)
CHANGED = "2026-11-03T15:30:00Z"
# The write funnel's handler, as each test's world finds it before replacing it.
_HANDLE_UPSERT = writes.handle_knowledge_upsert


def _summarised(stores: _Stores, **config: Any) -> KnowledgeSource:  # noqa: F811
    stores.scopes["zoom.us"] = f"{ZOOM_SCOPES} {SUMMARY_SCOPE}"
    src = _source("zoom", [MEETING], ZOOM_KEY)
    src.config.update({"summaries": True, **config})
    return src


def _summary(markdown: str = MARKDOWN, changed: str = CHANGED) -> dict[str, Any]:
    return {"summary_content": markdown, "summary_last_modified_time": changed}


def _asked(stores: _Stores, last: str) -> list[str]:  # noqa: F811
    return [r.url.path for r in stores.requests if r.url.path.endswith(f"/{last}")]


def _one_meeting(stores: _Stores, started: str) -> None:  # noqa: F811
    stores.instances = [{"uuid": "rec1", "start_time": started}]
    stores.recordings = {"rec1": {**_zoom_recording(), "topic": "Index review"}}
    stores.summaries = {"rec1": _summary()}


# the addresses


@pytest.mark.parametrize(
    ("transcript", "summary"),
    [
        (TRANSCRIPT, SUMMARY),
        (f"{TRANSCRIPT}#acme-mirror", f"{SUMMARY}#acme-mirror"),
        (
            "https://api.zoom.us/v2/meetings/%252Fab%252F%252Fc%253D%253D/recordings",
            "https://api.zoom.us/v2/meetings/%252Fab%252F%252Fc%253D%253D/meeting_summary",
        ),
    ],
)
def test_a_summary_s_address_and_its_transcript_s_map_to_each_other(
    transcript: str, summary: str
) -> None:
    assert summary_address(transcript) == summary
    assert transcript_address(summary) == transcript
    assert summary_address(summary) is None and transcript_address(transcript) is None
    assert summary_address("https://api.zoom.us/v2/meetings/rec1") is None


def test_a_long_summary_is_cut_at_a_paragraph_and_its_revision_is_to_the_second() -> None:
    first = "a" * (recording_copies.SUMMARY_CHARS - 10)
    assert recording_copies.clean(f"  {first}\n\n{'b' * 50} ") == first
    assert len(recording_copies.clean("c" * (recording_copies.SUMMARY_CHARS + 5))) == (
        recording_copies.SUMMARY_CHARS
    )
    at = parse_iso_aware("2026-11-03T15:30:00.250Z")
    assert at is not None
    assert recording_copies.summary_revision(at) == "2026-11-03T15:30:00+00:00"


# the copy


def test_a_summary_is_written_beside_its_transcript_as_a_derived_machine_copy(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
) -> None:
    world.sources = [_summarised(stores)]
    started = _ago(5)
    _one_meeting(stores, started)
    asyncio.run(source_sync.run_sync())
    assert [i.source_uri for i, _ in world.upserts] == [TRANSCRIPT, SUMMARY]
    inp = world.upserts[1][0]
    assert inp.content == MARKDOWN
    assert inp.source_class == "derived"
    assert [(d.source_uri, d.revision) for d in inp.derived_from] == [(TRANSCRIPT, 1)]
    assert world.docs[SUMMARY]["author_kind"] == "bot"
    assert world.docs[TRANSCRIPT]["author_kind"] == ""
    assert inp.metadata["ingested_format"] == "meeting_summary"
    assert inp.metadata["source_transcript_uri"] == TRANSCRIPT
    assert inp.metadata["source_meeting_id"] == MEETING
    assert inp.metadata["source_revision"] == "2026-11-03T15:30:00+00:00"
    assert inp.metadata["source_transcript_revision"] == "1"
    assert inp.title == f"Summary: Index review · {started[:10]} {started[11:16]} UTC"
    assert "source:calls" in inp.tags
    detail = _detail(world, "calls")
    assert (detail["summaries_written"], detail["summary_gone"], detail["summary_withheld"]) == (
        1,
        0,
        0,
    )
    # An unchanged meeting asks for its summary again on no later turn, full or not.
    stores.requests.clear()
    world.upserts.clear()
    asyncio.run(source_sync.run_sync())
    asyncio.run(source_sync.run_sync(full=True))
    assert world.upserts == [] and _asked(stores, "meeting_summary") == []


def test_the_write_funnel_stores_the_summary_derived_and_machine_authored(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The summary's write as the sync sends it, through the write funnel's own handler
    over documents in memory: the stored row is the sync worker's, of class `derived`
    (the sync's own class is `imported`) and author kind `bot`, and its `derived_from`
    names the transcript at the revision it was read after."""
    world.sources = [_summarised(stores)]
    _one_meeting(stores, _ago(5))
    calls: list[tuple[Any, Any, dict[str, Any], str]] = []
    fake = writes.handle_knowledge_upsert

    async def recorded(inp: Any, permissions: Any = access_list.UNREAD, **kw: Any) -> Any:
        calls.append((inp, permissions, kw, pipeline_actor_var.get()))
        return await fake(inp, permissions, **kw)

    monkeypatch.setattr(writes, "handle_knowledge_upsert", recorded)
    asyncio.run(source_sync.run_sync())
    inp, permissions, kw, actor = calls[1]
    assert inp.source_uri == SUMMARY
    funnel = BuiltFromWrites(monkeypatch)
    linked: list[tuple[str, int | None]] = []

    async def resolve(org: str, ns: str, uri: str, *, derived_from: Any, **_: Any) -> Any:
        linked.extend((d.source_uri, d.revision) for d in derived_from or ())
        return plan(derived_from)

    async def ready(_: int) -> bool:
        return True

    monkeypatch.setattr(link_targets, "resolve", resolve)
    monkeypatch.setattr(writes, "fleet_at_cached", ready)
    with acting_as(actor):
        asyncio.run(_HANDLE_UPSERT(inp, permissions=permissions, **kw))
    row = funnel.documents[SUMMARY]
    assert (row.actor, row.source_class, row.author_kind) == (SYNC_WORKER_ACTOR, "derived", "bot")
    assert linked == [(TRANSCRIPT, 1)]


def test_the_summary_is_never_mined_and_the_transcript_is(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
) -> None:
    world.sources = [_summarised(stores)]
    _one_meeting(stores, _ago(5))
    asyncio.run(source_sync.run_sync())
    assert [uri for uri, *_ in world.mined] == [TRANSCRIPT]


def test_without_summaries_no_summary_is_asked_for(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
) -> None:
    src = _summarised(stores)
    src.config.pop("summaries")
    world.sources = [src]
    _one_meeting(stores, _ago(5))
    asyncio.run(source_sync.run_sync())
    asyncio.run(source_sync.run_sync(full=True))
    assert list(world.docs) == [TRANSCRIPT]
    assert _asked(stores, "meeting_summary") == []


def test_a_summary_the_store_does_not_have_is_counted_gone_and_a_stored_one_stays(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
) -> None:
    world.sources = [_summarised(stores)]
    started = _ago(5)
    _one_meeting(stores, started)
    stores.summaries = {}
    asyncio.run(source_sync.run_sync())
    assert list(world.docs) == [TRANSCRIPT]
    assert _detail(world, "calls")["summary_gone"] == 1
    # Written once the store has it, on the next full turn, titled by the stored map's
    # topic as a summary written with its transcript is.
    stores.summaries = {"rec1": _summary()}
    asyncio.run(source_sync.run_sync(full=True))
    assert sorted(world.docs) == [SUMMARY, TRANSCRIPT]
    assert (
        world.upserts[-1][0].title == f"Summary: Index review · {started[:10]} {started[11:16]} UTC"
    )
    # A changed transcript asks again; the store's 404 keeps the stored summary.
    stores.summaries = {}
    stores.recordings["rec1"]["recording_files"][1]["recording_end"] = _ago(1)
    world.docs[TRANSCRIPT]["metadata"]["source_revision"] = "an older revision"
    asyncio.run(source_sync.run_sync(full=True))
    assert _detail(world, "calls")["summary_gone"] == 1
    assert world.docs[SUMMARY]["content"] == MARKDOWN


def test_a_rate_limited_summary_read_fails_the_turn_and_keeps_the_transcript(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world.sources = [_summarised(stores)]
    _one_meeting(stores, _ago(5))

    async def limited(token: str, uuid: str) -> None:
        raise recording.RateLimited("meeting summary", status=429)

    monkeypatch.setattr(recording, "summary", limited)
    asyncio.run(source_sync.run_sync())
    assert list(world.docs) == [TRANSCRIPT]
    assert _detail(world, "calls")["status"] == "rate_limited"


@pytest.mark.skipif(clickhouse_local.CLICKHOUSE is None, reason="clickhouse binary not installed")
def test_the_orphan_listing_names_the_summaries_whose_transcript_holds_no_live_copy(
    tmp_path: Path,
) -> None:
    """On clickhouse-local: a summary whose transcript address holds no live copy of the
    source is listed, one beside a live transcript is not, nor is another source's."""
    meetings = "https://api.zoom.us/v2/meetings"

    def copy(name: str, last: str, tag: str = "source:calls", **more: Any) -> dict[str, Any]:
        metadata: dict[str, str] = {"ingested_format": "transcript"}
        if last == "meeting_summary":
            metadata = {
                "ingested_format": "meeting_summary",
                "source_transcript_uri": f"{meetings}/{name}/recordings",
            }
        return {
            "org": ORG,
            "namespace": NS,
            "source_uri": f"{meetings}/{name}/{last}",
            "content": "x",
            "tags": [tag],
            "metadata": json.dumps(metadata),
            "version": 1,
            "actor": SYNC_WORKER_ACTOR,
            **more,
        }

    rows = [
        copy("live", "recordings"),
        copy("live", "meeting_summary"),
        copy("gone", "meeting_summary"),
        copy("superseded", "recordings", superseded_at=datetime(2026, 12, 1, 10, tzinfo=UTC)),
        copy("superseded", "meeting_summary"),
        copy("theirs", "recordings", tag="source:other"),
        copy("theirs", "meeting_summary"),
        copy("elsewhere", "meeting_summary", tag="source:other"),
    ]

    async def scenario() -> list[str]:
        ch = clickhouse_local.KeptCH(tmp_path, clickhouse_local.ddl("documents"))
        await ch.insert("loom.documents", rows)
        return await source_store.summary_orphans(
            ORG,
            NS,
            "source:calls",
            limit=10,
            ch=ch,  # type: ignore[arg-type]
        )

    assert asyncio.run(scenario()) == [
        f"{meetings}/gone/meeting_summary",
        f"{meetings}/superseded/meeting_summary",
        f"{meetings}/theirs/meeting_summary",
    ]


@pytest.mark.skipif(clickhouse_local.CLICKHOUSE is None, reason="clickhouse binary not installed")
def test_the_moved_listing_names_the_summaries_built_from_another_transcript_revision(
    tmp_path: Path,
) -> None:
    """On clickhouse-local: a summary built from an earlier revision of its live transcript
    is listed with that transcript's revision, the latest rewrite first; one built from
    the live revision is not, nor one whose transcript is gone or is another source's."""
    meetings = "https://api.zoom.us/v2/meetings"

    def copy(name: str, revision: int, *, built: int = 0, **more: Any) -> dict[str, Any]:
        metadata: dict[str, str] = {"ingested_format": "transcript"}
        last = "recordings"
        if built:
            last = "meeting_summary"
            metadata = {
                "ingested_format": "meeting_summary",
                "source_transcript_uri": f"{meetings}/{name}/recordings",
                "source_transcript_revision": str(built),
            }
        return {
            "org": ORG,
            "namespace": NS,
            "source_uri": f"{meetings}/{name}/{last}",
            "content": "x",
            "tags": ["source:calls"],
            "metadata": json.dumps(metadata),
            "version": revision,
            "revision": revision,
            "actor": SYNC_WORKER_ACTOR,
            **more,
        }

    early, late = datetime(2026, 12, 1, 10, tzinfo=UTC), datetime(2026, 12, 2, 10, tzinfo=UTC)
    rows = [
        copy("current", 2),
        copy("current", 1, built=2),
        copy("older", 3, ingested_at=early),
        copy("older", 1, built=2),
        copy("newer", 2, ingested_at=late),
        copy("newer", 1, built=1),
        copy("gone", 1, built=1),
        copy("theirs", 2, tags=["source:other"]),
        copy("theirs", 1, built=1),
    ]

    async def scenario() -> tuple[list[dict[str, str]], ...]:
        ch = clickhouse_local.KeptCH(tmp_path, clickhouse_local.ddl("documents"))
        await ch.insert("loom.documents", rows)

        async def page(after: tuple[datetime, str] | None, limit: int) -> list[dict[str, str]]:
            return await source_store.summaries_moved(
                ORG,
                NS,
                "source:calls",
                after=after,
                limit=limit,
                ch=ch,  # type: ignore[arg-type]
            )

        whole = await page(None, 10)
        first = await page(None, 1)
        at = parse_iso_aware(first[0]["ingested_at"])
        assert at is not None
        return whole, first, await page((at, first[0]["source_uri"]), 1)

    whole, first, second = asyncio.run(scenario())
    assert whole == [
        {
            "source_uri": f"{meetings}/{name}/meeting_summary",
            "transcript_uri": f"{meetings}/{name}/recordings",
            "revision": revision,
            "ingested_at": f"{at:%Y-%m-%dT%H:%M:%S}.000Z",
        }
        for name, revision, at in (("newer", "2", late), ("older", "3", early))
    ]
    # A page past the last row of the one before goes on from it.
    assert (first, second) == ([whole[0]], [whole[1]])


def _orphan_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The orphan listings the source sends, by tag."""
    sweeps: list[str] = []
    orphans = source_sync.store.summary_orphans

    async def counted(org: str, ns: str, tag: str, *, limit: int) -> list[str]:
        sweeps.append(tag)
        return await orphans(org, ns, tag, limit=limit)

    monkeypatch.setattr(source_sync.store, "summary_orphans", counted)
    return sweeps


def test_a_summary_whose_transcript_a_person_deleted_retires_at_the_sweep_after(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn that does not read every copy looks for orphaned summaries at most once
    every SWEEP_EVERY_S: the first turn's look, over every copy it read, sends no
    statement, the next one inside the interval none either, and one after it retires the
    summary."""
    world.sources = [_summarised(stores)]
    _one_meeting(stores, _ago(5))
    sweeps = _orphan_reads(monkeypatch)
    asyncio.run(source_sync.run_sync())
    assert sorted(world.docs) == [SUMMARY, TRANSCRIPT]
    del world.docs[TRANSCRIPT]  # a person's knowledge.delete
    stores.instances = []
    asyncio.run(source_sync.run_sync())
    assert sweeps == [] and list(world.docs) == [SUMMARY]
    monkeypatch.setattr(recording_summaries, "SWEEP_EVERY_S", 0)
    result = asyncio.run(source_sync.run_sync())
    assert sweeps == ["source:calls"] and list(world.docs) == []
    assert result.removed == 1


def test_a_source_with_summaries_off_retires_an_orphan_on_a_full_turn_alone(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With summaries off, only a turn that read every copy looks for orphans, among the
    copies it read: it sends no statement for them."""
    src = _summarised(stores)
    world.sources = [src]
    _one_meeting(stores, _ago(5))
    asyncio.run(source_sync.run_sync())
    sweeps = _orphan_reads(monkeypatch)
    monkeypatch.setattr(recording_summaries, "SWEEP_EVERY_S", 0)
    src.config.pop("summaries")
    del world.docs[TRANSCRIPT]  # a person's knowledge.delete
    stores.instances = []
    asyncio.run(source_sync.run_sync())
    assert list(world.docs) == [SUMMARY]
    asyncio.run(source_sync.run_sync(full=True))
    assert sweeps == [] and list(world.docs) == []


def test_a_new_summary_waits_for_room_under_the_source_s_bound(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "knowledge_source_max_documents", 1)
    world.sources = [_summarised(stores)]
    _one_meeting(stores, _ago(5))
    asyncio.run(source_sync.run_sync())
    assert list(world.docs) == [TRANSCRIPT] and _asked(stores, "meeting_summary") == []
    assert _detail(world, "calls")["error"].startswith("too_many_documents: 1 new files past 1")
    monkeypatch.setattr(settings, "knowledge_source_max_documents", 2)
    asyncio.run(source_sync.run_sync(full=True))
    assert sorted(world.docs) == [SUMMARY, TRANSCRIPT]


def test_a_new_summary_waits_while_the_org_holds_its_documents_limit(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A summary new to the source is held back unfetched once the org holds its limit,
    counted with the files the limit holds, as a new transcript is."""
    world.sources = [_summarised(stores)]
    _one_meeting(stores, _ago(5))
    stores.summaries = {}
    asyncio.run(source_sync.run_sync())
    stores.summaries = {"rec1": _summary()}

    async def full(org: str, unit: str, **_: Any) -> int:
        return 0

    monkeypatch.setattr(source_sync.org_quota, "room", full)
    stores.requests.clear()
    asyncio.run(source_sync.run_sync(full=True))
    assert list(world.docs) == [TRANSCRIPT] and _asked(stores, "meeting_summary") == []
    assert "quota_exceeded: 1 new files" in _detail(world, "calls")["error"]


def _two_meetings(stores: _Stores) -> None:  # noqa: F811
    stores.instances = [
        {"uuid": "rec1", "start_time": _ago(5)},
        {"uuid": "rec2", "start_time": _ago(6)},
    ]
    stores.recordings = {
        u: {**_zoom_recording(), "topic": "Index review"} for u in ("rec1", "rec2")
    }


def test_a_stored_meeting_s_summary_is_read_within_the_pass_bound(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Judging a stored transcript's summary costs one document of the pass bound: with
    one left, a full turn reads one summary and is cut, and the next reads the other."""
    world.sources = [_summarised(stores)]
    _two_meetings(stores)
    stores.summaries = {}
    asyncio.run(source_sync.run_sync())
    assert _detail(world, "calls")["summary_gone"] == 2
    stores.summaries = {u: _summary() for u in ("rec1", "rec2")}
    monkeypatch.setattr(settings, "knowledge_source_sync_documents_per_turn", 1)
    stores.requests.clear()
    asyncio.run(source_sync.run_sync(full=True))
    assert len(_asked(stores, "meeting_summary")) == 1
    detail = _detail(world, "calls")
    assert detail["summaries_written"] == 1 and "pass bound reached" in detail["error"]
    asyncio.run(source_sync.run_sync(full=True))
    summaries = [
        summary_address(f"https://api.zoom.us/v2/meetings/{u}/recordings") for u in ("rec1", "rec2")
    ]
    assert all(s in world.docs for s in summaries)
    assert len(_asked(stores, "meeting_summary")) == 2


def test_a_full_listing_cut_at_the_pass_bound_goes_on_past_the_summaries_it_judged(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A meeting whose summary the store does not have is judged once a full listing: with
    a pass bound of one and two such meetings, a full turn judges one and is cut, and the
    next judges the other alone and completes. The next full listing asks for each again."""
    world.sources = [_summarised(stores)]
    _two_meetings(stores)
    stores.summaries = {}
    asyncio.run(source_sync.run_sync())
    assert _detail(world, "calls")["summary_gone"] == 2
    monkeypatch.setattr(settings, "knowledge_source_sync_documents_per_turn", 1)
    stores.requests.clear()
    asyncio.run(source_sync.run_sync(full=True))
    assert _asked(stores, "meeting_summary") == ["/v2/meetings/rec1/meeting_summary"]
    assert "pass bound reached" in _detail(world, "calls")["error"]
    stores.requests.clear()
    asyncio.run(source_sync.run_sync())  # the full listing goes on
    assert _asked(stores, "meeting_summary") == ["/v2/meetings/rec2/meeting_summary"]
    detail = _detail(world, "calls")
    assert "pass bound reached" not in detail["error"] and "full" not in detail
    stores.summaries = {"rec2": _summary()}
    stores.requests.clear()
    asyncio.run(source_sync.run_sync(full=True))
    asyncio.run(source_sync.run_sync())
    assert _asked(stores, "meeting_summary") == [
        f"/v2/meetings/{u}/meeting_summary" for u in ("rec1", "rec2")
    ]
    assert summary_address("https://api.zoom.us/v2/meetings/rec2/recordings") in world.docs


def test_a_full_listing_asks_again_for_a_summary_judged_gone_outside_a_full_listing(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
) -> None:
    """A meeting judged on an incremental turn is judged once more by the next full
    listing: the summary the store did not have when an incremental turn wrote the
    transcript is read by the next full turn once the store has it."""
    world.sources = [_summarised(stores)]
    _two_meetings(stores)
    stores.summaries = {}
    later = stores.instances.pop(0)  # rec1, listed from the second turn on
    asyncio.run(source_sync.run_sync())
    stores.instances.insert(0, later)
    stores.requests.clear()
    asyncio.run(source_sync.run_sync())  # an incremental turn writes rec1's transcript
    assert TRANSCRIPT in world.docs
    assert _asked(stores, "meeting_summary") == ["/v2/meetings/rec1/meeting_summary"]
    stores.summaries = {"rec1": _summary()}
    asyncio.run(source_sync.run_sync(full=True))
    assert SUMMARY in world.docs and _detail(world, "calls")["summaries_written"] == 1


def test_a_summary_held_past_the_source_s_bound_spends_none_of_the_pass_bound(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the source at its document bound, each stored meeting's new summary waits for
    room before any of the pass bound is spent, so a full turn with a pass bound of one
    still completes."""
    world.sources = [_summarised(stores)]
    _two_meetings(stores)
    stores.summaries = {}
    asyncio.run(source_sync.run_sync())
    stores.summaries = {u: _summary() for u in ("rec1", "rec2")}
    monkeypatch.setattr(settings, "knowledge_source_max_documents", 2)
    monkeypatch.setattr(settings, "knowledge_source_sync_documents_per_turn", 1)
    stores.requests.clear()
    asyncio.run(source_sync.run_sync(full=True))
    assert len(world.docs) == 2
    detail = _detail(world, "calls")
    assert "pass bound reached" not in detail["error"] and "full" not in detail
    assert detail["error"].startswith("too_many_documents: 2 new files past 2")
    assert _asked(stores, "meeting_summary") == []


# Fails when a summary held for room beside the transcript the pass just wrote keeps the
# pass bound it took: the next meeting's changed transcript is then cut at the bound.
def test_a_summary_held_beside_a_transcript_just_written_spends_none_of_the_pass_bound(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores.scopes["zoom.us"] = f"{ZOOM_SCOPES} {SUMMARY_SCOPE} {MEETING_TRANSCRIPT_SCOPE}"
    src = _source("zoom", [MEETING], ZOOM_KEY)
    src.config["summaries"] = True
    world.sources = [src]
    stores.instances = [{"uuid": "rec2", "start_time": _ago(6)}]
    stores.meeting_transcripts = {
        "rec2": {
            "can_download": True,
            "download_url": "https://files.zoom.us/rec/download/mt-rec2",
            "transcript_created_time": _ago(5),
        }
    }
    asyncio.run(source_sync.run_sync())
    second = "https://api.zoom.us/v2/meetings/rec2/recordings"
    assert world.docs[second]["revision"] == 1
    # rec1 is new and fills the source; rec2's cloud transcript replaces its meeting one.
    stores.instances.insert(0, {"uuid": "rec1", "start_time": _ago(5)})
    stores.recordings = {
        u: {**_zoom_recording(), "topic": "Index review"} for u in ("rec1", "rec2")
    }
    stores.summaries = {"rec1": _summary()}
    monkeypatch.setattr(settings, "knowledge_source_max_documents", 2)
    monkeypatch.setattr(settings, "knowledge_source_sync_documents_per_turn", 2)
    stores.requests.clear()
    asyncio.run(source_sync.run_sync(full=True))
    assert sorted(world.docs) == [TRANSCRIPT, second] and world.docs[second]["revision"] == 2
    assert _asked(stores, "meeting_summary") == []
    assert "pass bound reached" not in _detail(world, "calls")["error"]


def test_a_full_turn_that_reads_a_meeting_transcript_again_asks_for_its_summary_once(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
) -> None:
    src = _summarised(stores)
    stores.scopes["zoom.us"] += f" {MEETING_TRANSCRIPT_SCOPE}"
    world.sources = [src]
    started = _ago(5)
    stores.instances = [{"uuid": "rec1", "start_time": started}]
    stores.meeting_transcripts = {
        "rec1": {
            "can_download": True,
            "download_url": "https://files.zoom.us/rec/download/mt-rec1",
            "transcript_created_time": _ago(4),
        }
    }
    asyncio.run(source_sync.run_sync())
    assert world.docs[TRANSCRIPT]["metadata"]["source_revision"] == f"{started}#meeting"
    assert _detail(world, "calls")["summary_gone"] == 1
    stores.requests.clear()
    asyncio.run(source_sync.run_sync(full=True))
    assert _asked(stores, "meeting_summary") == ["/v2/meetings/rec1/meeting_summary"]
    assert _detail(world, "calls")["summary_gone"] == 1


def test_a_summary_follows_its_transcript_to_a_new_revision(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
) -> None:
    """A cloud transcript that replaces a meeting transcript is a new revision of the
    transcript: its summary, unchanged at the store, is sent again built from it, and is
    then left alone."""
    src = _summarised(stores)
    stores.scopes["zoom.us"] += f" {MEETING_TRANSCRIPT_SCOPE}"
    world.sources = [src]
    started = _ago(5)
    stores.instances = [{"uuid": "rec1", "start_time": started}]
    stores.meeting_transcripts = {
        "rec1": {
            "can_download": True,
            "download_url": "https://files.zoom.us/rec/download/mt-rec1",
            "transcript_created_time": _ago(4),
        }
    }
    stores.summaries = {"rec1": _summary()}
    asyncio.run(source_sync.run_sync())
    first = world.upserts[-1][0]
    assert [(d.source_uri, d.revision) for d in first.derived_from] == [(TRANSCRIPT, 1)]
    stores.recordings = {"rec1": {**_zoom_recording(), "topic": "Index review"}}
    world.upserts.clear()
    asyncio.run(source_sync.run_sync(full=True))
    assert [i.source_uri for i, _ in world.upserts] == [TRANSCRIPT, SUMMARY]
    assert world.docs[TRANSCRIPT]["revision"] == 2
    relinked = world.upserts[1][0]
    assert relinked.content == MARKDOWN
    assert [(d.source_uri, d.revision) for d in relinked.derived_from] == [(TRANSCRIPT, 2)]
    assert relinked.metadata["source_transcript_revision"] == "2"
    world.upserts.clear()
    stores.requests.clear()
    asyncio.run(source_sync.run_sync(full=True))
    assert world.upserts == [] and _asked(stores, "meeting_summary") == []


def test_a_summary_at_an_excluded_address_is_never_fetched(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The source's exclusion list naming a summary's address keeps it unfetched, as a
    listed item at such an address is, on every turn."""
    world.sources = [_summarised(stores)]
    _one_meeting(stores, _ago(5))
    may_write = source_sync._may_write

    async def excluded(src: KnowledgeSource, uri: str) -> bool:
        return uri != SUMMARY and await may_write(src, uri)

    monkeypatch.setattr(source_sync, "_may_write", excluded)
    asyncio.run(source_sync.run_sync())
    asyncio.run(source_sync.run_sync(full=True))
    assert list(world.docs) == [TRANSCRIPT] and _asked(stores, "meeting_summary") == []


def test_a_stored_meeting_s_summary_reads_no_participants_while_no_list_names_anyone(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
) -> None:
    """The participants of a stored meeting only matter to a speaker erasure's entry or
    the opt-out list: with neither naming anyone, its summary is read with no
    participants request."""
    src = _summarised(stores)
    stores.scopes["zoom.us"] += f" {PARTICIPANTS_SCOPE}"
    world.sources = [src]
    _one_meeting(stores, _ago(5))
    stores.summaries = {}
    asyncio.run(source_sync.run_sync())
    stores.summaries = {"rec1": _summary()}
    stores.requests.clear()
    asyncio.run(source_sync.run_sync(full=True))
    assert sorted(world.docs) == [SUMMARY, TRANSCRIPT]
    assert _asked(stores, "participants") == []


def test_a_token_without_the_summary_scope_asks_for_no_summary(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
) -> None:
    src = _summarised(stores)
    stores.scopes["zoom.us"] = ZOOM_SCOPES
    world.sources = [src]
    _one_meeting(stores, _ago(5))
    asyncio.run(source_sync.run_sync())
    asyncio.run(source_sync.run_sync(full=True))
    assert list(world.docs) == [TRANSCRIPT] and _asked(stores, "meeting_summary") == []
    assert {"feature": "summaries", "scope": SUMMARY_SCOPE} in _detail(world, "calls")[
        "missing_scopes"
    ]


# a speaker erasure


ANA_VTT = """WEBVTT

00:00:01.000 --> 00:00:04.000
Ana Lima: We keep the hash join.

00:00:05.000 --> 00:00:08.000
Ben Ode: The planner pass moves later.
"""


def _ana_erased(monkeypatch: pytest.MonkeyPatch) -> None:
    """The namespace's active entry of a speaker erasure of Ana Lima, by name and email."""
    request = {
        "namespaces": [NS],
        "identifiers": {"emails": ["ana.lima@example.com"], "speaker_names": ["Ana Lima"]},
    }
    stored = scopes.hash_speaker_scope(
        ORG,
        scopes.parse_speaker_scope(json.dumps(request)),
        preview_sha256="",
        narrowed={},
        decisions_reach="scope",
    )
    entry = sm.SuppressionEntry(
        entry_id="sx_1",
        erasure_id="er_1",
        reference="T-1",
        person=sm.HashedPerson.of_scope(ORG, scopes.parse_speaker_scope(stored)),
        retitle_later=False,
        retitled=frozenset(),
        selected={},
        kept_titles=frozenset(),
        decision_reach=(NS,),
        include_naming_decisions=False,
        state="active",
    )

    async def active(org: str, ns: str) -> tuple[sm.SuppressionEntry, ...]:
        return (entry,)

    monkeypatch.setattr(speaker_entries, "active_entries", active)


def test_a_meeting_a_speaker_erasure_names_has_no_summary_and_its_stored_one_retires(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A summary paraphrases the turns the suppression keeps out of its transcript: the
    transcript written after the erasure stores none of the person's turns, and its
    summary is withheld with no request, the stored one retired as the erasure decided."""
    world.sources = [_summarised(stores)]
    _one_meeting(stores, _ago(5))
    stores.vtt = ANA_VTT
    asyncio.run(source_sync.run_sync())
    assert sorted(world.docs) == [SUMMARY, TRANSCRIPT]
    _ana_erased(monkeypatch)
    stores.recordings["rec1"]["recording_files"][1]["recording_end"] = _ago(1)
    world.docs[TRANSCRIPT]["metadata"]["source_revision"] = "an older revision"
    stores.requests.clear()
    asyncio.run(source_sync.run_sync(full=True))
    assert list(world.docs) == [TRANSCRIPT]
    assert "Ana Lima" not in world.docs[TRANSCRIPT]["content"]
    assert _asked(stores, "meeting_summary") == []
    assert _detail(world, "calls")["summary_withheld"] == 1
    # A later full turn judges the stored transcript, which names her nowhere but holds
    # the suppression's placeholder in place of her turn: the summary stays withheld.
    asyncio.run(source_sync.run_sync(full=True))
    assert list(world.docs) == [TRANSCRIPT]
    assert _asked(stores, "meeting_summary") == []
    assert _detail(world, "calls")["summary_withheld"] == 1


def test_a_summary_whose_transcript_a_speaker_erasure_rewrote_retires_at_a_full_turn(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The erasure's rewrite of a stored transcript moves it to a revision its summary was
    not built from. A full turn judges the meeting again: the rewritten map holds the
    person no more, the participants the store gives now do, and the summary retires."""
    world.sources = [_summarised(stores)]
    stores.scopes["zoom.us"] += f" {PARTICIPANTS_SCOPE}"
    _one_meeting(stores, _ago(5))
    stores.vtt = ANA_VTT
    stores.participants["rec1"] = [
        [
            {"id": "u1", "name": "Ana Lima", "user_email": "ana.lima@example.com"},
            {"id": "u2", "name": "Ben Ode", "user_email": "ben.ode@example.com"},
        ]
    ]
    asyncio.run(source_sync.run_sync())
    assert sorted(world.docs) == [SUMMARY, TRANSCRIPT]
    # The rewrite: a new revision of the transcript whose map keeps Ben alone.
    stored = world.turn_maps[TRANSCRIPT]
    world.turn_maps[TRANSCRIPT] = replace(
        stored,
        participants=tuple(p for p in stored.participants if p.name != "Ana Lima"),
        turns=tuple(
            replace(t, speaker="", speaker_ref=-1) if t.speaker == "Ana Lima" else t
            for t in stored.turns
        ),
    )
    world.docs[TRANSCRIPT]["revision"] = 2
    _ana_erased(monkeypatch)
    stores.requests.clear()
    asyncio.run(source_sync.run_sync())
    assert sorted(world.docs) == [SUMMARY, TRANSCRIPT]  # a quiet turn reads no summary
    asyncio.run(source_sync.run_sync(full=True))
    assert list(world.docs) == [TRANSCRIPT]
    assert _asked(stores, "meeting_summary") == []
    assert _asked(stores, "participants") == ["/v2/past_meetings/rec1/participants"]
    assert _detail(world, "calls")["summary_withheld"] == 1


def _rewritten_without_ana(world: _World) -> None:  # noqa: F811
    """An erasure's rewrite of the stored transcript, at a new revision, as the erasure
    makes it (`speaker_text.remove_turns`): Ana's turns read the placeholder, and she
    leaves the participants."""
    stored = world.turn_maps[TRANSCRIPT]
    doc = world.docs[TRANSCRIPT]
    rewrite = speaker_text.remove_turns(
        doc["content"],
        stored,
        "",
        turn_ids=[t.turn_id for t in stored.turns if t.speaker == "Ana Lima"],
        participants=[i for i, p in enumerate(stored.participants) if p.name == "Ana Lima"],
        retitle_at=None,
        unfurled=None,
    )
    world.turn_maps[TRANSCRIPT] = rewrite.turn_map
    doc |= {"content": rewrite.text, "revision": 2}


def test_a_summary_whose_transcript_an_erasure_rewrote_retires_at_the_next_sweep(
    world: _World,  # noqa: F811
    stores: _Stores,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where the person spoke, the erasure's rewrite leaves its placeholder in the stored
    transcript: the next sweep, on a quiet turn, retires the summary built from the earlier
    revision as the erasure decided, with no request to the store."""
    world.sources = [_summarised(stores)]
    stores.scopes["zoom.us"] += f" {PARTICIPANTS_SCOPE}"
    _one_meeting(stores, _ago(5))
    stores.vtt = ANA_VTT
    asyncio.run(source_sync.run_sync())
    assert sorted(world.docs) == [SUMMARY, TRANSCRIPT]
    _rewritten_without_ana(world)
    _ana_erased(monkeypatch)
    monkeypatch.setattr(recording_summaries, "SWEEP_EVERY_S", 0)
    stores.requests.clear()
    asyncio.run(source_sync.run_sync())
    assert list(world.docs) == [TRANSCRIPT]
    assert _asked(stores, "meeting_summary") == [] and _asked(stores, "participants") == []
    assert _detail(world, "calls")["summary_withheld"] == 1


# a summary listing of a meeting with no cloud recording


ADA = "ada@example.com"
BO = "bo@example.com"


@pytest.fixture
def store(world: _World, monkeypatch: pytest.MonkeyPatch) -> RecordingStore:  # noqa: F811
    s = RecordingStore()
    s.scopes = (
        f"{s.scopes} {MEETING_TRANSCRIPT_SCOPE} {SUMMARY_SCOPE} meeting:read:list_summaries:admin"
    )
    s.add_user("u-ada", ADA)
    client = httpx.AsyncClient(transport=httpx.MockTransport(s.answer))
    monkeypatch.setattr(recording, "get_client", lambda: client)
    return s


def _scoped(**config: Any) -> KnowledgeSource:
    return KnowledgeSource(
        org=ORG,
        namespace=NS,
        name="team-calls",
        kind="recording",
        source_id="id-team-calls",
        config={"provider": "zoom", "scope": "users", "users": [ADA], "summaries": True} | config,
        credential_enc=seal("knowledge_sources.credential", ZOOM_KEY),
    )


def test_a_summary_listed_meeting_with_no_recording_writes_its_transcript_then_its_summary(
    world: _World,  # noqa: F811
    store: RecordingStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lists_read: list[bool] = []
    revisions_at = world.revisions_at

    async def _revisions_at(*args: Any, access: bool = False) -> list[dict[str, str]]:
        lists_read.append(access)
        return await revisions_at(*args, access=access)

    monkeypatch.setattr(recording_summaries.store, "revisions_at", _revisions_at)
    world.sources = [_scoped()]
    started = _ago(30)
    store.add_summary(ADA, "mt1", started, MARKDOWN, topic="Index review")
    store.meeting_transcripts["mt1"] = store.ready("mt1", _ago(29))
    asyncio.run(source_sync.run_sync())
    transcript = "https://api.zoom.us/v2/meetings/mt1/recordings"
    summary = "https://api.zoom.us/v2/meetings/mt1/meeting_summary"
    assert [i.source_uri for i, _ in world.upserts] == [transcript, summary]
    assert world.docs[transcript]["metadata"]["source_revision"] == f"{started}#meeting"
    assert world.docs[summary]["metadata"]["source_transcript_uri"] == transcript
    assert store.asked("transcript") == ["mt1"] and store.asked("meeting_summary") == ["mt1"]
    assert store.summary_listings() == [ADA]
    # A quiet turn lists the summary at its revision and asks for nothing more.
    store.requests.clear()
    world.upserts.clear()
    asyncio.run(source_sync.run_sync())
    assert world.upserts == []
    assert store.asked("transcript") == [] and store.asked("meeting_summary") == []
    # A changed summary is read again.
    edited = _ago(1)
    store.summaries["mt1"] |= {
        "summary_content": "## Decisions\n\nThe rollout waits.",
        "summary_last_modified_time": edited,
    }
    store.summary_rows[ADA][0]["summary_last_modified_time"] = edited
    asyncio.run(source_sync.run_sync())
    assert [i.source_uri for i, _ in world.upserts] == [summary]
    assert world.docs[summary]["content"] == "## Decisions\n\nThe rollout waits."
    assert store.asked("transcript") == []
    # A namespace source's copies hold no list: no read of a summary asks for one.
    assert lists_read and not any(lists_read)


def test_a_listed_summary_with_no_change_time_is_read_once(
    world: _World,  # noqa: F811
    store: RecordingStore,
) -> None:
    """A summaries listing that gives no change time names no change of a stored summary:
    a quiet turn asks for it no more."""
    world.sources = [_scoped()]
    store.add_meeting(ADA, store.meeting("m-1", _ago(30)))
    store.add_summary(ADA, "m-1", _ago(30), MARKDOWN)
    store.summary_rows[ADA][0]["summary_last_modified_time"] = None
    asyncio.run(source_sync.run_sync())
    assert store.asked("meeting_summary") == ["m-1"]
    store.requests.clear()
    asyncio.run(source_sync.run_sync())
    assert store.summary_listings() == [ADA] and store.asked("meeting_summary") == []


# Fails when a summary the secret policy refuses is left to be judged again: each turn whose
# summaries listing names it then downloads and refuses it once more. A `derived_from` a
# replica refused before the transcript's write reached it is read again on the next turn.
@pytest.mark.parametrize(
    ("refusal", "read_again"),
    [
        (lambda: SecretRefusedError(kinds=["api_key"]), False),
        (lambda: ValidationError("no source", reason="derived_from_unknown"), True),
    ],
    ids=["secret_refused", "derived_from_unknown"],
)
def test_a_summary_the_secret_policy_refuses_settles_and_one_an_unknown_source_refuses_does_not(
    world: _World,  # noqa: F811
    store: RecordingStore,
    monkeypatch: pytest.MonkeyPatch,
    refusal: Callable[[], ValidationError],
    read_again: bool,
) -> None:
    write_document = source_sync.write_document

    async def refusing(src: KnowledgeSource, f: Any, uri: str, content: str, **kw: Any) -> bool:
        if summary_address(transcript_address(uri) or "") == uri:
            raise refusal()
        return await write_document(src, f, uri, content, **kw)

    monkeypatch.setattr(source_sync, "write_document", refusing)
    world.sources = [_scoped()]
    store.add_meeting(ADA, store.meeting("m-1", _ago(30)))
    store.add_summary(ADA, "m-1", _ago(30), MARKDOWN)
    asyncio.run(source_sync.run_sync())
    assert store.asked("meeting_summary") == ["m-1"]
    for _ in range(2):
        asyncio.run(source_sync.run_sync())
    store.requests.clear()
    asyncio.run(source_sync.run_sync())
    assert store.summary_listings() == [ADA]
    assert store.asked("meeting_summary") == (["m-1"] if read_again else [])
    assert len(world.docs) == 1


def test_a_meeting_one_person_s_summaries_name_gives_way_to_another_s_recording(
    world: _World,  # noqa: F811
    store: RecordingStore,
) -> None:
    """A meeting only the first person's summaries name, whose recording the second
    person's listing names, is read again from its cloud transcript in the same turn,
    titled by its topic as a new meeting is, counted once, and the cloud transcript stays
    on later turns."""
    store.add_user("u-bo", BO)
    src = _scoped(users=[ADA, BO])
    world.sources = [src]
    first, second = (u for _, u in walk_order(src.source_id, [ADA, BO], frozenset()))
    started = _ago(30)
    store.add_summary(first, "m-1", started, MARKDOWN)
    store.add_meeting(second, store.meeting("m-1", started))
    store.meeting_transcripts["m-1"] = store.ready("m-1", _ago(29))
    asyncio.run(source_sync.run_sync())
    transcript = "https://api.zoom.us/v2/meetings/m-1/recordings"
    assert not world.docs[transcript]["metadata"]["source_revision"].endswith("#meeting")
    cloud = [i for i, _ in world.upserts if i.source_uri == transcript][-1]
    assert cloud.title == f"Planning m-1 · {started[:10]} {started[11:16]} UTC"
    assert _detail(world, "team-calls")["documents_seen"] == 1
    assert summary_address(transcript) in world.docs
    store.requests.clear()
    world.upserts.clear()
    asyncio.run(source_sync.run_sync())
    assert world.upserts == [] and store.downloads() == []
    assert store.asked("transcript") == [] and store.asked("meeting_summary") == []


def test_a_users_scope_without_summaries_lists_none(
    world: _World,  # noqa: F811
    store: RecordingStore,
) -> None:
    world.sources = [_scoped(summaries=False)]
    store.add_meeting(ADA, store.meeting("m-1", _ago(30)))
    store.add_summary(ADA, "m-1", _ago(30), MARKDOWN)
    asyncio.run(source_sync.run_sync())
    assert store.summary_listings() == [] and store.asked("meeting_summary") == []
    assert list(world.docs) == ["https://api.zoom.us/v2/meetings/m-1/recordings"]


def test_a_scope_without_the_summaries_listing_scope_writes_transcripts_and_no_summary(
    world: _World,  # noqa: F811
    store: RecordingStore,
) -> None:
    store.scopes = f"{SCOPES} {MEETING_TRANSCRIPT_SCOPE} {SUMMARY_SCOPE}"
    world.sources = [_scoped()]
    store.add_meeting(ADA, store.meeting("m-1", _ago(30)))
    store.add_summary(ADA, "m-1", _ago(30), MARKDOWN)
    store.add_summary(ADA, "mt1", _ago(31), MARKDOWN)
    store.meeting_transcripts["mt1"] = store.ready("mt1", _ago(30))
    asyncio.run(source_sync.run_sync())
    assert list(world.docs) == ["https://api.zoom.us/v2/meetings/m-1/recordings"]
    assert store.summary_listings() == [] and store.asked("meeting_summary") == []
    assert _detail(world, "team-calls")["missing_scopes"] == [
        {"feature": "summaries", "scope": "meeting:read:list_summaries:admin"}
    ]


def test_a_refused_summaries_listing_keeps_the_person_s_recordings(
    world: _World,  # noqa: F811
    store: RecordingStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world.sources = [_scoped()]
    store.add_meeting(ADA, store.meeting("m-1", _ago(30)))

    async def unknown(*_: Any, **__: Any) -> None:
        raise recording.UserGone()

    monkeypatch.setattr(recording, "user_summaries", unknown)
    asyncio.run(source_sync.run_sync())
    assert list(world.docs) == ["https://api.zoom.us/v2/meetings/m-1/recordings"]
    detail = _detail(world, "team-calls")
    assert detail["users_not_found"] == 0
    assert detail["error"] == "listing: incomplete result"


def test_a_meeting_only_summaries_name_is_listed_when_meeting_transcripts_are_read(
    world: _World,  # noqa: F811
    store: RecordingStore,
) -> None:
    world.sources = [_scoped(transcripts="cloud")]
    store.add_summary(ADA, "mt1", _ago(30), MARKDOWN)
    store.meeting_transcripts["mt1"] = store.ready("mt1", _ago(29))
    asyncio.run(source_sync.run_sync())
    assert world.docs == {} and store.asked("transcript") == []
    assert store.summary_listings() == [ADA]
    assert _detail(world, "team-calls")["documents_seen"] == 0


# Fails when a summary is read beside a transcriber's copy on an incremental turn, which
# counts the copy unchanged, and never on a full one, which reads its meeting again.
@pytest.mark.parametrize("full", [False, True])
def test_a_machine_copy_has_no_summary_beside_it_on_any_turn(
    world: _World,  # noqa: F811
    store: RecordingStore,
    full: bool,
) -> None:
    world.sources = [_scoped()]
    started = _ago(6)
    store.add_meeting(ADA, store.meeting("m-1", started, transcript=False))
    store.meeting_transcripts["m-1"] = store.ready("m-1", _ago(5))
    asyncio.run(source_sync.run_sync(full=True))
    transcript = "https://api.zoom.us/v2/meetings/m-1/recordings"
    # The copy a transcription job wrote, which no store transcript has replaced.
    world.docs[transcript]["metadata"]["source_revision"] = media.machine_revision(started)
    store.meeting_transcripts["m-1"] = {"can_download": False}
    store.add_summary(ADA, "m-1", started, MARKDOWN)
    store.requests.clear()
    world.upserts.clear()
    asyncio.run(source_sync.run_sync(full=full))
    assert _detail(world, "team-calls")["status"] == "ok"
    assert store.summary_listings() == [ADA] and store.asked("meeting_summary") == []
    assert world.upserts == [] and summary_address(transcript) not in world.docs


def test_the_summary_counts_are_sync_fields() -> None:
    from server.knowledge.domain.sources import SYNC_FIELDS

    for key in (*recording_summaries.COUNTS, "no_transcript"):
        assert SYNC_FIELDS[key] is int
    assert json.dumps(recording_summaries.COUNTS)
