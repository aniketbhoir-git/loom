"""A memory from a lower-standing source does not retire a higher-standing one on the
automatic paths: the row stays live, the pair is flagged for review, and the refusal is
recorded as `memory.auto_supersede_refused` (reason `lower_standing_successor`)."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from typing import Any

import pytest

from server.memory.app import auto_resolution as ar
from server.memory.app import standing as row_standing
from server.memory.domain import protection, standing
from server.memory.store import protection_gate
from tests.unit.test_auto_resolution import (
    _CH,
    _fake_supersede,
    _Input,
    _live,
    _lock,
    _peer,
    _value_updates,
)

_SHA = "a" * 64


@pytest.fixture(autouse=True)
def _no_erasure(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.unit.claims_fake import no_erasure

    no_erasure(monkeypatch)


@pytest.fixture
def emitted(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    async def _emit(event_type: str, **kw: Any) -> str:
        out.append({"event_type": event_type, **kw})
        return "h"

    monkeypatch.setattr("server.observability.audit.emit", _emit)
    return out


@pytest.fixture
def flagged(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[str], str]]:
    """The pairs sent to review: (the row that would have retired, the rows left live,
    the namespace), as `mark_peers_conflicted` hears them."""
    out: list[tuple[str, list[str], str]] = []

    async def mark(*, org: str, new_memory_id: str, peer_ids: list[str], namespace: str) -> str:
        out.append((new_memory_id, list(peer_ids), namespace))
        return "conflict"

    monkeypatch.setattr("server.memory.app.conflicts.mark_peers_conflicted", mark)
    return out


def _held(source_class: str, **kw: Any) -> dict[str, Any]:
    """The current version of a stored row as the retirement reads it."""
    return {
        "source_class": source_class,
        "conflict_with": [],
        "memory_key": "user_city",
        "agent": "a",
        "user_id": "u",
        "session_id": "s-old",
        "value": "secret text",
        **kw,
    }


def _refusals(emitted: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e["subject"] for e in emitted if e["event_type"] == ar.REFUSED_EVENT_TYPE]


def _retirements(emitted: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e["subject"] for e in emitted if e["event_type"] == ar.EVENT_TYPE]


# --- the order ---------------------------------------------------------------------------


def test_standing_orders_the_source_classes_and_an_unknown_one_is_lowest() -> None:
    by_class = {c: standing.of_row({"source_class": c}) for c in standing.CLASS_STANDING}
    assert by_class["asserted"] == by_class["observed"] > by_class["extracted"]
    assert by_class["extracted"] == by_class["derived"] > by_class["imported"]
    assert by_class["imported"] > by_class["external"]
    # The order is the trust rank term's: every class the server stamps has a place.
    from server.memory.domain.provenance import SOURCE_CLASSES

    assert set(standing.CLASS_STANDING) == SOURCE_CLASSES
    for unknown in ("", None, "rumour"):
        assert standing.of_row({"source_class": unknown}) == standing.LOWEST < by_class["external"]
    assert standing.of_row(SimpleNamespace()) == standing.LOWEST


def test_an_attestation_of_the_current_content_raises_a_rows_standing() -> None:
    row = {
        "source_class": "external",
        "content_sha256": _SHA,
        "verified_by": "human:ann",
        "verified_sha256": _SHA,
    }
    plain = standing.of_row({"source_class": "external"})
    assert standing.of_row(row) == plain + standing.ATTESTED
    # Verified external content stands above an unverified import, below an assertion.
    assert standing.of_row({"source_class": "imported"}) < standing.of_row(row)
    assert standing.of_row(row) < standing.of_row({"source_class": "asserted"})
    # An attestation of other content, or one with no hash, binds nothing.
    assert standing.of_row(row | {"verified_sha256": "b" * 64}) == plain
    assert standing.of_row(row | {"verified_sha256": ""}) == plain
    assert standing.of_row(row | {"content_sha256": ""}) == plain


def test_a_derived_row_takes_the_lowest_standing_of_its_sources() -> None:
    derived = {"source_class": "derived"}
    asserted, external = (standing.class_standing(c) for c in ("asserted", "external"))
    assert standing.as_successor(derived, ["asserted", "external"]) == external
    # Never above `derived` itself: an inference over assertions is still an inference.
    assert standing.as_successor(derived, ["asserted"]) == standing.class_standing("derived")
    assert standing.as_successor(derived, ["asserted"]) < asserted
    # No recorded source: it stands as `derived`. An unreadable one: lowest.
    assert standing.as_successor(derived) == standing.class_standing("derived")
    assert standing.as_successor(derived, ["asserted", ""]) == standing.LOWEST
    # Only a derived row is lowered by sources.
    assert standing.as_successor({"source_class": "asserted"}, ["external"]) == asserted


def test_only_a_row_above_its_successor_outranks_it() -> None:
    assert standing.outranks(0.5, -1.0)
    assert not standing.outranks(0.5, 0.5)
    assert not standing.outranks(-1.0, 0.5)


# --- reading the successor's standing ----------------------------------------------------


def _lineage(monkeypatch: pytest.MonkeyPatch, sources: dict[str, Any]) -> list[str]:
    """`derived_sources` over a table of id -> its entries (or an exception); the ids
    read, in order."""
    from server.memory import store

    read: list[str] = []

    async def derived_sources(org, namespace, memory_id, memory_key, *, limit, ch=None):
        read.append(memory_id)
        found = sources[memory_id]
        if isinstance(found, Exception):
            raise found
        return found

    monkeypatch.setattr(store, "derived_sources", derived_sources)
    return read


def _source(mid: str, source_class: str) -> dict[str, str]:
    return {"memory_id": mid, "memory_key": f"k_{mid}", "source_class": source_class}


async def test_a_summary_of_mixed_sources_stands_as_its_lowest_source(monkeypatch) -> None:
    summary = {"memory_id": "sum", "memory_key": "k_sum", "source_class": "derived"}
    _lineage(
        monkeypatch,
        {"sum": [_source("sum", "derived"), _source("a", "asserted"), _source("e", "external")]},
    )
    got = await row_standing.as_successor(summary, org="o", namespace="ns")
    assert got == standing.class_standing("external")


async def test_a_summary_of_summaries_is_followed_to_the_rows_behind_them(monkeypatch) -> None:
    top = {"memory_id": "top", "memory_key": "k_top", "source_class": "derived"}
    read = _lineage(
        monkeypatch,
        {
            "top": [_source("top", "derived"), _source("mid", "derived")],
            "mid": [_source("mid", "derived"), _source("i", "imported")],
        },
    )
    got = await row_standing.as_successor(top, org="o", namespace="ns")
    assert got == standing.class_standing("imported") and read == ["top", "mid"]


async def test_a_derived_row_with_no_recorded_source_stands_as_derived(monkeypatch) -> None:
    row = {"memory_id": "r", "memory_key": "k_r", "source_class": "derived"}
    _lineage(monkeypatch, {"r": [_source("r", "derived")]})
    got = await row_standing.as_successor(row, org="o", namespace="ns")
    assert got == standing.class_standing("derived")


@pytest.mark.parametrize(
    "sources",
    [
        # A recorded source the history does not hold.
        {"sum": [_source("sum", "derived"), _source("a", "asserted"), _source("gone", "")]},
        # The lineage read failed.
        {"sum": RuntimeError("replica down")},
        # More sources than one retirement reads.
        {"sum": [_source(f"s{i}", "asserted") for i in range(row_standing._MAX_SOURCES + 1)]},
    ],
)
async def test_sources_that_cannot_be_told_count_lowest(monkeypatch, sources) -> None:
    summary = {"memory_id": "sum", "memory_key": "k_sum", "source_class": "derived"}
    _lineage(monkeypatch, sources)
    got = await row_standing.as_successor(summary, org="o", namespace="ns")
    assert got == standing.LOWEST


async def test_a_successor_is_taken_as_held_or_read_and_an_unread_one_is_lowest(
    monkeypatch,
) -> None:
    from server.memory import store

    reads: list[str] = []

    async def get_by_id(memory_id, **kw):
        assert kw["strong"], "the row was just written"
        reads.append(memory_id)
        if memory_id == "down":
            raise RuntimeError("replica down")
        return (
            SimpleNamespace(memory_id=memory_id, source_class="imported")
            if memory_id == "r"
            else None
        )

    monkeypatch.setattr(store, "get_by_id", get_by_id)
    victims = [
        {"memory_id": "v1", "superseded_by": "held"},
        {"memory_id": "v2", "superseded_by": "r"},
        {"memory_id": "v3", "superseded_by": "gone"},
        {"memory_id": "v4", "superseded_by": "down"},
        {"memory_id": "v5"},
    ]
    got = await row_standing.behind(
        "o", "ns", victims, known=[{"memory_id": "held", "source_class": "asserted"}]
    )
    assert got == {
        "v1": standing.class_standing("asserted"),
        "v2": standing.class_standing("imported"),
        "v3": standing.LOWEST,
        "v4": standing.LOWEST,
        "v5": standing.LOWEST,
    }
    assert sorted(reads) == ["down", "gone", "r"]  # the held row is not read again


async def test_successors_are_read_a_bounded_number_at_once(monkeypatch) -> None:
    import asyncio

    from server.memory import store

    flying, most = 0, 0

    async def get_by_id(memory_id, **kw):
        nonlocal flying, most
        flying += 1
        most = max(most, flying)
        await asyncio.sleep(0)
        flying -= 1
        return SimpleNamespace(memory_id=memory_id, source_class="imported")

    monkeypatch.setattr(store, "get_by_id", get_by_id)
    victims = [{"memory_id": f"v{i}", "superseded_by": f"s{i}"} for i in range(40)]
    got = await row_standing.behind("o", "ns", victims)
    assert set(got.values()) == {standing.class_standing("imported")} and len(got) == 40
    assert most == row_standing._READ_AT_ONCE


# --- the tracker --------------------------------------------------------------------------


def _stored(mid: str, source_class: str, **kw: Any) -> SimpleNamespace:
    fields = {"memory_id": mid, "status": "active", "pinned": False, "version": 0}
    return SimpleNamespace(**(fields | _held(source_class, **kw)))


def test_the_tracker_leaves_a_row_above_its_successor_and_names_it() -> None:
    external = standing.class_standing("external")
    t = ar.RetirementTracker(behind={"hi": external, "same": external, "low": external})
    assert t.skip(_stored("hi", "asserted")) is True
    assert t.skip(_stored("same", "external")) is False
    assert t.skip(_stored("low", "")) is False
    assert [r.memory_id for r in t.outranked] == ["hi"]


def test_a_row_of_a_known_class_is_not_retired_behind_a_row_of_unknown_standing() -> None:
    # A successor the path did not name, or of a class nobody stamped, counts lowest.
    t = ar.RetirementTracker(behind={"e2": standing.of_row({"source_class": "rumour"})})
    assert t.skip(_stored("e1", "external")) is True
    assert t.skip(_stored("e2", "external")) is True
    # Two rows of unknown class are equals: the newer retires the older, as before.
    assert t.skip(_stored("u", "")) is False


def test_a_locked_pinned_or_retired_row_is_left_without_a_review() -> None:
    t = ar.RetirementTracker(lambda row: row.memory_id == "locked")
    for row in (
        _stored("locked", "asserted"),
        _stored("pin", "asserted", pinned=True),
        _stored("gone", "asserted", status="superseded"),
    ):
        assert t.skip(row) is True
    assert t.outranked == []


async def test_a_batch_refused_for_a_row_protected_since_retires_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A person verifies `kept` between the read of the rows and the commit. The second pass
    leaves it, retires `old`, and names the outranked row once."""
    passes: list[str] = []

    async def skipper(*_: Any, **__: Any) -> Any:
        passes.append("pass")
        verified = {"kept"} if len(passes) > 1 else set()
        return lambda row: row.memory_id in verified

    async def write(*, skip: Any, on_written: Any, **_: Any) -> int:
        rows = [_stored("kept", "external"), _stored("old", "external"), _stored("hi", "asserted")]
        written = [{"memory_id": r.memory_id} for r in rows if not skip(r)]
        if {"memory_id": "kept"} in written:
            raise protection.MemoryProtectedError(
                "k", "verification", "retire", memory_id="kept", version=1
            )
        on_written(written)
        return len(written)

    monkeypatch.setattr(protection_gate, "skipper", skipper)
    external = standing.class_standing("external")
    t = ar.RetirementTracker(behind=dict.fromkeys(("kept", "old", "hi"), external))
    assert await t.retire(write, org="o", namespace="ns", ch=None) == 1
    assert (len(passes), t.ids, t.protected) == (2, {"old"}, {"kept"})
    assert [r.memory_id for r in t.outranked] == ["hi"]


def test_a_row_already_under_review_beside_its_successor_is_not_recorded_again() -> None:
    victims = [{"memory_id": m, "superseded_by": "n1", "superseded_by_key": "k"} for m in "ab"]
    rows = [
        _stored("a", "asserted"),
        _stored("b", "asserted", status="conflicted", conflict_with=["n1"]),
    ]
    assert ar.kept_entries(rows, victims) == [
        {
            "memory_id": "a",
            "memory_key": "user_city",
            "agent": "a",
            "user_id": "u",
            "session_id": "s-old",
            "successor": "n1",
            "successor_key": "k",
        }
    ]


# --- each automatic path -----------------------------------------------------------------


def _one_refusal(emitted: list[dict[str, Any]], path: str, kept: str, successor: str) -> None:
    (subject,) = _refusals(emitted)
    assert (subject["reason"], subject["path"], subject["count"]) == (
        "lower_standing_successor",
        path,
        1,
    )
    (entry,) = subject["kept"]
    assert (entry["memory_id"], entry["successor"]) == (kept, successor)
    assert "secret" not in repr(emitted), "ids, keys and identity, never the value"
    assert _retirements(emitted) == []


@pytest.mark.parametrize("successor", ["external", "imported", "derived", "extracted", ""])
async def test_a_same_key_write_from_a_lower_source_retires_nothing(
    monkeypatch, emitted, flagged, successor: str
) -> None:
    from server.memory.app.key_supersession import supersede_same_key_rows

    wrote = _fake_supersede(monkeypatch, {"o1"}, current={"o1": _held("asserted")})
    _lineage(monkeypatch, {"n1": [_source("n1", "derived")]})
    new = [{**_live("n1"), "source_class": successor}]
    landed: set[str] = set()
    n = await supersede_same_key_rows(
        follows=[],
        org="o",
        namespace="ns",
        new_rows=new,
        ch=_CH(all_=[[new[0], _live("o1")]]),
        policy="newest_wins",
        flagged=landed,
    )
    assert n == 0 and wrote == []
    assert flagged == [("n1", ["o1"], "ns")]
    # The write learns that its own row is now `conflicted`.
    assert landed == {"n1"}
    _one_refusal(emitted, "same_key_newest_wins", "o1", "n1")


@pytest.mark.parametrize("mark", ["moved", "clear", "raises"])
async def test_a_refusal_whose_flag_did_not_land_reports_no_flagged_row(
    monkeypatch, emitted, mark: str
) -> None:
    """Fails when `refuse_outranked` reports a successor its flag did not reach: one the
    mark found replaced (`moved`), one with no live peer, or one whose mark raised. The
    refusal is recorded either way."""

    async def _mark(**_: Any) -> str:
        if mark == "raises":
            raise RuntimeError("the flag could not be written")
        return mark

    monkeypatch.setattr("server.memory.app.conflicts.mark_peers_conflicted", _mark)
    kept = [{"memory_id": "o1", "memory_key": "k", "successor": "n1", "successor_key": "k"}]
    assert await ar.refuse_outranked(org="o", namespace="ns", kept=kept, path="p") == set()
    assert len(_refusals(emitted)) == 1


@pytest.mark.parametrize(
    ("older", "newer"),
    [
        ("asserted", "asserted"),
        ("external", "asserted"),
        ("imported", "extracted"),
        ("extracted", "derived"),
        ("", "external"),
    ],
)
async def test_a_same_key_write_of_equal_or_higher_standing_retires_as_before(
    monkeypatch, emitted, flagged, older: str, newer: str
) -> None:
    from server.memory.app.key_supersession import supersede_same_key_rows

    wrote = _fake_supersede(monkeypatch, {"o1"}, current={"o1": _held(older)})
    _lineage(monkeypatch, {"n1": [_source("n1", "derived")]})
    new = [{**_live("n1"), "source_class": newer}]
    n = await supersede_same_key_rows(
        follows=[],
        org="o",
        namespace="ns",
        new_rows=new,
        ch=_CH(all_=[[new[0], _live("o1")]]),
        policy="newest_wins",
    )
    assert n == 1 and wrote == ["o1"] and flagged == []
    assert _refusals(emitted) == []
    (record,) = _retirements(emitted)
    assert record["reason"] == "same_key_newest_wins"


async def test_an_unverified_write_does_not_retire_a_verified_row_of_its_class(
    monkeypatch, emitted, flagged
) -> None:
    from server.memory.app.key_supersession import supersede_same_key_rows

    verified = _held("asserted", content_sha256=_SHA, verified_by="human:ann", verified_sha256=_SHA)
    wrote = _fake_supersede(monkeypatch, {"o1"}, current={"o1": verified})
    new = [{**_live("n1"), "source_class": "asserted"}]
    await supersede_same_key_rows(
        follows=[],
        org="o",
        namespace="ns",
        new_rows=new,
        ch=_CH(all_=[[new[0], _live("o1")]]),
        policy="newest_wins",
    )
    assert wrote == [] and flagged == [("n1", ["o1"], "ns")]
    _one_refusal(emitted, "same_key_newest_wins", "o1", "n1")


async def _refines(
    monkeypatch, new_class: str, *, peers: Any = None, namespace: str = "ns", **kw: Any
) -> list[str]:
    from server.memory import store
    from server.memory.app.conflicts import apply_refines

    async def new_row(*a: Any, **k: Any) -> Any:
        return SimpleNamespace(
            memory_id="n1",
            status="active",
            agent="a",
            source_class=new_class,
            content_sha256="",
            capture_origin="",
        )

    monkeypatch.setattr(store, "get_by_id", new_row)
    refused: list[str] = []
    await apply_refines(
        org="o",
        namespace=namespace,
        new_memory_id="n1",
        new_memory_key="user_city",
        refined_peers=peers or [_peer("o1"), _peer("o2")],
        ch=object(),
        refused=refused,
        **kw,
    )
    return refused


async def test_a_templated_substitution_from_a_lower_source_retires_only_its_equals(
    monkeypatch, emitted, flagged
) -> None:
    wrote = _fake_supersede(
        monkeypatch, {"o1", "o2"}, current={"o1": _held("asserted"), "o2": _held("imported")}
    )
    replaced: list[Any] = []
    refused = await _refines(monkeypatch, "imported", replaced=replaced)
    assert wrote == ["o2"] and refused == ["o1"]
    assert [p.memory_id for p in replaced] == ["o2"]
    assert flagged == [("n1", ["o1"], "ns")]
    (subject,) = _refusals(emitted)
    assert (subject["reason"], subject["path"]) == (
        "lower_standing_successor",
        "newest_wins_contradiction",
    )
    assert [e["memory_id"] for e in subject["kept"]] == ["o1"]


async def test_a_refusal_in_a_derived_shadow_is_recorded_and_flags_no_row(
    monkeypatch, emitted
) -> None:
    """A labelled write refines rows of its own label set in the target's derived shadow:
    one above its standing stays live and its refusal is recorded, but neither row is
    flagged, since no operation settles a pair there and the conflict resolver reads none."""
    from server.memory import store

    async def flag(*a: Any, **k: Any) -> Any:
        pytest.fail("a shadow row was read or written for a flag")

    monkeypatch.setattr(store, "heads_by_ids", flag)
    monkeypatch.setattr(store, "write_versions_by_ids", flag)
    wrote = _fake_supersede(
        monkeypatch, {"o1", "o2"}, current={"o1": _held("asserted"), "o2": _held("imported")}
    )
    flagged: set[str] = set()
    refused = await _refines(monkeypatch, "imported", namespace="ns~derived", flagged=flagged)
    assert wrote == ["o2"] and refused == ["o1"] and flagged == set()
    (subject,) = _refusals(emitted)
    assert [e["memory_id"] for e in subject["kept"]] == ["o1"]


async def test_a_writers_decision_retires_its_own_rows_whatever_their_standing(
    monkeypatch, emitted, flagged
) -> None:
    from dataclasses import replace

    attested = _held("external", content_sha256=_SHA, verified_by="human:ann", verified_sha256=_SHA)
    current = {"o1": _held("asserted"), "o2": attested, "o3": _held("asserted")}
    wrote = _fake_supersede(monkeypatch, {"o1", "o2", "o3", "o4"}, current=current)
    _lock(monkeypatch, "o3")

    async def unread(*a: Any, **k: Any) -> Any:
        raise AssertionError("a decision reads no successor's standing")

    monkeypatch.setattr(row_standing, "behind", unread)
    peers = [_peer("o1"), _peer("o2"), _peer("o3"), replace(_peer("o4"), pinned=True)]
    replaced: list[Any] = []
    refused = await _refines(
        monkeypatch, "extracted", peers=peers, decided=["o1", "o2", "o3", "o4"], replaced=replaced
    )
    # The asserted and the attested row retire behind an extracted keep; the locked and
    # the pinned one stay live, and nothing is recorded as outranked.
    assert wrote == ["o1", "o2"] and refused == [] and flagged == []
    assert [p.memory_id for p in replaced] == ["o1", "o2"]
    assert _refusals(emitted) == []


async def test_a_writers_decision_reads_the_standing_of_a_row_it_was_not_shown(
    monkeypatch, emitted, flagged
) -> None:
    """Fails when a decision retires a row outside `decided` (one the writer was not shown)
    whose standing outranks the kept row: that row stays live and is recorded as kept."""
    wrote = _fake_supersede(
        monkeypatch, {"o1", "o2"}, current={"o1": _held("asserted"), "o2": _held("asserted")}
    )
    replaced: list[Any] = []
    refused = await _refines(monkeypatch, "extracted", decided=["o2"], replaced=replaced)
    assert wrote == ["o2"] and refused == ["o1"]
    assert [p.memory_id for p in replaced] == ["o2"]
    (subject,) = _refusals(emitted)
    assert [e["memory_id"] for e in subject["kept"]] == ["o1"]


def test_a_refused_substitution_answers_conflict_with_the_rows_left_live() -> None:
    from server.memory.domain.conflicts import ConflictResult, refused_refines

    peers = [_peer("o1"), _peer("o2")]
    result = ConflictResult(verdict="refines", peers=peers, refined_peers=peers)
    assert refused_refines(result, []) is result
    landed = refused_refines(result, ["o1"])
    assert landed.verdict == "conflict" and landed.refined_peers == []
    assert [p.memory_id for p in landed.peers] == ["o1"]


async def test_a_bulk_entry_whose_peer_was_left_live_answers_conflict(monkeypatch) -> None:
    from server.memory.app import bulk_set
    from server.memory.app.bulk_rows import _BulkWriteState
    from server.memory.app.bulk_verdicts import BulkVerdictPlan
    from server.memory.app.set_commit import set_peers

    # Each entry's substitution named two peers; `held` had o1 left live, o2 retired.
    both = set_peers(SimpleNamespace(refined_peers=[_peer("o1", "k1"), _peer("o2", "k2")]))
    state = _BulkWriteState()
    state.results = [
        SimpleNamespace(memory_key=k, conflict_verdict="refines", peers=list(both), next="")
        for k in ("held", "retired")
    ]
    plan = BulkVerdictPlan()
    plan.refined = ["held", "retired"]
    bulk_set._answer_refines(state, plan, {"held": [_peer("o1", "k1")]}, {"held": ["undo k2"]})
    held, retired = state.results
    assert (held.conflict_verdict, retired.conflict_verdict) == ("conflict", "refines")
    # `conflicted` names the key once its flag landed (`_bulk_settle_verdicts`).
    assert (plan.refined, plan.conflicted) == (["retired"], [])
    # The answer names the row left live, and the call that undoes the other's retirement.
    assert [p.memory_id for p in held.peers] == ["o1"]
    assert "memory.update(memory_key='k1'" in held.next and held.next.endswith("undo k2.")
    assert [p.memory_id for p in retired.peers] == ["o1", "o2"] and retired.next == ""


def _batch_row(mid: str, value: str, source_class: str) -> dict[str, Any]:
    return {
        **_live(mid, f"capital_{mid}"),
        "value": value,
        "memory_type": "semantic",
        "status": "active",
        "superseded_by": "",
        "valid_at": None,
        "invalid_at": None,
        "version": 1,
        "source_class": source_class,
    }


async def _batch_pairs(
    monkeypatch, older: str, newer: str, rows: list[dict[str, Any]] | None = None
) -> tuple[Any, list[tuple[str, str]]]:
    from server.memory.app import bulk_set, conflicts
    from server.memory.app.bulk_rows import _BulkWriteState

    async def policy(*a: Any, **k: Any) -> str:
        return "newest_wins"

    monkeypatch.setattr(conflicts, "namespace_conflict_policy", policy)
    state = _BulkWriteState()
    state.memory_rows = rows or [
        _batch_row("old", "The capital of Soviet Union is Moscow.", older),
        _batch_row("new", "The capital of Soviet Union is Russellville.", newer),
    ]
    pairs = await bulk_set._bulk_intra_batch_pairs(None, _Input(), state)
    await bulk_set._refuse_intra_batch_outranked(_Input(), state)
    return state, pairs


async def test_a_pair_inside_one_batch_from_a_lower_source_retires_nothing(
    monkeypatch, emitted, flagged
) -> None:
    state, pairs = await _batch_pairs(monkeypatch, "asserted", "external")
    assert pairs == [] and [r["status"] for r in state.memory_rows] == ["active", "active"]
    assert flagged == [("new", ["old"], "ns")] and state.flagged == {"new"}
    _one_refusal(emitted, "newest_wins_contradiction", "old", "new")


async def test_a_pair_inside_one_batch_of_one_standing_retires_as_before(
    monkeypatch, emitted, flagged
) -> None:
    state, pairs = await _batch_pairs(monkeypatch, "extracted", "extracted")
    assert pairs == [("old", "new")]
    assert [r["status"] for r in state.memory_rows] == ["superseded", "active"]
    assert flagged == [] and emitted == [] and state.flagged == set()


async def test_the_members_of_a_set_in_one_batch_all_stay(monkeypatch, emitted, flagged) -> None:
    members = [
        _batch_row(m, f"Alice is allergic to {m}", "extracted")
        | {"memory_key": f"alice_allergy_{m}"}
        for m in ("peanuts", "shellfish")
    ]
    state, pairs = await _batch_pairs(monkeypatch, "extracted", "extracted", members)
    assert pairs == [] and [r["status"] for r in state.memory_rows] == ["active", "active"]


async def test_a_bulk_answer_names_every_row_the_call_replaced(
    monkeypatch, emitted, flagged
) -> None:
    """An entry replaced a stored row, then a later entry of the call replaced it: its
    `next` names both, since no other entry names the stored row. The later entry's
    conflict with that row is over once it retired."""
    from server.memory import store
    from server.memory.api.models_bulk import MemoryBulkSetInput, _BulkSetResult
    from server.memory.app import bulk_set, conflicts
    from server.memory.app.bulk_verdicts import BulkVerdictPlan

    state, _ = await _batch_pairs(monkeypatch, "extracted", "extracted")
    rows = state.memory_rows
    state.key_of = {r["memory_id"]: r["memory_key"] for r in rows}
    state.results = [
        _BulkSetResult(memory_key=r["memory_key"], memory_id=r["memory_id"], version=1)
        for r in rows
    ]
    state.results[0].conflict_verdict, state.results[1].conflict_verdict = "refines", "conflict"
    plan = BulkVerdictPlan()
    plan.refines = [("old", "capital_old", [_peer("o1", "capital"), _peer("o2", "capital_locked")])]
    plan.refined, plan.conflicted = ["capital_old"], ["capital_new"]
    plan.conflict_marks = [("new", ["o1"])]

    async def head(*a: Any, **k: Any) -> Any:
        return SimpleNamespace(**rows[0], content_sha256="", capture_origin="")

    monkeypatch.setattr(store, "get_by_id", head)
    current = {"o1": _held("extracted"), "o2": _held("extracted")}
    wrote = _fake_supersede(monkeypatch, {"o1", "o2"}, current=current)
    _lock(monkeypatch, "o2")

    async def mark(*, peer_ids: list[str], **_: Any) -> str:
        return "clear" if set(peer_ids) <= set(wrote) else "conflict"

    monkeypatch.setattr(conflicts, "mark_peers_conflicted", mark)
    bulk = MemoryBulkSetInput(
        org="o",
        namespace="ns",
        agent="a",
        user_id="u",
        entries=[{"memory_key": r["memory_key"], "value": r["value"]} for r in rows],
    )
    await bulk_set._bulk_settle_verdicts(None, bulk, state, plan)
    replaced, kept = bulk_set._bulk_output(bulk, state, plan, {}).written
    assert (
        "memory.restore(namespace='ns', memory_key='capital', agent='a', user_id='u', "
        "session_id='s')." in replaced.next
    )
    assert "'capital_new', later in this call" in replaced.next
    assert replaced.next.endswith(
        "memory.restore(namespace='ns', memory_key='capital_old', agent='a', user_id='u')."
    )
    assert "capital_locked" not in replaced.next
    assert (kept.conflict_verdict, kept.next) == ("clear", "")


async def test_a_derived_row_inside_one_batch_stands_as_its_lowest_source(
    monkeypatch, emitted, flagged
) -> None:
    # A summary over a tool result does not retire an import written in the same batch.
    _lineage(monkeypatch, {"new": [_source("src", "external")]})
    state, pairs = await _batch_pairs(monkeypatch, "imported", "derived")
    assert pairs == [] and [r["status"] for r in state.memory_rows] == ["active", "active"]
    assert flagged == [("new", ["old"], "ns")]
    _one_refusal(emitted, "newest_wins_contradiction", "old", "new")


async def test_a_derived_row_inside_one_batch_with_no_source_retires_as_before(
    monkeypatch, emitted, flagged
) -> None:
    # Not in the history yet and no recorded source: it stands as `derived`.
    _lineage(monkeypatch, {"new": []})
    state, pairs = await _batch_pairs(monkeypatch, "imported", "derived")
    assert pairs == [("old", "new")]
    assert [r["status"] for r in state.memory_rows] == ["superseded", "active"]
    assert flagged == [] and emitted == []


async def test_a_repaired_triple_from_a_lower_source_retires_nothing(
    monkeypatch, emitted, flagged
) -> None:
    from server.memory import store
    from server.memory.app import projections as proj
    from server.memory.domain.graph_quality import IntervalRepair

    async def policy(*a: Any, **k: Any) -> str:
        return "newest_wins"

    async def carrier(memory_id: str, **kw: Any) -> Any:
        return SimpleNamespace(memory_id=memory_id, source_class="external", content_sha256="")

    monkeypatch.setattr(proj._conflicts, "namespace_conflict_policy", policy)
    monkeypatch.setattr(store, "get_by_id", carrier)
    wrote = _fake_supersede(
        monkeypatch, {"m-old"}, current={"m-old": _held("asserted", memory_key="k_old")}
    )
    links = [
        {"subject": "g", "relation": "r", "object": "old", "memory_key": "k_old"},
        {"subject": "g", "relation": "r", "object": "new", "memory_key": "k_new"},
    ]
    mems = [_live("m-old", "k_old"), _live("m-new", "k_new")]
    repair = IntervalRepair(
        subject="g",
        relation="r",
        old_object="old",
        new_object="new",
        valid_to=datetime(2026, 9, 12),
        invalid_at=datetime(2026, 9, 12),
    )
    tm = [{"subject": "g", "relation": "r", "object": "new", "memory_key": "k_new"}]
    n = await proj._retire_memories_behind_repairs(
        SimpleNamespace(org="o", namespace="ns"), [repair], tm, ch=_CH(all_=[links, mems])
    )
    assert n == 0 and wrote == []
    assert flagged == [("m-new", ["m-old"], "ns")]
    _one_refusal(emitted, "newest_wins_contradiction", "m-old", "m-new")


async def test_a_value_update_from_a_lower_source_retires_nothing(
    monkeypatch, emitted, flagged
) -> None:
    report, wrote = await _value_updates(
        monkeypatch,
        {"o1": _held("asserted", memory_key="old_o1")},
        new={"source_class": "external"},
    )
    assert wrote == [] and report.links == [] and report.follow_links == []
    assert flagged == [("n0", ["o1"], "ns")]
    _one_refusal(emitted, "value_update", "o1", "n0")


async def test_a_value_update_of_one_standing_retires_as_before(
    monkeypatch, emitted, flagged
) -> None:
    report, wrote = await _value_updates(
        monkeypatch,
        {"o1": _held("extracted", memory_key="old_o1")},
        new={"source_class": "extracted"},
    )
    assert wrote == ["o1"] and [ln.older_id for ln in report.links] == ["o1"]
    assert flagged == [] and _refusals(emitted) == []
    (record,) = _retirements(emitted)
    assert record["reason"] == "value_update"


# --- what the refusal leaves ---------------------------------------------------------------


async def test_a_refusal_flags_the_pair_then_records_ids_keys_and_identity(
    emitted, flagged
) -> None:
    kept = [
        ar.kept_entry(_stored("o1", "asserted"), successor="n1", successor_key="k_new"),
        ar.kept_entry(_stored("o2", "asserted"), successor="n1", successor_key="k_new"),
        ar.kept_entry(_stored("o3", "asserted"), successor="n2", successor_key="k_other"),
    ]
    await ar.refuse_outranked(org="o", namespace="ns", kept=kept, path=ar.VALUE_UPDATE)
    # One mark per row that would have retired others, inside the rows' namespace: the
    # flag is the rows' own status, which every read serves under the caller's scope.
    assert flagged == [("n1", ["o1", "o2"], "ns"), ("n2", ["o3"], "ns")]
    (ev,) = emitted
    assert (ev["event_type"], ev["org"], ev["namespace"], ev["actor"]) == (
        "memory.auto_supersede_refused",
        "o",
        "ns",
        "process:loom",
    )
    assert ev["subject"] == {
        "reason": "lower_standing_successor",
        "path": "value_update",
        "count": 3,
        "kept": kept,
    }
    assert set(kept[0]) == {
        "memory_id",
        "memory_key",
        "agent",
        "user_id",
        "session_id",
        "successor",
        "successor_key",
    }


async def test_nothing_refused_flags_and_records_nothing(emitted, flagged) -> None:
    await ar.refuse_outranked(org="o", namespace="ns", kept=[], path=ar.VALUE_UPDATE)
    assert emitted == [] and flagged == []


async def test_a_flag_or_record_that_fails_never_raises(monkeypatch) -> None:
    async def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("down")

    monkeypatch.setattr("server.memory.app.conflicts.mark_peers_conflicted", boom)
    monkeypatch.setattr("server.observability.audit.emit", boom)
    kept = [ar.kept_entry(_stored("o1", "asserted"), successor="n1", successor_key="k")]
    await ar.refuse_outranked(org="o", namespace="ns", kept=kept, path=ar.VALUE_UPDATE)


def test_a_refusal_is_not_listed_as_a_retirement() -> None:
    import json

    subject = json.dumps(
        {"reason": "lower_standing_successor", "path": "value_update", "count": 1, "kept": [{}]}
    )
    assert ar.retirements_in(datetime(2026, 1, 1), subject) == []
