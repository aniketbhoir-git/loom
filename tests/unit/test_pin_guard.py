"""A pinned memory guards its key whatever identity writes it (`server.memory.app.pin_guard`):
what the refusal says, which writes pass beside a pin, and that both stores name one holder."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException

from server.core import label_scope
from server.core.datetimes import naive_utc_now
from server.core.hashing import sha256_value
from server.core.label_scope import LabelScope
from server.identity.domain.read_scope import (
    WHOLE_NAMESPACE,
    ReadFilters,
    bind_request_read_filters,
)
from server.memory.api.models_bulk import MemoryBulkSetInput, _BulkSetEntry
from server.memory.api.models_crud import MemorySetInput
from server.memory.app import blacklist_guard, bulk_set, pin_guard, write
from server.memory.app.bulk_rows import (
    _bulk_build_rows,
    _bulk_skip_gate,
    _BulkWriteState,
    _pinned_holder,
)
from server.memory.app.bulk_set import _apply_verdicts
from server.memory.app.write import _guard_existing_row
from server.memory.domain import fact_scope, review_policy
from server.memory.domain.conflicts import ConflictResult, pinned_peer_text
from server.memory.domain.labels import Pair
from server.memory.domain.protection import PEOPLE, MemoryProtectedError
from server.memory.domain.review_policy import NamespaceRules
from server.memory.store import MemoryRow, conflict_candidates, pg_memory
from server.memory.store.conflict_candidates import PinnedHolder, pinned_key_holders
from server.memory.store.rows import (
    Identity,
    build_first_version_row,
    build_memory_version_row,
    identity_key,
)
from tests.unit.clickhouse_local import CLICKHOUSE, KeptCH, ddl

_KEY = "release-cut"
_PINNED = "release branches are cut on Tuesdays"
_OTHER = "release branches are cut on Fridays"
_THIRD = "release branches are cut on Mondays"
_REMOVED = "finance#0:default_label"
_PAST = naive_utc_now() - timedelta(days=1)
_WRITER = Identity(org="o", namespace="n", agent="second", user_id="alice", session_id="s-2")


def _holder(**changes: Any) -> PinnedHolder:
    held = PinnedHolder("everywhere", "pin-1", "alice", "-", sha256_value(_PINNED), own=False)
    return held._replace(**changes)


def _set(value: str, **fields: Any) -> MemorySetInput:
    return MemorySetInput(**_WRITER.model_dump(), memory_key=_KEY, value=value, **fields)


def _head(value: str, **fields: Any) -> MemoryRow:
    now = naive_utc_now()
    return MemoryRow(
        **_WRITER.model_dump(),
        memory_id="own-1",
        memory_key=_KEY,
        memory_type="semantic",
        value=value,
        content_sha256=sha256_value(value),
        confidence=1.0,
        version=1,
        **{"pinned": False, "created_at": now, "expires_at": None, **fields},
    )


def _version(value: str, **fields: Any) -> dict[str, Any]:
    """The version row an update or a restore is about to write."""
    return build_memory_version_row(_head(value), **fields)


async def _refusal(existing: MemoryRow | None, write: MemorySetInput, holder: PinnedHolder) -> dict:
    with pytest.raises(HTTPException) as refused:
        await _guard_existing_row(existing, write, "", holder)
    assert refused.value.status_code == 409
    detail: dict[str, Any] = refused.value.detail
    return detail


async def _hiding(_org: str, targets: tuple[str, ...] | None) -> LabelScope:
    """A label scope that leaves out the rows carrying `_REMOVED`."""
    return LabelScope(targets=targets, unheld={"n": (_REMOVED,)})


@pytest.fixture
def own_user() -> Iterator[None]:
    """The request's token reads alice's rows alone."""
    bind_request_read_filters(None, ReadFilters("own_user", "alice", None))
    yield
    bind_request_read_filters(None, WHOLE_NAMESPACE)


# ---- what the refusal says ----------------------------------------------------------


async def test_refusal_names_no_bypass() -> None:
    detail = await _refusal(None, _set(_OTHER), _holder())
    assert detail["pinned_blocker_id"] == "pin-1" and detail["peer_ids"] == ["pin-1"]
    _, dry = await _guard_existing_row(None, _set(_OTHER, dry_run=True), "", _holder())
    assert dry is not None and (dry.conflict_verdict, dry.noop) == ("rejected", True)
    for text in (detail["message"], dry.next, pinned_peer_text(_KEY), pinned_peer_text("")):
        assert "Keep following it." in text and "tell the user" in text
        ways = ("memory.update", "memory.set", "unpin", "pinned=", "own key")
        assert not [way for way in ways if way in text], text


@pytest.mark.parametrize("holder", [_holder(user_id="-"), _holder(hidden=True)])
async def test_a_holder_the_writer_may_not_read_refuses_unnamed(
    own_user: None, holder: PinnedHolder
) -> None:
    # Its own text too: a pass would tell the writer what the hidden row says.
    for value in (_OTHER, _PINNED):
        detail = await _refusal(None, _set(value), holder)
        assert (detail["pinned_blocker_id"], detail["peer_ids"]) == ("", [])


# ---- what passes beside a pin -------------------------------------------------------


async def test_restated_value_passes() -> None:
    assert await _guard_existing_row(None, _set(_PINNED), "", _holder()) == (False, None)
    assert await _guard_existing_row(_head(_OTHER), _set(_OTHER), "", _holder()) == (True, None)


@pytest.mark.parametrize(
    "head",
    [_head(_OTHER, status="superseded"), _head(_OTHER, expires_at=_PAST)],
    ids=["retired", "expired"],
)
async def test_a_text_its_own_row_does_not_serve_is_no_restatement(head: MemoryRow) -> None:
    await _refusal(head, _set(_OTHER), _holder())


async def test_a_text_said_again_for_another_scope_meets_the_pin_there() -> None:
    write = _set(_OTHER, tags=["scope:session", "lineage:l1"])
    await _refusal(_head(_OTHER), write, _holder(scope_id="session|l1"))


async def test_a_create_over_the_writers_own_row_is_told_the_row_exists() -> None:
    write = _set(_PINNED + ".", if_match_sha256="absent")
    assert await _guard_existing_row(_head(_OTHER), write, "", _holder()) == (False, None)
    await _refusal(None, write, _holder())


def test_a_copy_never_replaces_the_pinned_row_itself() -> None:
    assert not pin_guard.refuses(_holder(), sha256_value(_PINNED), valid_to=None)
    assert pin_guard.refuses(_holder(own=True), sha256_value(_PINNED), valid_to=None)


@pytest.mark.pinned_holders
async def test_a_text_past_its_own_end_is_refused_over_the_pinned_row_itself_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No search serves it beside the pin, but over the pin it would replace what one serves."""
    over, later = _set(_OTHER, valid_to=_PAST), _set(_OTHER, valid_to=_PAST + timedelta(days=2))
    held = _holder()

    async def holders(*_: Any, **__: Any) -> dict[tuple[str, str], PinnedHolder]:
        return {(_KEY, "everywhere"): held}

    monkeypatch.setattr(conflict_candidates, "pinned_key_holders", holders)
    assert await _guard_existing_row(None, over, "", held) == (False, None)
    await pin_guard.refuse_beside_pin(_version(_OTHER, valid_to=_PAST), ch=None)
    await _refusal(None, later, held)
    await _refusal(_head(_PINNED, pinned=True), over, held)
    held = _holder(own=True)
    with pytest.raises(HTTPException):
        await pin_guard.refuse_beside_pin(_version(_OTHER, valid_to=_PAST), ch=None)


@pytest.mark.pinned_holders
async def test_a_row_that_pins_or_is_not_served_asks_for_no_holder() -> None:
    # `ch` is None: a statement would raise.
    await pin_guard.refuse_beside_pin(_version(_OTHER, pinned=1), ch=None)
    await pin_guard.refuse_beside_pin(_version(_OTHER, status="proposed"), ch=None)
    await pin_guard.refuse_beside_pin(_version(_OTHER), ch=None, head=_head(_OTHER))


@pytest.mark.pinned_holders
@pytest.mark.parametrize("unserved", [{"valid_to": _PAST}, {"status": "duplicate"}])
async def test_a_change_of_tags_over_a_row_no_read_serves_passes(unserved: dict[str, Any]) -> None:
    head, row = _head(_OTHER, **unserved), _version(_OTHER, tags=["team:infra"], **unserved)
    await pin_guard.refuse_beside_pin(row, ch=None, head=head)  # a statement would raise


@pytest.mark.pinned_holders
@pytest.mark.parametrize(
    "held",
    [{"expires_at": _PAST}, {"status": "duplicate"}, {"tags": ["scope:session"]}],
    ids=["expired", "duplicate", "of-another-scope"],
)
async def test_a_version_that_brings_its_text_beside_the_pin_is_refused(
    monkeypatch: pytest.MonkeyPatch, held: dict[str, Any]
) -> None:
    async def holders(*_: Any, **__: Any) -> dict[tuple[str, str], PinnedHolder]:
        return {(_KEY, "everywhere"): _holder()}

    monkeypatch.setattr(conflict_candidates, "pinned_key_holders", holders)
    with pytest.raises(HTTPException) as refused:
        await pin_guard.refuse_beside_pin(_version(_OTHER), ch=None, head=_head(_OTHER, **held))
    assert refused.value.detail["pinned_blocker_id"] == "pin-1"


@pytest.mark.parametrize(
    ("held", "entry", "holder"),
    [
        ({"valid_to": _PAST}, {"ttl_seconds": 60}, _holder(memory_id="own-1", own=True)),
        ({}, {"tags": ["scope:session", "lineage:l1"]}, _holder(scope_id="session|l1")),
    ],
    ids=["ended", "under-another-scope"],
)
async def test_a_writers_own_pinned_text_again_passes_in_a_batch_as_in_a_set(
    held: dict[str, Any], entry: dict[str, Any], holder: PinnedHolder
) -> None:
    own = _head(_OTHER, pinned=True, **held)
    assert await _guard_existing_row(own, _set(_OTHER, **entry), "", holder) == (True, None)
    state = _BulkWriteState(
        existing_rows={_KEY: own},
        existing_sha={_KEY: own.content_sha256},
        existing_pinned={_KEY: True},
    )
    item = _BulkSetEntry(memory_key=_KEY, value=_OTHER, **entry)
    assert not _bulk_skip_gate(item, own.content_sha256, state, None, holder)
    assert state.skipped_pinned == []


PEOPLE_ONLY = {("o", "n"): NamespaceRules("", PEOPLE)}


async def test_an_agents_new_pin_stands_beside_no_row_a_person_stands_behind() -> None:
    """Over which reads would rank it: a set, a dry run, and an entry of a batch."""
    persons, agents = _holder(held_by="pin", version=4), _holder()
    pin = _set(_OTHER, pinned=True)
    with review_policy.known(PEOPLE_ONLY):
        with pytest.raises(MemoryProtectedError) as refused:
            await _guard_existing_row(None, pin, "", persons)
        _, dry = await _guard_existing_row(
            None, _set(_OTHER, pinned=True, dry_run=True), "", persons
        )
        assert await _guard_existing_row(None, pin, "", agents) == (False, None)
        # The writer's own pinned row is judged by the commit, over its head.
        own = _head(_THIRD, pinned=True)
        assert await _guard_existing_row(own, pin, "", persons) == (False, None)
    named = {k: refused.value.extra[k] for k in ("memory_id", "version", "held_by")}
    assert named == {"memory_id": "pin-1", "version": 4, "held_by": "pin"}
    assert dry is not None and dry.memory_id == "pin-1"
    assert dry.next.endswith(refused.value.message)
    with review_policy.known({("o", "n"): NamespaceRules()}):
        assert await _guard_existing_row(None, pin, "", persons) == (False, None)
    for people_only, blocked in ((True, [_KEY]), (False, [])):
        state = _BulkWriteState(people_only=people_only)
        item = _BulkSetEntry(memory_key=_KEY, value=_OTHER, pinned=True)
        assert _bulk_skip_gate(item, sha256_value(_OTHER), state, None, persons) == people_only
        assert (state.skipped_protected, state.skipped_pinned) == (blocked, [])


async def test_an_entry_written_alone_meets_the_protection_of_the_row_it_would_replace() -> None:
    """An entry `memory.bulk_set` or `memory.import` writes alone meets the protection of
    the row it replaces before the pin: it is refused, and its dry run answers the refusal
    as a verdict that names the row and carries the refusal the batch's answer reads."""
    write, dry_run = _set(_OTHER), _set(_OTHER, dry_run=True)
    write._audited_as = dry_run._audited_as = "memory.bulk_set"
    head = _head(_PINNED, pinned=True)
    with review_policy.known(PEOPLE_ONLY):
        with pytest.raises(MemoryProtectedError) as refused:
            await _guard_existing_row(head, write, "", None)
        _, dry = await _guard_existing_row(head, dry_run, "", None)
    assert refused.value.extra["memory_id"] == "own-1"
    assert dry is not None and (dry.memory_id, dry.conflict_verdict) == ("own-1", "rejected")
    assert dry.next.endswith(refused.value.message)
    assert dry._refusal == refused.value.to_detail()


@pytest.mark.parametrize(
    ("sent", "fields", "own", "refused"),
    [
        (_OTHER, {"pinned": True}, {}, True),
        (_THIRD, {"pinned": True}, {}, False),
        (_THIRD, {}, {"tags": ["scope:session"]}, False),  # it keeps its own scope
        (_THIRD, {"tags": ["scope:session", "lineage:l1"]}, {}, True),
        (_THIRD, {"pinned": True, "ttl_seconds": 60}, {"expires_at": _PAST}, True),
        # Neither sends the pin it keeps, nor the second the scope.
        (_THIRD, {"ttl_seconds": 60}, {"valid_to": _PAST}, True),
        (_THIRD, {"ttl_seconds": 60}, {"tags": ["scope:session"], "expires_at": _PAST}, True),
        # A set leaves a head a person stands behind to its commit; a batch skips it.
        (_OTHER, {"pinned": True}, {"pinned_by": ""}, False),
    ],
    ids=[
        "new-text",
        "restated",
        "scope-kept",
        "new-scope",
        "expired",
        "ended",
        "expired-scope-kept",
        "a-persons-own",
    ],
)
@pytest.mark.pinned_holders
async def test_an_agents_own_pin_takes_no_new_text_or_scope_beside_a_persons_row(
    monkeypatch: pytest.MonkeyPatch,
    sent: str,
    fields: dict[str, Any],
    own: dict[str, Any],
    refused: bool,
) -> None:
    """A set and a batch entry over the agent's own pinned row are refused alike."""
    head = _head(_THIRD, **({"pinned": True, "pinned_by": "agent"} | own))
    held_scope = fact_scope.scope_id(head.tags, head.session_id)
    scope_id = "session|l1" if fields.get("tags") else held_scope
    persons = _holder(held_by="pin", scope_id=scope_id)

    async def holders(
        _ch: Any, _writer: Any, _keys: Any, scope_ids: Any, *, others: bool
    ) -> dict[tuple[str, str], PinnedHolder]:
        """The writer's own pinned row before the person's, but once it expired."""
        found = [persons]
        if not others and head.expires_at is None:
            found.append(_holder(own=True, scope_id=held_scope))
        return {(_KEY, h.scope_id): h for h in found if h.scope_id in scope_ids}

    monkeypatch.setattr(conflict_candidates, "pinned_key_holders", holders)
    monkeypatch.setattr(write, "get_client", lambda: None)
    again = _set(sent, **fields)
    with review_policy.known(PEOPLE_ONLY):
        holder = await write._key_holder(again, again.tags, None)
        if refused:
            with pytest.raises(MemoryProtectedError):
                await _guard_existing_row(head, again, "", holder)
        else:
            answer = await _guard_existing_row(head, again, "", holder)
            assert answer == (sent == _THIRD, None)
    state = await _batch(
        monkeypatch, {"value": sent, **fields}, stored=head, holder=persons, people_only=True
    )
    blocker = "pin-1" if refused else str(head.memory_id) if not head.pinned_by else ""
    assert (state.skipped_protected, state.skipped_pinned) == ([_KEY] * bool(blocker), [])
    assert {r.pinned_blocker_id for r in state.results} == {blocker}


@pytest.mark.pinned_holders
async def test_a_pinning_write_asks_for_another_identitys_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The writer's own pinned row would come first and hide it."""
    asked: list[bool] = []

    async def holders(*_: Any, others: bool) -> dict[tuple[str, str], PinnedHolder]:
        asked.append(others)
        return {}

    async def no_rows(*_: Any, **__: Any) -> dict[Any, Any]:
        return {}

    monkeypatch.setattr(conflict_candidates, "pinned_key_holders", holders)
    monkeypatch.setattr("server.memory.store.memory_rows_by_identity_keys", no_rows)
    await write._key_holder(_set(_OTHER, pinned=True), [], None)
    await write._key_holder(_set(_OTHER), [], None)
    assert asked == [True, False]
    batch = MemoryBulkSetInput(
        **_WRITER.model_dump(), entries=[{"memory_key": _KEY, "value": _OTHER, "pinned": True}]
    )
    await bulk_set._bulk_existing_lookup(None, batch, _BulkWriteState())
    assert asked[2:] == [True, True]


@pytest.mark.pinned_holders
async def test_a_batch_over_a_private_note_asks_for_the_pins_of_its_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The key's row keeps its team, so a pinned memory of no team is no pin of it."""
    note = _head(_THIRD, tags=["private-to:payments"])
    scope_id = fact_scope.scope_id(note.tags, note.session_id)
    pins = [_holder(), _holder(scope_id=scope_id)]

    async def holders(
        _ch: Any, _writer: Any, keys: Any, scope_ids: Any, **_: Any
    ) -> dict[tuple[str, str], PinnedHolder]:
        return {(k, h.scope_id): h for k in keys for h in pins if h.scope_id in scope_ids}

    async def stored(*_: Any, **__: Any) -> dict[Any, MemoryRow]:
        return {identity_key(note): note}

    monkeypatch.setattr(conflict_candidates, "pinned_key_holders", holders)
    monkeypatch.setattr("server.memory.store.memory_rows_by_identity_keys", stored)
    batch = MemoryBulkSetInput(
        **_WRITER.model_dump(), entries=[{"memory_key": _KEY, "value": _OTHER}]
    )
    for held in (pins[1], None):
        state = _BulkWriteState()
        await bulk_set._bulk_existing_lookup(None, batch, state)
        (entry,) = batch.entries
        assert _pinned_holder(state, entry, sha256_value(_OTHER), batch.session_id) == held
        pins = pins[:1]


async def test_under_postgres_the_policy_is_captured_before_the_guard_asks_for_the_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The commit takes the rule the guard read: one turned on after that read has to move a
    generation the commit holds."""
    order: list[str] = []

    async def generations(_org: str) -> dict[tuple[str, str], int]:
        order.append("policy")
        return {}

    async def fetched(*_: Any) -> tuple[None, None, None, Pair[Any], None]:
        return None, None, None, Pair(served=None, hidden=(), live=()), None

    async def guard(*_: Any) -> tuple[bool, None]:
        order.append("guard")
        raise LookupError

    monkeypatch.setattr(write.pg, "enabled", lambda: True)
    monkeypatch.setattr(pg_memory, "policy_generations", generations)
    monkeypatch.setattr(write, "_set_fetch_existing", fetched)
    monkeypatch.setattr(write, "_guard_existing_row", guard)
    monkeypatch.setattr(write, "get_client", lambda: None)
    with pytest.raises(LookupError):
        await write._memory_set_once(_set(_OTHER, pinned=True, dry_run=True))
    assert order == ["policy", "guard"]


@pytest.mark.pinned_holders
async def test_a_new_text_under_an_agents_own_pin_asks_who_else_holds_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[bool] = []

    async def holders(*_: Any, others: bool) -> dict[tuple[str, str], PinnedHolder]:
        asked.append(others)
        return {(_KEY, "everywhere"): _holder(held_by="pin")}

    monkeypatch.setattr(conflict_candidates, "pinned_key_holders", holders)
    head = _head(_THIRD, pinned=True, pinned_by="agent")
    row = build_memory_version_row(head, value=_OTHER, content_sha256=sha256_value(_OTHER))
    with review_policy.known(PEOPLE_ONLY), pytest.raises(MemoryProtectedError):
        await pin_guard.refuse_beside_pin(row, ch=None, head=head)
    assert asked == [True]


def test_bulk_entry_beside_another_agents_pin_is_skipped() -> None:
    def skipped(value: str, **entry: Any) -> _BulkWriteState | None:
        state = _BulkWriteState()
        item = _BulkSetEntry(memory_key=_KEY, value=value, **entry)
        return state if _bulk_skip_gate(item, sha256_value(value), state, None, _holder()) else None

    state = skipped(_OTHER)
    assert state is not None and state.skipped_pinned == [_KEY]
    (result,) = state.results
    assert (result.version, result.conflict_verdict) == (0, "pinned")
    assert result.pinned_blocker_id == "pin-1"
    assert skipped(_PINNED) is None and skipped(_OTHER, pinned=True) is None
    assert skipped(_OTHER, valid_to=_PAST) is None


async def _batch(
    monkeypatch: pytest.MonkeyPatch,
    *entries: dict[str, Any],
    stored: MemoryRow | None = None,
    verdicts: dict[int, ConflictResult] | None = None,
    holder: PinnedHolder | None = None,
    people_only: bool = False,
) -> _BulkWriteState:
    """The settled state of a memory.bulk_set of `entries` for one key, beside `holder`
    (`_holder()`) and over the writer's own `stored` row."""

    async def no_match(**_: Any) -> None:
        return None

    monkeypatch.setattr(blacklist_guard, "find_match", no_match)
    batch = MemoryBulkSetInput(
        **_WRITER.model_dump(),
        entries=[{"memory_key": _KEY, "memory_type": "semantic", **e} for e in entries],
    )
    holder = holder or _holder()
    state = _BulkWriteState(
        pinned_holders={(_KEY, holder.scope_id): holder}, people_only=people_only
    )
    if stored is not None:
        state.existing_rows = {_KEY: stored}
        state.existing_ids = {_KEY: stored.memory_id}
        state.existing_sha = {_KEY: stored.content_sha256}
        state.existing_pinned = {_KEY: bool(stored.pinned)}
    await _bulk_build_rows(batch, state, {})
    await _apply_verdicts(batch, state, [], verdicts or {})
    return state


@pytest.mark.parametrize("stored", [None, _head(_THIRD, pinned=True)], ids=["new", "over-a-pin"])
async def test_a_text_an_earlier_entry_pinned_is_unchanged_in_a_later_one(
    monkeypatch: pytest.MonkeyPatch, stored: MemoryRow | None
) -> None:
    state = await _batch(
        monkeypatch, {"value": _OTHER, "pinned": True}, {"value": _OTHER}, stored=stored
    )
    assert (state.skipped_pinned, state.skipped_unchanged) == ([], 1)
    assert [row["pinned"] for row in state.memory_rows] == [1]


async def test_a_batch_entry_meets_the_pin_over_what_landed_before_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The pinning entry is refused, so the same text after it has no pin of its own.
    rejected = ConflictResult(verdict="rejected", peers=[])
    kept_out = await _batch(
        monkeypatch,
        {"value": _OTHER, "pinned": True},
        {"value": _OTHER},
        {"value": _OTHER},
        verdicts={0: rejected},
    )
    # The row's own text stood beside the pin until the first entry replaced it.
    replaced = await _batch(
        monkeypatch, {"value": _PINNED}, {"value": _OTHER}, stored=_head(_OTHER)
    )
    for state, refused in ((kept_out, 2), (replaced, 1)):
        assert state.skipped_pinned == [_KEY] * refused
        assert {r.pinned_blocker_id for r in state.results[-refused:]} == {"pin-1"}
    assert kept_out.memory_rows == []
    assert [row["content_sha256"] for row in replaced.memory_rows] == [sha256_value(_PINNED)]


async def test_a_batch_entry_past_its_own_end_lands_beside_the_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = await _batch(monkeypatch, {"value": _OTHER, "valid_to": _PAST})
    assert (state.skipped_pinned, len(state.memory_rows)) == ([], 1)


@pytest.mark.parametrize(
    "first",
    [{"ttl_seconds": 3600}, {"valid_to": datetime.now(UTC) + timedelta(days=1)}],
    ids=["expires", "ends"],
)
async def test_a_later_entry_moves_the_expiry_of_a_text_the_batch_wrote_beside_the_pin(
    monkeypatch: pytest.MonkeyPatch, first: dict[str, Any]
) -> None:
    # The times of a row the batch built carry their zone, unlike a stored row's.
    state = await _batch(
        monkeypatch, {"value": _PINNED, **first}, {"value": _PINNED, "ttl_seconds": 7200}
    )
    assert state.skipped_pinned == []
    assert state.memory_rows[-1]["expires_at"] == state.now_utc + timedelta(seconds=7200)


# ---- the holder of a key and scope, in both stores -----------------------------------


def _rows() -> list[dict[str, Any]]:
    """Pinned rows of the key, and rows that hold it for no other writer."""
    now = naive_utc_now().replace(microsecond=0)
    shared = {"user_id": "-", "session_id": "-"}
    made: list[dict[str, Any]] = [
        {"agent": "first", "memory_id": 1, "version": 5, **shared},
        {"agent": "third", "memory_id": 2, "version": 7, "reach_removed": [_REMOVED]},
        {"agent": "first", "memory_id": 3, "version": 3, "tags": ["scope:session", "lineage:l1"]},
        {"agent": "a4", "memory_id": 4, "version": 9, "pinned": 0, **shared},
        {"agent": "a5", "memory_id": 5, "version": 9, "user_id": "bob"},
        {"agent": "a6", "memory_id": 6, "version": 9, "status": "superseded", **shared},
        {"agent": "a7", "memory_id": 7, "version": 9, "expires_at": now - timedelta(days=1)},
        {"agent": "a8", "memory_id": 8, "version": 9, "tombstoned_at": now, **shared},
        {"agent": "a9", "memory_id": 9, "version": 9, "memory_key": "another", **shared},
        {"agent": "ended", "memory_id": 10, "version": 9, "valid_to": now - timedelta(days=1)},
    ]
    return [
        build_first_version_row(
            {
                "org": "o",
                "namespace": "n",
                "user_id": "alice",
                "session_id": "s-1",
                "memory_key": _KEY,
                "memory_type": "semantic",
                "value": "v",
                "value_json": "{}",
                "content_sha256": sha256_value(row["agent"]),
                "actor": "",
                "source_class": "asserted",
                "confidence": 1.0,
                "pinned": 1,
                **row,
                "memory_id": f"00000000-0000-0000-0000-{row['memory_id']:012d}",
            },
            now=now,
        )
        for row in made
    ]


@pytest.fixture(params=["clickhouse", "postgres"])
def store(request: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """A store holding `_rows`: the ClickHouse statement on clickhouse-local, or the filter
    over the Postgres heads."""
    if request.param == "postgres":

        async def heads(_org: str, _ns: str, keys: Any, *, pinned: bool, **_: Any) -> list[Any]:
            return [
                r
                for r in _rows()
                if r["memory_key"] in keys and r["pinned"] >= pinned and not r["tombstoned_at"]
            ]

        monkeypatch.setattr(conflict_candidates.pg, "enabled", lambda: True)
        monkeypatch.setattr(pg_memory, "live_key_heads", heads)
        return None
    if CLICKHOUSE is None:
        pytest.skip("clickhouse binary not installed")
    return KeptCH(tmp_path, ddl("memory"))


@pytest.mark.pinned_holders
async def test_other_scope_key_passes(store: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    if store is not None:
        await store.insert("loom.memory", _rows())
    held = await pinned_key_holders(store, _WRITER, [_KEY], ["everywhere", "session|l1"])
    assert {scope: h.memory_id[-1] for (_, scope), h in held.items()} == {
        "everywhere": "2",  # the newest of the user's own and the shared
        "session|l1": "3",
    }
    assert await pinned_key_holders(store, _WRITER, [_KEY], ["session|l2"]) == {}
    # A shared write meets the shared pin alone, and the writer's own row comes first.
    shared = _WRITER.model_copy(update={"user_id": "-", "session_id": "-"})
    (holder,) = (await pinned_key_holders(store, shared, [_KEY], ["everywhere"])).values()
    assert (holder.memory_id[-1], holder.own) == ("1", False)
    own = _WRITER.model_copy(update={"agent": "first", "session_id": "-", "user_id": "-"})
    (holder,) = (await pinned_key_holders(store, own, [_KEY], ["everywhere"])).values()
    assert holder.own and holder.content_sha256 == sha256_value("first")
    # A row past its `valid_to` holds the key for its own writer alone.
    ended = _WRITER.model_copy(update={"agent": "ended", "session_id": "s-1"})
    (holder,) = (await pinned_key_holders(store, ended, [_KEY], ["everywhere"])).values()
    assert holder.own and holder.content_sha256 == sha256_value("ended")
    # What an agent's pinned text may not stand beside: another's row, never the writer's.
    held = await pinned_key_holders(store, own, [_KEY], ["everywhere"], others=True)
    assert held == {}
    # A row the caller's label scope leaves out holds its key too.
    monkeypatch.setattr(label_scope, "_loader", _hiding)
    held = await pinned_key_holders(store, _WRITER, [_KEY], ["everywhere", "session|l1"])
    assert {h.memory_id[-1]: h.hidden for h in held.values()} == {"2": True, "3": False}


@pytest.mark.pinned_holders
async def test_a_row_a_person_stands_behind_is_named_before_an_agents_newer_pin(
    store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _rows()[:2]
    rows[1]["pinned_by"] = "agent"  # the newer one
    if store is None:

        async def heads(*_: Any, **__: Any) -> list[Any]:
            return rows

        monkeypatch.setattr(pg_memory, "live_key_heads", heads)
    else:
        await store.insert("loom.memory", rows)
    (holder,) = (await pinned_key_holders(store, _WRITER, [_KEY], ["everywhere"])).values()
    assert (holder.memory_id[-1], holder.held_by, holder.version) == ("1", "pin", 5)
