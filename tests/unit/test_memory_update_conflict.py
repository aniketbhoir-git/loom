"""memory.update / update_by_id meet the namespace like memory.set.

The new value goes through check_on_commit BEFORE the version is written:
a pinned contradiction answers 409 and nothing lands; a conflict flags both
sides after the write; a restatement of another row is written as its
duplicate; a clear verdict resets a stale mark from the old value; the flag
off skips the check; the row's own key is excluded by the check itself.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi import HTTPException

from server.core.errors import PreconditionFailedError
from server.core.naming import shadow_of
from server.memory.api.models_crud import MemoryUpdateInput
from server.memory.app import conflicts as cf
from server.memory.app import handlers as mem_handlers
from server.memory.app import key_supersession as ks
from server.memory.app import restore as _restore_mod
from server.memory.app import stack as _stack_mod
from server.memory.app import update as update_mod
from server.memory.domain.conflicts import ConflictPeer, ConflictResult
from server.memory.domain.labels import Pair
from server.memory.store import MemoryRow, early_admission, key_write_lock, protection_gate
from server.memory.store import conflict_candidates as conflict_candidates

_NOW = datetime.now(UTC).replace(tzinfo=None)
_ID_A = "22222222-2222-2222-2222-222222222222"
_ID_P = "44444444-4444-4444-4444-444444444444"


def _row(**overrides: Any) -> MemoryRow:
    base: dict[str, Any] = {
        "memory_id": _ID_A,
        "org": "test",
        "namespace": "personal",
        "agent": "cursor",
        "user_id": "-",
        "session_id": "-",
        "memory_key": "deploy_day",
        "memory_type": "semantic",
        "value": "Deploys happen on Tuesday",
        "confidence": 0.8,
        "version": 100,
        "pinned": False,
        "created_at": _NOW - timedelta(days=30),
        "expires_at": None,
        "entities": [],
        "status": "conflicted",
        "conflict_with": [_ID_P],
    }
    base.update(overrides)
    return MemoryRow(**base)


def _peer(mid: str = _ID_P, pinned: bool = False) -> ConflictPeer:
    return ConflictPeer(
        memory_id=mid, memory_key="release_day", similarity=0.9, pinned=pinned, canonical="x"
    )


class _StubCH:
    def __init__(self) -> None:
        self.inserts: list[tuple[str, list[dict[str, Any]]]] = []
        self.head: MemoryRow | None = None

    async def insert(self, table: str, rows: list[dict[str, Any]], **_: Any) -> None:
        self.inserts.append((table, rows))

    async def query_all(self, sql: str, params: Any = None, **kwargs: Any) -> list[dict[str, Any]]:
        if "FROM loom.memory_refusals" in sql:
            return []
        if (
            "FROM loom.memory FINAL" in sql
            and "PREWHERE (org, namespace, agent, user_id, session_id, memory_key)" in sql
        ):
            return [self.head.model_dump()] if self.head is not None else []
        return [
            {
                "memory_id": _ID_A,
                "agent": "cursor",
                "user_id": "-",
                "session_id": "-",
                "version": 100,
                "status": "conflicted",
            }
        ]

    async def execute(self, *_: Any, **__: Any) -> None:
        return None


class _Calls:
    def __init__(self) -> None:
        self.check: list[dict[str, Any]] = []
        self.marked: list[dict[str, Any]] = []
        self.refined: list[dict[str, Any]] = []
        self.superseded: list[list[dict[str, Any]]] = []
        self.embedding_rows: list[dict[str, Any]] = []


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch):
    def _wire(verdict: ConflictResult, row: MemoryRow | None = None) -> tuple[_StubCH, _Calls]:
        ch, calls = _StubCH(), _Calls()
        row = row or _row()
        ch.head = row
        monkeypatch.setattr(mem_handlers, "get_client", lambda: ch)
        monkeypatch.setattr(_stack_mod, "get_client", lambda: ch)
        monkeypatch.setattr(_restore_mod, "get_client", lambda: ch)
        monkeypatch.setattr("server.memory.app.write.get_client", mem_handlers.get_client)
        monkeypatch.setattr("server.memory.app.update.get_client", mem_handlers.get_client)

        async def _get_by_id(memory_id: str, **_: Any) -> MemoryRow | None:
            return row if memory_id == row.memory_id else None

        monkeypatch.setattr("server.memory.store.get_by_id", _get_by_id)

        async def _namespaces_of_id(
            _org: str, memory_id: str, *, strong: bool, own_actor: str = ""
        ) -> list[str]:
            assert strong  # the update acts on the holder it finds
            return [row.namespace] if memory_id == row.memory_id else []

        monkeypatch.setattr("server.memory.store.namespaces_of_id", _namespaces_of_id)

        async def _enforce(**_: Any) -> None:
            return None

        monkeypatch.setattr("server.memory.app.blacklist_guard.enforce_on_insert", _enforce)

        async def _check(**kw: Any) -> ConflictResult:
            calls.check.append(kw)
            return verdict

        async def _mark(**kw: Any) -> str:
            calls.marked.append(kw)
            return "conflict"

        async def _refines(**kw: Any) -> None:
            calls.refined.append(kw)

        async def _supersede(*, new_rows: list[dict[str, Any]], **_: Any) -> int:
            calls.superseded.append(new_rows)
            return 0

        async def _emb_rows(rows: list[dict[str, Any]], **_: Any) -> None:
            calls.embedding_rows.extend(rows)

        async def _no_edges(*_: Any, **__: Any) -> None:
            return None

        # The new value's edges are the integration tests' to check.
        monkeypatch.setattr("server.memory.app.update.project_revised_edges", _no_edges)
        monkeypatch.setattr(cf, "check_on_commit", _check)
        monkeypatch.setattr(cf, "mark_peers_conflicted", _mark)
        monkeypatch.setattr(cf, "apply_refines", _refines)
        monkeypatch.setattr(ks, "supersede_same_key_rows", _supersede)
        monkeypatch.setattr("server.memory.store.insert_embedding_rows", _emb_rows)
        return ch, calls

    return _wire


def _input(**kw: Any) -> MemoryUpdateInput:
    base = {
        "org": "test",
        "namespace": "personal",
        "memory_key": "deploy_day",
        "value": "Deploys happen on Thursday",
    }
    base.update(kw)
    return MemoryUpdateInput(**base)


@pytest.mark.asyncio
async def test_clear_verdict_writes_an_active_version_and_resets_the_old_mark(wired) -> None:
    ch, calls = wired(ConflictResult(verdict="clear", peers=[]))
    out = await update_mod.handle_memory_update(_input())
    assert out.updated and out.conflict_verdict == "clear" and out.conflict_peers == 0
    assert out.duplicate_of == ""
    # The check saw the row's identity and key (own key excluded inside check_on_commit).
    kw = calls.check[0]
    assert kw["memory_key"] == "deploy_day" and kw["agent"] == "cursor"
    assert kw["namespace"] == "personal" and kw["new_value"] == '"Deploys happen on Thursday"'
    assert kw["new_embedding"], "the update's embedding is what the check compares"
    ((_, rows),) = ch.inserts
    assert rows[0]["status"] == "active" and rows[0]["conflict_with"] == []
    assert calls.embedding_rows[0]["status"] == "active"
    assert not calls.marked and not calls.refined
    # Same-key supersession ran with the value-carrying one-row batch, which carries what
    # the revision's stage is read from, and its ends.
    assert calls.superseded == [
        [
            {
                "memory_id": _ID_A,
                "memory_key": "deploy_day",
                "value": '"Deploys happen on Thursday"',
                "user_id": "-",
                "session_id": "-",
                "memory_type": "semantic",
                "tags": [],
                "pinned": False,
                "verification": "",
                "expires_at": None,
                "valid_to": None,
            }
        ]
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("landed", ["clear", "moved"])
async def test_a_conflict_the_mark_did_not_flag_answers_clear(
    wired, monkeypatch, landed: str
) -> None:
    # Nothing was flagged, so there is no conflict to report.
    wired(ConflictResult(verdict="conflict", peers=[_peer()]))

    # `clear`: every peer retired before the mark; `moved`: the new row did.
    async def _not_flagged(**_: Any) -> str:
        return landed

    monkeypatch.setattr(cf, "mark_peers_conflicted", _not_flagged)
    out = await update_mod.handle_memory_update(_input())
    assert out.updated and (out.conflict_verdict, out.conflict_peers) == ("clear", 0)


@pytest.mark.asyncio
async def test_conflict_verdict_flags_both_sides_after_the_write(wired) -> None:
    ch, calls = wired(ConflictResult(verdict="conflict", peers=[_peer()]))
    out = await update_mod.handle_memory_update(_input())
    assert out.updated and out.conflict_verdict == "conflict" and out.conflict_peers == 1
    assert ch.inserts, "the version is written before the marks"
    assert calls.marked == [
        {"org": "test", "new_memory_id": _ID_A, "peer_ids": [_ID_P], "namespace": "personal"}
    ]


_IDEA_TAGS = ["source:claude-code", "source_role:assistant"]


@pytest.mark.asyncio
async def test_an_undecided_revision_disputes_nothing(wired, monkeypatch) -> None:
    """A revision whose tags read undecided lands active and clear: no peer is flagged
    and its vector owes the conflict resolver no judgement."""
    from server.settings import settings

    monkeypatch.setattr(settings, "memory_conflict_resolver_enabled", True)
    ch, calls = wired(
        ConflictResult(verdict="conflict", peers=[_peer()], review=True),
        row=_row(memory_type="preference"),
    )
    out = await update_mod.handle_memory_update(_input(tags=_IDEA_TAGS))
    assert out.updated and (out.conflict_verdict, out.conflict_peers) == ("clear", 0)
    ((_, rows),) = ch.inserts
    assert (rows[0]["status"], rows[0]["conflict_with"]) == ("active", [])
    assert not calls.marked
    assert calls.embedding_rows[0].get("conflict_checked_at") is None


@pytest.mark.asyncio
async def test_a_distilled_event_revision_disputes_nothing(wired, monkeypatch) -> None:
    """A revision of an event a session's distillation wrote lands active and clear, and
    owes the conflict resolver no judgement."""
    from server.settings import settings

    monkeypatch.setattr(settings, "memory_conflict_resolver_enabled", True)
    ch, calls = wired(
        ConflictResult(verdict="conflict", peers=[_peer()], review=True),
        row=_row(source_trace="observe.extract:event:a>b"),
    )
    out = await update_mod.handle_memory_update(_input())
    assert out.updated and (out.conflict_verdict, out.conflict_peers) == ("clear", 0)
    ((_, rows),) = ch.inserts
    assert (rows[0]["status"], rows[0]["conflict_with"]) == ("active", [])
    assert not calls.marked
    assert calls.embedding_rows[0].get("conflict_checked_at") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("days", "ended"), [(-1, True), (1, False)])
async def test_a_revision_keeps_the_rows_end_in_its_check(
    wired, probes, days: int, ended: bool
) -> None:
    """A revision keeps `valid_to`, so one of a row whose validity ended is checked as a
    version no search serves and probes no restatement of the text it replaces; one of a row
    that ends later is judged as any other."""
    end = _NOW + timedelta(days=days)
    _, calls = wired(ConflictResult(verdict="clear", peers=[]), row=_row(valid_to=end))
    await update_mod.handle_memory_update(_input())
    assert [kw["ended"] for kw in calls.check] == [ended]
    assert len(probes) == (not ended)
    assert [row["valid_to"] for (row,) in calls.superseded] == [end]


@pytest.mark.asyncio
async def test_a_revived_rows_revision_is_judged_but_probes_no_replaced_value(
    wired, probes
) -> None:
    """The version clears the expiry, so a search serves it; none served the text it replaced."""
    expired = _row(expires_at=_NOW - timedelta(days=1))
    _, calls = wired(ConflictResult(verdict="clear", peers=[]), row=expired)
    await update_mod.handle_memory_update(_input(revive=True))
    assert [kw["ended"] for kw in calls.check] == [False]
    assert [row["expires_at"] for (row,) in calls.superseded] == [None]
    assert probes == []


@pytest.mark.asyncio
async def test_a_verified_idea_revised_in_its_tags_alone_still_disputes(wired, monkeypatch) -> None:
    """A person's attestation of the text the revision keeps still decides the row: its
    conflict stands, the peer is flagged and the resolver owes the pair a judgement."""
    from server.memory.store.conflict_resolver import OWED_MARK
    from server.settings import settings

    monkeypatch.setattr(settings, "memory_conflict_resolver_enabled", True)
    sha = update_mod._content_sha256("Deploys happen on Tuesday")
    verified = _row(
        memory_type="preference",
        status="active",
        conflict_with=[],
        tags=_IDEA_TAGS,
        content_sha256=sha,
        verified_by="human:alice",
        verified_sha256=sha,
    )
    ch, calls = wired(
        ConflictResult(verdict="conflict", peers=[_peer()], review=True), row=verified
    )
    out = await update_mod.handle_memory_update(_input(value=None, tags=[*_IDEA_TAGS, "ci"]))
    assert out.updated and (out.conflict_verdict, out.conflict_peers) == ("conflict", 1)
    assert [m["peer_ids"] for m in calls.marked] == [[_ID_P]]
    assert calls.embedding_rows[0]["conflict_checked_at"] == OWED_MARK
    # Same-key supersession reads the same stage.
    assert calls.superseded[0][0]["verification"] == "human"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "verdict",
    [
        ConflictResult(verdict="duplicate", peers=[_peer()], duplicate_of_id=_ID_P),
        ConflictResult(verdict="merge", peers=[_peer()], existing_memory_id=_ID_P),
    ],
    ids=["duplicate", "merge"],
)
@pytest.mark.parametrize(
    ("change", "status", "own_call", "stored"),
    [
        ({"value": None}, "active", False, "active"),
        ({"value": None}, "duplicate", False, "duplicate"),  # no read serves it
        ({"value": None}, "active", True, "duplicate"),  # the person's own call
        ({}, "active", False, "duplicate"),  # a new text: the commit refuses it as one
    ],
    ids=["served", "not-served", "own-call", "new-text"],
)
async def test_an_agents_new_tag_retires_no_memory_a_person_stands_behind(
    wired,
    monkeypatch,
    verdict: ConflictResult,
    change: dict[str, Any],
    status: str,
    own_call: bool,
    stored: str,
) -> None:
    """As in memory.set: the text was there before, so its near-duplicate changes nothing."""
    from server.settings import settings

    monkeypatch.setattr(type(settings), "auth_actually_required", lambda _self: True)
    monkeypatch.setattr(protection_gate, "_own_call", lambda: own_call)
    sha = update_mod._content_sha256("Deploys happen on Tuesday")
    ch, _ = wired(verdict, row=_row(status=status, pinned=True, content_sha256=sha))
    out = await update_mod.handle_memory_update(_input(tags=["ci"], **change))
    ((_, rows),) = ch.inserts
    assert (rows[0]["status"], rows[0]["tags"]) == (stored, ["ci"])
    kept = stored == "active"
    assert (out.conflict_verdict, out.duplicate_of) == (
        ("clear", "") if kept else (verdict.verdict, _ID_P)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("own_call", "level", "tags"),
    [(False, "", ["ci"]), (True, "high", ["ci", "sensitivity:high"])],
    ids=["agent", "own-call"],
)
async def test_an_agents_new_tag_keeps_the_level_of_a_memory_a_person_stands_behind(
    wired, monkeypatch, own_call: bool, level: str, tags: list[str]
) -> None:
    """A secret detected in the kept text would make the row `high`, which an agent may not."""
    from server.settings import settings

    monkeypatch.setattr(settings, "memory_sensitivity_autodetect", True)
    monkeypatch.setattr(type(settings), "auth_actually_required", lambda _self: True)
    monkeypatch.setattr(protection_gate, "_own_call", lambda: own_call)
    value = "The deploy token is " + "ghp_" + "a" * 36
    row = _row(
        value=value, status="active", pinned=True, content_sha256=update_mod._content_sha256(value)
    )
    ch, _ = wired(ConflictResult(verdict="clear", peers=[]), row=row)

    async def _no_vectors(*_: Any, **__: Any) -> int:
        return 0

    # A `high` row retires its vectors, which test_embedding_reemit.py covers.
    monkeypatch.setattr("server.memory.store.embeddings.retire_vectors_for_keys", _no_vectors)
    monkeypatch.setattr(update_mod, "fence_high", _no_vectors)
    await update_mod.handle_memory_update(_input(value=None, tags=["ci"]))
    ((_, rows),) = ch.inserts
    assert (rows[0]["sensitivity"], rows[0]["tags"]) == (level, tags)


@pytest.mark.asyncio
async def test_pinned_contradiction_answers_409_and_writes_nothing(wired) -> None:
    ch, calls = wired(
        ConflictResult(verdict="rejected", peers=[_peer(pinned=True)], pinned_blocker_id=_ID_P)
    )
    with pytest.raises(HTTPException) as ei:
        await update_mod.handle_memory_update(_input())
    assert ei.value.status_code == 409
    assert ei.value.detail["code"] == "PINNED_CONFLICT"
    assert ei.value.detail["pinned_blocker_id"] == _ID_P
    assert ei.value.detail["memory_id"] == _ID_A
    assert ch.inserts == [] and calls.embedding_rows == []
    assert not calls.superseded


@pytest.mark.asyncio
@pytest.mark.pinned_holders
async def test_a_new_text_for_a_key_another_row_pins_is_refused_before_it_is_embedded(
    wired, monkeypatch
) -> None:
    asked: list[Any] = []

    async def holders(
        _ch: Any, _writer: Any, keys: Any, scope_ids: Any, **_: Any
    ) -> dict[Any, Any]:
        asked.append((keys, scope_ids))
        pin = conflict_candidates.PinnedHolder("everywhere", _ID_P, "-", "-", "p" * 64, own=False)
        return {("deploy_day", "everywhere"): pin}

    monkeypatch.setattr(conflict_candidates, "pinned_key_holders", holders)
    ch, calls = wired(ConflictResult(verdict="clear", peers=[]))
    with pytest.raises(HTTPException) as refused:
        await update_mod.handle_memory_update(_input())
    assert refused.value.detail["pinned_blocker_id"] == _ID_P
    assert not ch.inserts and not calls.check  # the check takes the text's embedding
    # A retired head's new status is the conflict check's to give, so its text is asked about
    # after it, and once.
    asked.clear()
    ch, calls = wired(ConflictResult(verdict="clear", peers=[]), _row(status="superseded"))
    with pytest.raises(HTTPException):
        await update_mod.handle_memory_update(_input())
    assert not ch.inserts and calls.check and asked == [(["deploy_day"], ["everywhere"])]


@pytest.mark.asyncio
async def test_merge_and_duplicate_are_written_as_a_duplicate_of_the_other_row(wired) -> None:
    ch, calls = wired(ConflictResult(verdict="merge", peers=[_peer()], existing_memory_id=_ID_P))
    out = await update_mod.handle_memory_update(_input())
    assert out.updated and out.conflict_verdict == "merge" and out.duplicate_of == _ID_P
    ((_, rows),) = ch.inserts
    assert rows[0]["status"] == "duplicate" and rows[0]["duplicate_of"] == _ID_P
    assert calls.embedding_rows[0]["status"] == "duplicate"

    ch, calls = wired(ConflictResult(verdict="duplicate", peers=[_peer()], duplicate_of_id=_ID_P))
    out = await update_mod.handle_memory_update(_input())
    assert out.conflict_verdict == "duplicate" and out.duplicate_of == _ID_P
    assert ch.inserts[0][1][0]["status"] == "duplicate"


@pytest.mark.asyncio
async def test_refines_supersedes_the_refined_peers(wired) -> None:
    ch, calls = wired(ConflictResult(verdict="refines", peers=[_peer()], refined_peers=[_peer()]))
    out = await update_mod.handle_memory_update(_input())
    assert out.updated and out.conflict_verdict == "refines"
    assert ch.inserts[0][1][0]["status"] == "active"
    (kw,) = calls.refined
    assert kw["new_memory_id"] == _ID_A and kw["new_memory_key"] == "deploy_day"
    assert kw["namespace"] == "personal"
    assert not calls.marked


@pytest.mark.asyncio
async def test_non_searchable_type_has_nothing_to_compare(wired) -> None:
    ch, calls = wired(
        ConflictResult(verdict="conflict", peers=[_peer()]),
        row=_row(memory_type="episodic", status="active", conflict_with=[]),
    )
    out = await update_mod.handle_memory_update(_input())
    assert out.updated and out.conflict_verdict == "" and calls.check == []
    assert calls.embedding_rows == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored", "change", "written"),
    [
        # Another text is not the one the rule's run wrote.
        ("copy_rule:shared@3", {"value": "Deploys happen on Thursday"}, ""),
        # The same text, sent again or left out, is.
        ("copy_rule:shared@3", {"value": "Deploys happen on Tuesday"}, "copy_rule:shared@3"),
        ("copy_rule:shared@3", {"value": None, "tags": ["runbook"]}, "copy_rule:shared@3"),
        # A caller's trace says nothing about the text.
        ("ticket 12", {"value": "Deploys happen on Thursday"}, "ticket 12"),
    ],
)
async def test_another_text_drops_a_copy_rules_marker(
    wired, stored: str, change: dict[str, Any], written: str
) -> None:
    """Fails when a revision that holds another text still says a copy rule's run wrote
    it, or when one that keeps the text, or a caller's trace, loses the row's trace."""
    copy = _row(
        status="active",
        conflict_with=[],
        source_trace=stored,
        cross_promoted_from_namespace="notes",
    )
    ch, _calls = wired(ConflictResult(verdict="clear", peers=[]), row=copy)
    out = await update_mod.handle_memory_update(_input(**change))
    assert out.updated
    ((_, rows),) = ch.inserts
    # The lineage stays: the row is still the copy's.
    assert (rows[0]["source_trace"], rows[0]["cross_promoted_from_namespace"]) == (
        written,
        "notes",
    )


@pytest.mark.asyncio
async def test_update_by_id_reports_the_same_verdict(wired, monkeypatch) -> None:
    from server.memory.api.models_crud import MemoryUpdateByIdInput

    async def _in_scope(*_: Any, **__: Any) -> bool:
        return True

    monkeypatch.setattr("server.auth.authz.row_in_scope", _in_scope)
    ch, calls = wired(ConflictResult(verdict="conflict", peers=[_peer()]))
    out = await update_mod.handle_memory_update_by_id(
        MemoryUpdateByIdInput(org="test", memory_id=_ID_A, value="Deploys happen on Friday")
    )
    assert out.updated and out.conflict_verdict == "conflict" and out.conflict_peers == 1
    assert calls.marked[0]["new_memory_id"] == _ID_A


@pytest.mark.parametrize("op", ["memory.update", "memory.update_by_id"])
async def test_an_update_asks_whether_its_text_repeats_a_version_its_caller_is_not_served(
    wired, monkeypatch, op: str
) -> None:
    """Fails when an update of a labelled memory writes the text of the target's version, which
    the caller is not served, without the refusal any other text would get."""
    from server.memory.api.models_crud import MemoryUpdateByIdInput

    async def _in_scope(*_: Any, **__: Any) -> bool:
        return True

    class _Refused(Exception):
        pass

    hidden = _row(memory_id=_ID_P, value="Deploys happen on Friday", status="active")
    labelled = _row(namespace=shadow_of("personal"), status="active", conflict_with=[])

    async def _key_pair(*_: Any, **__: Any) -> Pair[MemoryRow]:
        return Pair(labelled, (hidden,), (labelled, hidden))

    async def _admit_early(row: Any, *_: Any, **__: Any) -> None:
        raise _Refused(row["value"])

    monkeypatch.setattr("server.auth.authz.row_in_scope", _in_scope)
    monkeypatch.setattr(update_mod.labels, "key_pair", _key_pair)
    monkeypatch.setattr(early_admission, "admit_early", _admit_early)

    async def send(value: str) -> list[Any]:
        ch, _calls = wired(ConflictResult(verdict="clear", peers=[]), labelled)
        if op == "memory.update":
            await update_mod.handle_memory_update(_input(value=value))
        else:
            by_id = MemoryUpdateByIdInput(org="test", memory_id=_ID_A, value=value)
            await update_mod.handle_memory_update_by_id(by_id)
        return [row for table, rows in ch.inserts if table == "loom.memory" for row in rows]

    with pytest.raises(_Refused, match="Friday"):
        await send(hidden.value)
    assert await send("Deploys happen on Thursday")


@pytest.mark.asyncio
async def test_an_update_is_judged_against_its_rows_user(wired, monkeypatch) -> None:
    from server.memory.api.models_crud import MemoryUpdateByIdInput

    async def _in_scope(*_: Any, **__: Any) -> bool:
        return True

    monkeypatch.setattr("server.auth.authz.row_in_scope", _in_scope)
    _ch, calls = wired(ConflictResult(verdict="clear", peers=[]), row=_row(user_id="alice"))
    await update_mod.handle_memory_update_by_id(
        MemoryUpdateByIdInput(org="test", memory_id=_ID_A, value="Deploys happen on Friday")
    )
    assert calls.check[0]["new_user_id"] == "alice"


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, Any]]]:
    """A pipeline of Loom's own writes, the key's lease free: the audit rows it leaves."""
    from server.memory.domain.provenance import pipeline_actor
    from server.observability import audit

    audited: list[dict[str, Any]] = []

    async def emit(**kw: Any) -> None:
        audited.append(kw)

    @contextlib.asynccontextmanager
    async def no_lease(*_key: str) -> AsyncIterator[None]:
        yield  # no Keeper here: the key's lease is free

    monkeypatch.setattr(audit, "emit", emit)
    monkeypatch.setattr(key_write_lock.key_write_locks, "hold", no_lease)
    with pipeline_actor("process:code_rename"):
        yield audited


async def _revise_as_pipeline(row: MemoryRow, **files: Any) -> Any:
    """The pipeline's revision of `row` as it read it: its text and its `files`."""
    from server.core.hashing import served_content_sha256

    return await update_mod.revise_as_pipeline(
        "test",
        "personal",
        _ID_A,
        "Deploys happen on Thursday",
        if_match_sha256=served_content_sha256(row.value),
        if_match_files=row.files,
        **files,
    )


@pytest.mark.asyncio
async def test_a_pipelines_revision_keeps_the_rows_writer_and_is_derived(wired, pipeline) -> None:
    """Loom's own revision of a row: the version stays its writer's (a member's right to
    their own row goes with `actor`) under the row's cap, what its writer asserted is
    `derived` on the row and its search document, the audit row names the pipeline, it
    lands only over the head it was planned for, and it retires no same-key row."""
    from server.core.hashing import served_content_sha256

    row = _row(actor="human:alice", source_class="asserted", status="active", char_limit=400)
    ch, calls = wired(ConflictResult(verdict="clear", peers=[]), row=row)
    planned_on = served_content_sha256(row.value)
    out = await _revise_as_pipeline(row)
    ((_, rows),) = ch.inserts
    with pytest.raises(HTTPException) as refused:
        await update_mod.revise_as_pipeline(
            "test",
            "personal",
            _ID_A,
            "Deploys happen on Friday",
            if_match_sha256="0" * 64,
            if_match_files=[],
        )
    missing = await update_mod.revise_as_pipeline(
        "test",
        "personal",
        _ID_P,
        "Deploys happen on Friday",
        if_match_sha256=planned_on,
        if_match_files=[],
    )
    assert out.updated and rows[0]["value"] == '"Deploys happen on Thursday"'
    assert (rows[0]["actor"], rows[0]["source_class"]) == ("human:alice", "derived")
    assert rows[0]["char_limit"] == 400
    assert calls.embedding_rows[0]["source_class"] == "derived"
    (event,) = pipeline
    assert (event["event_type"], event["actor"]) == ("memory.update_by_id", "process:code_rename")
    assert event["subject"]["source_class"] == "derived"
    assert refused.value.status_code == 409 and len(ch.inserts) == 1
    assert not missing.updated
    assert calls.superseded == []  # a caller's revision retires its key's older rows


@pytest.mark.asyncio
@pytest.mark.parametrize("source_class", ["external", "imported", "extracted", "observed", ""])
async def test_a_pipelines_revision_never_promotes_the_row(
    wired, pipeline, source_class: str
) -> None:
    """Only a downgrade: an `external` row is on probation until someone attests it and
    an `imported` one ranks below a statement, and a rename nobody read lifts neither.
    Every class but `asserted` is the row's own on the version, its search document and
    the audit row."""
    row = _row(actor="process:fetcher", source_class=source_class, status="active")
    ch, calls = wired(ConflictResult(verdict="clear", peers=[]), row=row)
    assert (await _revise_as_pipeline(row)).updated
    ((_, rows),) = ch.inserts
    assert (rows[0]["actor"], rows[0]["source_class"]) == ("process:fetcher", source_class)
    assert calls.embedding_rows[0]["source_class"] == source_class
    assert pipeline[0]["subject"]["source_class"] == source_class


_OWED = ConflictResult(verdict="clear", peers=[], review=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "verdict",
    [
        ConflictResult(verdict="duplicate", peers=[_peer()], duplicate_of_id=_ID_P),
        ConflictResult(verdict="merge", peers=[_peer()], existing_memory_id=_ID_P),
        ConflictResult(verdict="refines", peers=[_peer()], refined_peers=[_peer()]),
        ConflictResult(verdict="conflict", peers=[_peer()], review=True),
        ConflictResult(verdict="rejected", peers=[_peer(pinned=True)], pinned_blocker_id=_ID_P),
        _OWED,  # a peer the conflict resolver would judge the revision against
    ],
    ids=lambda v: "owed" if v is _OWED else v.verdict,
)
async def test_a_pipelines_revision_close_to_another_memory_is_refused(
    wired, pipeline, monkeypatch, verdict: ConflictResult
) -> None:
    """Nobody asked for the revision, so it does nothing a writer's own does to another
    row or to its own standing: not written as a duplicate, no peer flagged, superseded
    or queued for the resolver. Refused (409) with nothing written; the text stays."""
    from server.settings import settings

    # the resolver's queue is read only where the resolver runs
    monkeypatch.setattr(settings, "memory_conflict_resolver_enabled", verdict is _OWED)
    row = _row(actor="human:alice", source_class="asserted", status="active")
    ch, calls = wired(verdict, row=row)
    with pytest.raises((PreconditionFailedError, HTTPException)) as refused:
        await _revise_as_pipeline(row)
    assert refused.value.status_code == 409
    assert ch.inserts == [] and calls.embedding_rows == [] and pipeline == []
    assert not calls.marked and not calls.refined and not calls.superseded


_ACTIVE = {"actor": "human:alice", "source_class": "asserted", "status": "active"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("read", "since"),
    [
        ("active", {"pinned": True}),
        ("active", {"verified_by": "human:bob"}),
        # a service account's attestation of this text would be left stale
        ("active", {"verified_by": "process:ci"}),
        ("active", {"status": "superseded"}),
        ("active", {"status": "duplicate", "duplicate_of": _ID_P}),
        ("active", {"status": "conflicted"}),
        # flagged before the pipeline read it: a `clear` check would drop its side alone
        ("conflicted", {"status": "conflicted"}),
    ],
    ids=["pinned", "verified", "attested", "superseded", "duplicate", "flagged", "conflicted"],
)
async def test_a_pipelines_revision_is_refused_over_a_head_held_or_retired_since_it_was_read(
    wired, pipeline, monkeypatch, read: str, since: dict[str, Any]
) -> None:
    """A pin, an attestation and a status change leave the content hash as the pipeline
    read it, so the hash precondition passes: the head read under the key's lock is the
    one that decides. Refused (409) before the embedding call, with nothing written."""
    from server.core.hashing import served_content_sha256

    row = _row(**_ACTIVE | {"status": read})
    sha = served_content_sha256(row.value)
    attestation = {"verified_sha256": sha} if "verified_by" in since else {}
    ch, calls = wired(ConflictResult(verdict="clear", peers=[]), row=row)
    reads = iter([row, _row(**_ACTIVE | since | attestation)])

    async def get_by_id(memory_id: str, **_: Any) -> MemoryRow:
        return next(reads)  # the pipeline's read, then the write's under the lock

    monkeypatch.setattr("server.memory.store.get_by_id", get_by_id)
    with pytest.raises(PreconditionFailedError) as refused:
        await _revise_as_pipeline(row)
    assert refused.value.status_code == 409 and next(reads, None) is None
    assert ch.inserts == [] and calls.check == [] and calls.embedding_rows == []
    assert pipeline == []


@pytest.mark.asyncio
async def test_a_pipelines_revision_is_refused_over_a_head_whose_files_changed(
    wired, pipeline, monkeypatch
) -> None:
    """A write that keeps the text and changes `files` leaves the content hash as the
    pipeline read it. What the pipeline made from the files it read (the memory's code
    links) is of another head, and the `files` it gives would replace the writer's:
    refused (409) before the embedding call, with nothing written."""
    row = _row(**_ACTIVE, files=["src/io/reader.py"])
    ch, calls = wired(ConflictResult(verdict="clear", peers=[]), row=row)
    reads = iter([row, _row(**_ACTIVE, files=["src/io/reader.py", "docs/io.md"])])

    async def get_by_id(memory_id: str, **_: Any) -> MemoryRow:
        return next(reads)  # the pipeline's read, then the write's under the lock

    monkeypatch.setattr("server.memory.store.get_by_id", get_by_id)
    with pytest.raises(PreconditionFailedError) as refused:
        await _revise_as_pipeline(row, files=["src/io/read.py"])
    assert refused.value.status_code == 409 and next(reads, None) is None
    assert ch.inserts == [] and calls.check == [] and calls.embedding_rows == []
    assert pipeline == []


@pytest.mark.asyncio
async def test_a_pipelines_revision_writes_the_files_it_gives_over_those_it_read(
    wired, pipeline
) -> None:
    """Listed in another order, the files are the ones it read: the row takes the
    pipeline's. With none given, the row keeps its own."""
    row = _row(**_ACTIVE, files=["src/io/reader.py", "docs/io.md"])
    ch, _calls = wired(ConflictResult(verdict="clear", peers=[]), row=row)
    assert (await _revise_as_pipeline(row, files=["docs/io.md", "src/io/read.py"])).updated
    assert (await _revise_as_pipeline(row)).updated
    (_, swapped), (_, kept) = ch.inserts
    assert swapped[0]["files"] == ["docs/io.md", "src/io/read.py"]
    assert kept[0]["files"] == ["src/io/reader.py", "docs/io.md"]


@pytest.mark.asyncio
async def test_a_pipelines_revision_replaces_the_tags_only_when_it_gives_them(
    wired, pipeline
) -> None:
    row = _row(**_ACTIVE, tags=["ci", "decision:proposed"])
    ch, _calls = wired(ConflictResult(verdict="clear", peers=[]), row=row)
    assert (await _revise_as_pipeline(row, tags=["ci"])).updated
    assert (await _revise_as_pipeline(row)).updated
    (_, given), (_, kept) = ch.inserts
    assert (given[0]["tags"], kept[0]["tags"]) == (["ci"], ["ci", "decision:proposed"])


@pytest.mark.asyncio
async def test_owed_ok_writes_an_owed_revision_with_its_mark(wired, pipeline, monkeypatch) -> None:
    """A `clear` verdict the resolver owes a judgement is written with the mark on its
    vector row; a `conflict` is still refused (409), with nothing written."""
    from server.memory.store.conflict_resolver import OWED_MARK
    from server.settings import settings

    monkeypatch.setattr(settings, "memory_conflict_resolver_enabled", True)
    row = _row(**_ACTIVE)
    ch, calls = wired(_OWED, row=row)
    assert (await _revise_as_pipeline(row, owed_ok=True)).updated
    assert calls.embedding_rows[0]["conflict_checked_at"] == OWED_MARK and not calls.marked
    ch, calls = wired(ConflictResult(verdict="conflict", peers=[_peer()], review=True), row=row)
    with pytest.raises((PreconditionFailedError, HTTPException)) as refused:
        await _revise_as_pipeline(row, owed_ok=True)
    assert refused.value.status_code == 409 and ch.inserts == [] and not calls.marked


@pytest.mark.asyncio
async def test_adoption_lands_beside_resolver_band_peer(wired, pipeline, monkeypatch) -> None:
    """A capture's adoption runs the real revision and conflict check: beside a decided
    peer of the same type and another idea of the same writer, each at similarity 0.70,
    the idea disputes nothing and the peer is owed a judgement. One version lands `clear`
    with the owed mark on its vector row, and every column but the revised ones is the
    head's (the write-path rule)."""
    from server.memory.app import pipeline as mp
    from server.memory.app.pipeline_state import WorkflowState
    from server.memory.domain import memory_stage
    from server.memory.domain.provenance import pipeline_actor
    from server.memory.store.conflict_resolver import OWED_MARK
    from server.memory.store.rows import build_memory_version_row
    from server.settings import settings
    from tests.unit.test_conflict_stage import _row as _peer_row
    from tests.unit.test_conflict_stage import _RowsCH

    real_check = cf.check_on_commit
    idea_tags = ["source:claude-code", "decision", "decision:proposed", "source_role:assistant"]
    head = _row(
        **_ACTIVE | {"source_class": "extracted"},
        memory_type="decision",
        memory_key="ci_cache_redis_sidecar",
        value="Move CI caching to a Redis sidecar — floated by the assistant",
        tags=idea_tags,
        conflict_with=[],
    )
    ch, calls = wired(ConflictResult(verdict="clear", peers=[]), row=head)
    peers = _RowsCH(
        [
            _peer_row("rule", "CI caches build outputs in the Actions cache", 0.30),
            _peer_row("idea2", "Run the test job as four shards", 0.30, undecided=True),
        ]
    )

    async def threshold(*a: Any, **k: Any) -> float:
        return 0.85

    async def duplicate(*a: Any, **k: Any) -> float:
        return 0.97

    async def allow(*a: Any, **k: Any) -> dict[str, tuple[str, str]]:
        return {}

    async def policy(*a: Any, **k: Any) -> str:
        return "auto_reinforce"

    monkeypatch.setattr(cf, "check_on_commit", real_check)
    monkeypatch.setattr(cf, "get_client", lambda: peers)
    monkeypatch.setattr(cf, "_resolve_threshold", threshold)
    monkeypatch.setattr(cf, "_resolve_duplicate_threshold", duplicate)
    monkeypatch.setattr(cf, "_allowlisted_keys", allow)
    monkeypatch.setattr(cf, "namespace_conflict_policy", policy)
    monkeypatch.setattr(settings, "memory_conflict_resolver_enabled", True)
    monkeypatch.setattr(settings, "memory_conflict_resolver_min_similarity", 0.60)
    state = WorkflowState(
        org="test",
        namespace="personal",
        agent="cursor",
        messages=[{"role": "user", "content": "yes, move CI caching to the Redis sidecar"}],
        extra_tags=["source:claude-code"],
    )
    decision = "CI caching moves to a Redis sidecar."
    fact = {
        "key": "ci_cache",
        "value": decision,
        "tags": ["decision"],
        "source_message_indices": [0],
    }
    with pipeline_actor("human:alice"):
        assert await mp._adopt(state, [(fact, _ID_A)]) == []
    assert state.adopted == 1 and not calls.marked
    ((_, rows),) = ch.inserts
    assert calls.embedding_rows[0]["conflict_checked_at"] == OWED_MARK
    tags = memory_stage.adopted_tags(idea_tags, ["user"])
    assert (rows[0]["value"], rows[0]["tags"]) == (f'"{decision}"', tags)
    expected = build_memory_version_row(head)
    moved = {k for k in expected if rows[0][k] != expected[k]}
    assert moved <= {"value", "tags", "version", "content_sha256", "source_class", "updated_at"}


@pytest.mark.asyncio
async def test_an_attestation_of_an_earlier_text_holds_no_pipeline_revision(
    wired, pipeline
) -> None:
    """It binds nothing of the text as it is: a caller's own revision left it behind."""
    row = _row(**_ACTIVE, verified_by="process:ci", verified_sha256="0" * 64)
    ch, _calls = wired(ConflictResult(verdict="clear", peers=[]), row=row)
    assert (await _revise_as_pipeline(row)).updated and len(ch.inserts) == 1


def test_own_key_is_excluded_by_the_check_itself() -> None:
    """The row's earlier versions share its key; check_on_commit's candidate
    query excludes the caller's own key, so an update is never its own peer."""
    import inspect

    # The peer statement lives in `nearest_peer_rows`.
    # Stage A (`_peer_candidates_sql`) carries the exclusion.
    src = (
        inspect.getsource(cf.check_on_commit)
        + inspect.getsource(cf.nearest_peer_rows)
        + inspect.getsource(conflict_candidates._peer_candidates_sql)
    )
    assert "memory_key != {self_key:String}" in src


@pytest.mark.asyncio
async def test_embedding_mirror_keeps_provenance_and_attestation(wired) -> None:
    from server.core.hashing import sha256_value

    mentioned = _NOW - timedelta(days=3)
    # An external row: the mirror's source_class feeds memory.ask's unverified-external filter.
    ch, calls = wired(
        ConflictResult(verdict="clear", peers=[]),
        row=_row(source_class="external", mentioned_at=mentioned, status="active"),
    )
    await update_mod.handle_memory_update(_input())
    emb = calls.embedding_rows[0]
    assert emb["source_class"] == "external" and emb["verified"] == 0
    assert emb["mentioned_at"] == mentioned

    # An attestation that binds the written bytes (the same value re-written) stays live ...
    same = "Deploys happen on Tuesday"
    ch, calls = wired(
        ConflictResult(verdict="clear", peers=[]),
        row=_row(
            source_class="asserted",
            verified_by="human:alice",
            verified_sha256=sha256_value(same),
            content_sha256=sha256_value(same),
        ),
    )
    await update_mod.handle_memory_update(_input(value=same, tags=["ops"]))
    assert calls.embedding_rows[0]["verified"] == 1
    assert calls.embedding_rows[0]["source_class"] == "asserted"

    # ... and one over the old bytes is stale once the value changes.
    ch, calls = wired(
        ConflictResult(verdict="clear", peers=[]),
        row=_row(
            verified_by="human:alice",
            verified_sha256=sha256_value("Deploys happen on Tuesday"),
            content_sha256=sha256_value("Deploys happen on Tuesday"),
        ),
    )
    await update_mod.handle_memory_update(_input())
    assert calls.embedding_rows[0]["verified"] == 0


# ---- the restate probe: the replaced value's restatements (`restates`)


@pytest.fixture
def probes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, set[str]]]:
    """The restate probes the revision ran: (probe, the peers its own verdict named)."""
    from server.memory.app import restates

    seen: list[tuple[Any, set[str]]] = []

    async def read(probe: Any, verdict_peer_ids: Any) -> list[dict[str, Any]]:
        seen.append((probe, set(verdict_peer_ids)))
        return []

    monkeypatch.setattr(restates, "_read_restaters", read)
    return seen


class _CountingEmbedder:
    """One vector per text, each distinct; every provider request recorded."""

    dim = 3
    model_name = "counting"

    def __init__(self) -> None:
        self.requests: list[list[str]] = []

    async def embed_many(self, texts: list[str]) -> list[list[float]]:
        self.requests.append(list(texts))
        return [[float(len(self.requests)), float(i), 1.0] for i in range(len(texts))]

    async def embed(self, text: str) -> list[float]:
        return (await self.embed_many([text]))[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict", ["clear", "conflict"])
async def test_a_content_change_probes_the_replaced_value(
    wired, probes, monkeypatch, verdict: str
) -> None:
    embedder = _CountingEmbedder()
    monkeypatch.setattr(update_mod, "get_embedder", lambda: embedder)
    old = _row(status="active", conflict_with=[], content_sha256="sha-tuesday")
    peers = [_peer()] if verdict == "conflict" else []
    ch, calls = wired(ConflictResult(verdict=verdict, peers=peers), row=old)
    await update_mod.handle_memory_update(_input())
    # The replaced text rode the revision's one embed request, last.
    (request,) = embedder.requests
    assert len(request) == 3 and "Tuesday" in request[-1] and "Thursday" in request[0]
    ((probe, verdict_peers),) = probes
    assert (probe.successor_id, probe.successor_key) == (_ID_A, "deploy_day")
    assert probe.new_value == '"Deploys happen on Thursday"'
    assert probe.retired_sha == "sha-tuesday" and probe.retired_embedding == [1.0, 2.0, 1.0]
    assert probe.op == "memory.update"
    # A peer the revision's own verdict flagged is left to that verdict.
    assert verdict_peers == {p.memory_id for p in peers}


@pytest.mark.asyncio
async def test_the_probe_runs_beside_same_key_supersession(wired, monkeypatch) -> None:
    import asyncio

    from server.memory.app import restates

    events: list[str] = []

    async def read(*_: Any) -> list[dict[str, Any]]:
        events.append("probe>")
        await asyncio.sleep(0)
        events.append("probe<")
        return []

    async def supersede(**_: Any) -> int:
        events.append("supersede>")
        await asyncio.sleep(0)
        events.append("supersede<")
        return 0

    wired(ConflictResult(verdict="clear", peers=[]), row=_row(status="active"))
    monkeypatch.setattr(restates, "_read_restaters", read)
    monkeypatch.setattr(ks, "supersede_same_key_rows", supersede)
    await update_mod.handle_memory_update(_input())
    assert sorted(events[:2]) == ["probe>", "supersede>"]  # both started before either ended
    assert sorted(events[2:]) == ["probe<", "supersede<"]


@pytest.mark.asyncio
async def test_a_pipelines_revision_probes_nothing(wired, pipeline, probes, monkeypatch) -> None:
    embedder = _CountingEmbedder()
    monkeypatch.setattr(update_mod, "get_embedder", lambda: embedder)
    row = _row(status="active", conflict_with=[])
    wired(ConflictResult(verdict="clear", peers=[]), row=row)
    await _revise_as_pipeline(row)
    assert probes == []
    assert all("Tuesday" not in text for request in embedder.requests for text in request)


@pytest.mark.asyncio
async def test_an_undecided_revision_embeds_no_replaced_value(wired, probes, monkeypatch) -> None:
    """An undecided revision disputes nothing, so the text it replaces is not embedded."""
    embedder = _CountingEmbedder()
    monkeypatch.setattr(update_mod, "get_embedder", lambda: embedder)
    row = _row(memory_type="preference", status="active", conflict_with=[])
    wired(ConflictResult(verdict="clear", peers=[]), row=row)
    await update_mod.handle_memory_update(_input(tags=_IDEA_TAGS))
    assert probes == [] and embedder.requests
    assert all("Tuesday" not in text for request in embedder.requests for text in request)


@pytest.mark.asyncio
async def test_an_unchanged_value_probes_nothing(wired, probes, monkeypatch) -> None:
    embedder = _CountingEmbedder()
    monkeypatch.setattr(update_mod, "get_embedder", lambda: embedder)
    wired(ConflictResult(verdict="clear", peers=[]), row=_row(status="active"))
    await update_mod.handle_memory_update(_input(value="Deploys happen on Tuesday", tags=["ops"]))
    assert probes == []
    assert all(len(request) <= 2 for request in embedder.requests)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "verdict",
    [
        ConflictResult(verdict="merge", peers=[_peer()], existing_memory_id=_ID_P),
        ConflictResult(verdict="duplicate", peers=[_peer()], duplicate_of_id=_ID_P),
    ],
    ids=["merge", "duplicate"],
)
async def test_a_merge_or_duplicate_verdict_probes_nothing(
    wired, probes, verdict: ConflictResult
) -> None:
    wired(verdict, row=_row(status="active"))
    out = await update_mod.handle_memory_update(_input())
    assert out.duplicate_of == _ID_P and probes == []


@pytest.mark.asyncio
async def test_a_revision_of_a_shadow_row_is_judged_on_its_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when a revision of a row stored in the derived shadow reads its write config,
    or judges its peers, on the shadow's name: a shadow holds no configuration, and its
    peers are the target's rows and the shadow rows the request reads."""
    import asyncio

    from server.memory.domain.conflicts import WriteConfig

    configs: list[str] = []
    checks: list[str] = []

    def start(org: str, namespace: str, *_a: Any) -> Any:
        configs.append(namespace)
        fut = asyncio.get_running_loop().create_future()
        fut.set_result(WriteConfig())
        return fut

    async def check(**kw: Any) -> ConflictResult:
        checks.append(kw["namespace"])
        return ConflictResult(verdict="clear", peers=[])

    monkeypatch.setattr(cf, "start_write_config", start)
    monkeypatch.setattr(cf, "check_on_commit", check)
    row = _row(namespace="personal~derived", status="active", conflict_with=[])
    cfg_task = update_mod._cf_start_write_config("test", row, True)
    await update_mod.row_verdict(
        row,
        serialized_value='"v"',
        tags=[],
        embedding=[0.1],
        cfg_task=cfg_task,
        op="memory.update_by_id",
        undecided=False,
        ended=False,
    )
    assert (configs, checks) == (["personal"], ["personal"])
