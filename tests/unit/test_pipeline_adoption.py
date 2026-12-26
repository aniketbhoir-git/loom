"""A user turn that decides a stored undecided memory adopts it.

The verifier lists the decision under Part D against the stored idea its writer floated
earlier; `_route_decides` lets one decision per row adopt it, and `_step_bulk_write`
writes a new version of that row (`revise_as_pipeline(..., owed_ok=True)`) before
anything else. A decision that does not adopt is written as a new fact or keeps the
verdict it had without the listing, never skipped. The store, the verifier model and the
write are stand-ins; the revision itself runs for real in
`test_adoption_lands_beside_resolver_band_peer`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import pytest

from server.core import pg_lease
from server.core.errors import PreconditionFailedError
from server.llm.client import LLMResult
from server.memory.api.models_bulk import MemorySetFromMessagesInput, _BulkSetEntry
from server.memory.api.models_crud import MemoryUpdateByIdOutput
from server.memory.app import durability_verifier as dv
from server.memory.app import pipeline as mp
from server.memory.app.pipeline_state import WorkflowState
from server.memory.domain import memory_stage
from server.memory.domain.provenance import pipeline_actor
from server.memory.domain.review_policy import NamespaceRules
from server.memory.store import MemoryRow

CODING = "source:claude-code"
ME = "human:alice"
TEAMMATE = "human:bob"
REPLAY = "process:extraction-worker"  # a deferred capture's writer: not a person
_NOW = datetime.now(UTC).replace(tzinfo=None)
_PAD = " The CI job restores node_modules and the build cache on every run." * 6

MESSAGES = [
    {"role": "assistant", "content": "One option: move CI caching to a Redis sidecar." + _PAD},
    {"role": "user", "content": "ok, do the Redis sidecar for CI caching now." + _PAD},
    {"role": "assistant", "content": "Wired the sidecar into the pipeline." + _PAD},
    {"role": "user", "content": "actually no, keep the Actions cache, skip the sidecar." + _PAD},
]
assert sum(len(m["content"]) for m in MESSAGES) > 1200  # a plugin window: no existing memories


def _head(memory_id: str, key: str, value: str, tags: list[str], **kw: Any) -> MemoryRow:
    base: dict[str, Any] = {
        "memory_id": memory_id,
        "org": "o",
        "namespace": "n",
        "agent": "a",
        "user_id": "-",
        "session_id": "s0",
        "memory_key": key,
        "memory_type": "decision",
        "value": value,
        "confidence": 0.8,
        "version": 100,
        "pinned": False,
        "created_at": _NOW - timedelta(days=3),
        "expires_at": None,
        "entities": [],
        "status": "active",
        "tags": tags,
        "actor": ME,
        "source_class": "extracted",
    }
    base.update(kw)
    return MemoryRow(**base)


IDEA_TAGS = [CODING, "repo:r1", "decision", "decision:proposed", "source_role:assistant"]
IDEA = _head(
    "11111111-1111-1111-1111-111111111111",
    "ci_cache_redis_sidecar",
    "Move CI caching to a Redis sidecar — floated by the assistant",
    IDEA_TAGS,
)
IDEA2 = _head(
    "22222222-2222-2222-2222-222222222222",
    "ci_test_shards",
    "Run the test job as four shards — floated by the assistant",
    IDEA_TAGS,
)
DECIDED = _head(
    "33333333-3333-3333-3333-333333333333",
    "ci_cache_store",
    "CI caches dependencies with the Actions cache.",
    [CODING, "repo:r1", "decision", "source_role:user"],
)
NEAR = [IDEA, DECIDED, IDEA2]  # S0, S1, S2 for every fact

ACCEPT = {
    "key": "ci_cache_sidecar",
    "value": "CI caching moves to a Redis sidecar.",
    "tags": ["decision"],
    "source_message_indices": [1],
}
REJECT = {
    "key": "ci_cache_sidecar_rejected",
    "value": "CI caching stays on the Actions cache; the Redis sidecar is rejected.",
    "tags": ["decision"],
    "source_message_indices": [3],
}
SAID_BY_ASSISTANT = {
    "key": "ci_cache_sidecar_option",
    "value": "A Redis sidecar is an option for CI caching.",
    "tags": [],
    "source_message_indices": [0],
}


class _Verifier:
    provider = "scripted"
    model = "scripted-model"

    def __init__(self, answer: dict[str, Any]) -> None:
        self.answer = answer
        self.calls: list[str] = []

    async def complete(self, system, user, max_tokens=1024, response_format=None):
        self.calls.append(user)
        return LLMResult(
            text=json.dumps(self.answer), tokens_in=10, tokens_out=5, provider="p", model="m"
        )


def _answer(
    n: int,
    *,
    drop: Sequence[int] = (),
    superseded: Sequence[tuple[int, int]] = (),
    decides: Sequence[tuple[int, int]] = (),
    stored: Sequence[tuple[int, int]] = (),
) -> dict[str, Any]:
    return {
        "verdicts": [{"i": i, "keep": i not in drop, "why": "w"} for i in range(n)],
        "same_claim": [],
        "superseded": [{"old": o, "new": w} for o, w in superseded],
        "stored": [{"i": i, "s": s} for i, s in stored],
        "decides": [{"i": i, "s": f"S{s}"} for i, s in decides],
    }


class _World:
    """The store, the verifier and the write, in memory. `revise` answers each adoption:
    an output, or an exception to raise."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        answer: dict[str, Any],
        rows: list[MemoryRow] = NEAR,
        *,
        review_rule: bool | Exception = False,
    ) -> None:
        self.rows = list(rows)
        self.heads = {str(r.memory_id): r for r in rows}
        self.verifier = _Verifier(answer)
        self.revisions: list[dict[str, Any]] = []
        self.revise: MemoryUpdateByIdOutput | Exception = MemoryUpdateByIdOutput(
            updated=True, new_version=101
        )
        self.written: list[_BulkSetEntry] = []
        self.reinforced: list[str] = []
        self.drops: list[tuple[str, str, int]] = []
        self.review_reads = 0

        async def near(state: WorkflowState, facts: list[dict[str, Any]]) -> list[list[Any]]:
            return [list(self.rows) for _ in facts]

        async def get_by_id(memory_id: str, **_kw: Any) -> MemoryRow | None:
            return self.heads.get(memory_id)

        async def revise(org: str, namespace: str, memory_id: str, value: str, **kw: Any):
            self.revisions.append({"memory_id": memory_id, "value": value, **kw})
            if isinstance(self.revise, Exception):
                raise self.revise
            return self.revise

        async def write(state: WorkflowState, entries: list[_BulkSetEntry]) -> None:
            self.written.extend(entries)

        async def usage(**kw: Any) -> None:
            self.reinforced.append(kw["memory_id"])

        def drop(org: str, namespace: str, stage: str, reason: str, *, n: int = 1, **_: Any):
            self.drops.append((stage, reason, n))

        async def policy(state: WorkflowState) -> str:
            return "auto_reinforce"

        async def rule_of(
            ch: Any, org: str, namespace: str
        ) -> dict[tuple[str, str], NamespaceRules]:
            self.review_reads += 1
            if isinstance(review_rule, Exception):
                raise review_rule
            return {(org, namespace): NamespaceRules(review="hold" if review_rule else "")}

        async def no_home(*_a: Any, **_kw: Any) -> None:
            return None

        monkeypatch.setattr(mp, "_verify_clients", lambda state: [self.verifier])
        monkeypatch.setattr(mp, "_stored_neighbours", near)
        monkeypatch.setattr(mp, "_write_entries", write)
        monkeypatch.setattr(mp, "_conflict_policy", policy)
        monkeypatch.setattr("server.memory.store.get_by_id", get_by_id)
        monkeypatch.setattr("server.memory.app.update.revise_as_pipeline", revise)
        monkeypatch.setattr("server.memory.store.usage.record_usage_event", usage)
        monkeypatch.setattr("server.memory.app.drops.record_drop", drop)
        monkeypatch.setattr("server.memory.store.review_gate.rule_of", rule_of)
        # The capturing person keeps no private notes, so no fact repeats one.
        monkeypatch.setattr("server.memory.app.private_notes.home_of", no_home)
        monkeypatch.setattr("server.core.ch.get_client", lambda: None)

    async def capture(
        self,
        *facts: dict[str, Any],
        session_id: str = "-",
        actor: str = ME,
        extra_tags: Sequence[str] = (CODING, "repo:r1"),
        extraction_instructions: str = "",
        propose: bool = False,
        source_class: str | None = None,
    ) -> WorkflowState:
        """Run the verifier step and the write over `facts` as `actor`."""
        state = WorkflowState(
            propose=propose,
            source_class=source_class,
            org="o",
            namespace="n",
            agent="a",
            user_id="-",
            session_id=session_id,
            messages=[dict(m) for m in MESSAGES],
            extra_tags=list(extra_tags),
            extraction_instructions=extraction_instructions,
            extracted_facts=[dict(f) for f in facts],
        )
        with pipeline_actor(actor):
            await mp._step_verify_durable(state, {})
            await mp._step_bulk_write(state, {})
        return state

    def written_keys(self) -> list[str]:
        return [e.memory_key for e in self.written]


# --- adoption --------------------------------------------------------------------------


async def test_a_users_decision_adopts_its_writers_idea(monkeypatch: pytest.MonkeyPatch) -> None:
    """One revision of the idea's row: the decision as its value, the idea's tags without
    `decision:proposed`, its roles joined with the user's, over the head as read, with
    the owed mark allowed. The decision is not written as a new row, and the verifier was
    shown the speaker and which stored row is undecided."""
    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]))
    state = await world.capture(ACCEPT)
    (revision,) = world.revisions
    assert revision["memory_id"] == str(IDEA.memory_id)
    assert revision["value"] == ACCEPT["value"]
    assert revision["tags"] == memory_stage.adopted_tags(IDEA.tags, ["user"])
    assert "decision:proposed" not in revision["tags"]
    assert revision["owed_ok"] is True
    assert revision["if_match_files"] == []
    assert state.adopted == 1 and world.written == []
    assert state.adopted_links == [(IDEA.memory_key, str(IDEA.memory_id), ACCEPT)]
    assert not world.drops and not world.reinforced
    (shown,) = world.verifier.calls
    assert "0. [user] (ci_cache_sidecar)" in shown
    assert "Undecided (floated earlier, decided by no one): S0, S2" in shown


async def test_a_rejection_is_adopted_the_same_way(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]))
    state = await world.capture(REJECT)
    assert [r["value"] for r in world.revisions] == [REJECT["value"]]
    assert state.adopted == 1 and world.written == []


async def test_a_yes_to_the_assistants_question_adopts(monkeypatch: pytest.MonkeyPatch) -> None:
    """The agent asks about the idea and the user answers "yes": the decision cites both
    turns, is shown `[mixed]`, and adopts the idea with the roles of both turns."""
    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]))
    yes = dict(ACCEPT, source_message_indices=[0, 1])
    state = await world.capture(yes)
    (revision,) = world.revisions
    assert revision["value"] == yes["value"]
    assert revision["tags"] == memory_stage.adopted_tags(IDEA.tags, ["assistant", "user"])
    assert state.adopted == 1 and world.written == []
    assert "0. [mixed] (ci_cache_sidecar)" in world.verifier.calls[0]


async def test_a_trajectory_replay_is_shown_no_idea_and_adopts_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An observation replay runs under the writer of the plugin's captures, but its turns
    are tool actions: no fact is shown a speaker, no stored row is named undecided, and a
    listing writes the fact and reinforces nothing."""
    from server.memory.app.trajectory_notes import TRAJECTORY_EXTRACTION_INSTRUCTIONS

    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]))
    state = await world.capture(
        ACCEPT,
        extra_tags=["crystallized", "from_observation"],
        extraction_instructions=TRAJECTORY_EXTRACTION_INSTRUCTIONS,
    )
    (shown,) = world.verifier.calls
    assert "Undecided (floated earlier" not in shown and "[user]" not in shown
    assert world.revisions == [] and state.adopted == 0 and not state.adopting
    assert world.written_keys() == [ACCEPT["key"]] and world.reinforced == []


async def test_source_role_never_reaches_a_written_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _World(monkeypatch, _answer(2, decides=[(1, 0)]))
    state = await world.capture(SAID_BY_ASSISTANT, ACCEPT)
    assert world.written_keys() == [SAID_BY_ASSISTANT["key"]]
    assert state.adopting and all("source_role" not in f for f, _ in state.adopting)
    assert all("source_role" not in f for f in state.extracted_facts)
    assert all("source_role" not in f for _, _, f in state.adopted_links)


@pytest.mark.parametrize(
    ("outcome", "reason"),
    [
        (PreconditionFailedError("the revised text is close to another memory's"), "refused"),
        (Exception(), "failed"),
    ],
)
async def test_a_refused_or_failed_adoption_writes_the_decision(
    monkeypatch: pytest.MonkeyPatch, outcome: Exception, reason: str
) -> None:
    """A 409 (or a 422, a 423) is `refused`, anything else `failed`; either way the
    decision is written as a new fact, and the error goes no further."""
    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]))
    world.revise = outcome
    state = await world.capture(ACCEPT)
    assert len(world.revisions) == 1 and state.adopted == 0
    assert world.written_keys() == [ACCEPT["key"]]
    assert ("extract.adopt", reason, 1) in world.drops


async def test_a_char_limit_refusal_writes_the_decision(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import HTTPException

    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]))
    world.revise = HTTPException(status_code=422, detail={"code": "CHAR_LIMIT_EXCEEDED"})
    state = await world.capture(ACCEPT)
    assert state.adopted == 0 and world.written_keys() == [ACCEPT["key"]]
    assert ("extract.adopt", "refused", 1) in world.drops


@pytest.mark.parametrize("reread", ["landed", "unread"])
async def test_a_revision_that_raised_after_its_version_landed_is_adopted(
    monkeypatch: pytest.MonkeyPatch, reread: str
) -> None:
    """On ClickHouse the version row is in before the embedding insert or the edges raise:
    the head read again is newer and decided, so the decision is not written twice. When
    that read fails too, the decision is written as a new fact."""
    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]))
    reads = 0

    async def revise(org: str, namespace: str, memory_id: str, value: str, **kw: Any):
        world.revisions.append({"memory_id": memory_id, "value": value, **kw})
        world.heads[memory_id] = IDEA.model_copy(
            update={"value": value, "tags": kw["tags"], "version": IDEA.version + 1}
        )
        raise RuntimeError("embedding insert failed")

    async def get_by_id(memory_id: str, **_kw: Any) -> MemoryRow | None:
        nonlocal reads
        reads += 1
        if reads > 1 and reread == "unread":
            raise RuntimeError("ClickHouse unreachable")
        return world.heads.get(memory_id)

    monkeypatch.setattr("server.memory.app.update.revise_as_pipeline", revise)
    monkeypatch.setattr("server.memory.store.get_by_id", get_by_id)
    state = await world.capture(ACCEPT)
    assert len(world.revisions) == 1 and reads == 2
    if reread == "landed":
        assert state.adopted == 1 and world.written == []
        assert state.adopted_links[0][:2] == (IDEA.memory_key, str(IDEA.memory_id))
        assert not world.drops
    else:
        assert state.adopted == 0 and world.written_keys() == [ACCEPT["key"]]
        assert ("extract.adopt", "failed", 1) in world.drops


async def test_publication_pending_counts_adopted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Committed under the Postgres authority: adopted, and never written a second time."""
    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]))
    world.revise = pg_lease.PublicationPending()
    state = await world.capture(ACCEPT)
    assert state.adopted == 1 and world.written == []
    assert state.adopted_links[0][:2] == (IDEA.memory_key, str(IDEA.memory_id))


async def test_head_gone_writes_fact(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]))
    world.revise = MemoryUpdateByIdOutput(updated=False)
    state = await world.capture(ACCEPT)
    assert state.adopted == 0 and world.written_keys() == [ACCEPT["key"]]


@pytest.mark.parametrize(
    "head",
    [
        IDEA.model_copy(update={"lock_mode": "read_only"}),  # locked
        IDEA.model_copy(update={"pinned": True}),  # decided since the verifier read it
        IDEA.model_copy(update={"actor": TEAMMATE}),  # another writer's, as read now
        None,  # gone
    ],
    ids=["locked", "decided", "teammate", "gone"],
)
async def test_locked_head_writes_fact(
    monkeypatch: pytest.MonkeyPatch, head: MemoryRow | None
) -> None:
    """The head is read again before the revision: a locked, decided, other writer's or
    missing head is not revised, and the decision is written as a new fact."""
    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]))
    world.heads[str(IDEA.memory_id)] = head  # type: ignore[assignment]
    state = await world.capture(ACCEPT)
    assert world.revisions == [] and state.adopted == 0
    assert world.written_keys() == [ACCEPT["key"]]


async def test_another_writers_idea_is_never_adopted(monkeypatch: pytest.MonkeyPatch) -> None:
    """A teammate's idea in a shared namespace is not marked undecided to the verifier,
    so its listing is ignored and the decision is written as a new fact."""
    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]))
    state = await world.capture(ACCEPT, actor=TEAMMATE)
    assert world.revisions == [] and state.adopted == 0 and not state.adopting
    assert world.written_keys() == [ACCEPT["key"]]
    assert "decided by no one" not in world.verifier.calls[0]


@pytest.mark.parametrize("rule", [True, RuntimeError("rule unreadable")], ids=["on", "unread"])
async def test_the_review_rule_or_its_failed_read_writes_the_decision(
    monkeypatch: pytest.MonkeyPatch, rule: bool | Exception
) -> None:
    """A namespace that holds writes for review adopts nothing, nor does one whose rule
    could not be read: the decision is written, and the rule decides it as any write.
    The rule covers a writer that is not a person, such as a deferred capture's."""
    rows = [r.model_copy(update={"actor": REPLAY}) for r in NEAR]
    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]), rows, review_rule=rule)
    state = await world.capture(ACCEPT, actor=REPLAY)
    assert world.review_reads == 1 and world.revisions == [] and state.adopted == 0
    assert world.written_keys() == [ACCEPT["key"]]


async def test_the_review_rule_is_not_read_for_a_session_scoped_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [r.model_copy(update={"actor": REPLAY}) for r in NEAR]
    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]), rows, review_rule=True)
    state = await world.capture(ACCEPT, session_id="s1", actor=REPLAY)
    assert world.review_reads == 0 and state.adopted == 1


async def test_a_capture_held_for_review_adopts_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails when a capture sent with `proposed` revises the stored idea: the revision
    would serve the decision before its writer kept it. The decision is written, as a
    waiting fact, and the review rule is not read."""
    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]))
    state = await world.capture(ACCEPT, session_id="s1", propose=True)
    assert world.revisions == [] and state.adopted == 0 and world.review_reads == 0
    assert world.written_keys() == [ACCEPT["key"]]


async def test_an_imported_decision_adopts_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails when a decision from an imported window (`source_class` `imported`) revises
    the stored idea: the new version would keep the idea's `extracted` class and tags,
    so text from the imported turns would be stored as the writer's own, without the
    import's tags. The decision is written as a new fact that carries `imported`."""
    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]))
    state = await world.capture(ACCEPT, session_id="s1", source_class="imported")
    assert world.revisions == [] and state.adopted == 0 and world.review_reads == 0
    assert [(e.memory_key, e.source_class) for e in world.written] == [(ACCEPT["key"], "imported")]


async def test_the_review_rule_does_not_hold_a_persons_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The namespace's rules are read, since a writer-proposals rule can hold a person who
    is not its admin (`review_gate.rule_for`); the review rule alone holds no person."""
    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]), review_rule=True)
    state = await world.capture(ACCEPT)
    assert world.review_reads == 1 and state.adopted == 1


async def test_an_assistant_restatement_of_its_idea_never_adopts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Listed against the idea and said by the assistant alone: a restatement, dropped
    `already_stored` and the idea reinforced, as a Part C listing is."""
    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]))
    state = await world.capture(SAID_BY_ASSISTANT)
    assert world.revisions == [] and state.adopted == 0 and world.written == []
    assert world.reinforced == [str(IDEA.memory_id)]
    assert ("extract.verify", "already_stored", 1) in world.drops


@pytest.mark.parametrize(
    ("fact", "written"),
    [
        # Its speaker unknown: the verdict it had without the listing, here a keep.
        (dict(ACCEPT, source_message_indices=[]), True),
        # The user floating the idea again: an option, a restatement.
        (dict(SAID_BY_ASSISTANT, source_message_indices=[1], stage="proposed"), False),
    ],
    ids=["uncited", "option"],
)
async def test_a_listed_fact_that_cannot_adopt_restates_only_as_an_option_or_the_assistant(
    monkeypatch: pytest.MonkeyPatch, fact: dict[str, Any], written: bool
) -> None:
    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]))
    state = await world.capture(fact)
    assert world.revisions == [] and state.adopted == 0
    if written:
        assert world.written_keys() == [fact["key"]] and world.reinforced == []
        assert not any(reason == "already_stored" for _, reason, _ in world.drops)
    else:
        assert world.written == [] and world.reinforced == [str(IDEA.memory_id)]
        assert ("extract.verify", "already_stored", 1) in world.drops


async def test_a_replayed_capture_adopts_nothing_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replayed after the adoption, the row reads decided: the listing is ignored, the
    verifier is not told the row is undecided, and nothing is revised again."""
    adopted = IDEA.model_copy(
        update={"value": ACCEPT["value"], "tags": memory_stage.adopted_tags(IDEA.tags)}
    )
    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]), rows=[adopted, DECIDED])
    state = await world.capture(ACCEPT)
    assert world.revisions == [] and state.adopted == 0
    assert "decided by no one" not in world.verifier.calls[0]


async def test_no_verifier_adopts_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]))
    monkeypatch.setattr(mp, "_verify_clients", lambda state: [])
    state = await world.capture(ACCEPT)
    assert world.revisions == [] and state.adopted == 0
    assert world.written_keys() == [ACCEPT["key"]]


# --- one adopter per row ---------------------------------------------------------------


def _decides(fact: dict[str, Any], memory_id: str = str(IDEA.memory_id), **kw: Any) -> dv.Decides:
    return dv.Decides(
        fact, memory_id, inherited=kw.get("inherited", False), fallback=kw.get("fallback")
    )


def _state() -> WorkflowState:
    return WorkflowState(
        org="o",
        namespace="n",
        agent="a",
        messages=[dict(m) for m in MESSAGES],
        extra_tags=[CODING],
    )


def test_two_facts_one_row_latest_turn_wins() -> None:
    """The fact citing the user's latest turn adopts the row, whatever the extractor's
    order; on a tie the later fact wins."""
    later, earlier = dict(REJECT), dict(ACCEPT)
    result = dv.VerifyResult(kept=[], dropped=[], decides=[_decides(later), _decides(earlier)])
    adopting, kept, dropped = mp._route_decides(_state(), result)
    assert adopting == [(later, str(IDEA.memory_id))]
    tie = dict(ACCEPT, key="ci_cache_sidecar_again")
    result = dv.VerifyResult(kept=[], dropped=[], decides=[_decides(earlier), _decides(tie)])
    assert mp._route_decides(_state(), result)[0] == [(tie, str(IDEA.memory_id))]


async def test_the_latest_turn_is_the_one_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _World(monkeypatch, _answer(2, decides=[(0, 0), (1, 0)]))
    state = await world.capture(REJECT, ACCEPT)
    assert [r["value"] for r in world.revisions] == [REJECT["value"]] and state.adopted == 1


def test_kept_loser_is_written() -> None:
    later, earlier = dict(REJECT), dict(ACCEPT)
    result = dv.VerifyResult(
        kept=[], dropped=[], decides=[_decides(earlier, fallback=None), _decides(later)]
    )
    adopting, kept, dropped = mp._route_decides(_state(), result)
    assert adopting == [(later, str(IDEA.memory_id))]
    assert kept == [earlier] and dropped == []


async def test_dropped_loser_stays_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Saved from a non-durable drop only by its listing, the loser keeps that drop: not
    written, counted under `extract.verify` `non_durable`."""
    world = _World(monkeypatch, _answer(2, drop=[1], decides=[(0, 0), (1, 0)]))
    state = await world.capture(REJECT, ACCEPT)
    assert [r["value"] for r in world.revisions] == [REJECT["value"]]
    assert world.written == [] and state.adopted == 1
    assert ("extract.verify", "non_durable", 1) in world.drops


def test_inherited_listing_on_assistant_rep_keeps_rep() -> None:
    """A listing inherited from a fold on a fact the assistant alone said: the model never
    said it restates the idea, so it keeps its own verdict and is written."""
    rep = dict(SAID_BY_ASSISTANT)
    result = dv.VerifyResult(
        kept=[], dropped=[], decides=[_decides(rep, inherited=True, fallback=None)]
    )
    adopting, kept, dropped = mp._route_decides(_state(), result)
    assert adopting == [] and kept == [rep] and dropped == []


async def test_inherited_listing_on_assistant_rep_reinforces_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    member = dict(SAID_BY_ASSISTANT, key="ci_cache_sidecar_option_short")
    answer = _answer(2, decides=[(0, 0)])
    answer["same_claim"] = [{"members": [0, 1], "best": 1}]
    world = _World(monkeypatch, answer)
    state = await world.capture(member, SAID_BY_ASSISTANT)
    assert world.written_keys() == [SAID_BY_ASSISTANT["key"]] and state.adopted == 0
    assert world.reinforced == [] and ("extract.verify", "same_claim", 1) in world.drops


# --- a member the verifier left standing for a representative it dropped --------------

S2_ID = str(IDEA2.memory_id)


@pytest.mark.parametrize(
    "member_as",
    ["kept", "yields", "other idea"],
)
def test_member_of_adopting_rep_not_written(member_as: str) -> None:
    """B (the rejection) replaces A (the acceptance); Part A kept A and dropped B, which
    Part D revives. While B can adopt, A yields; once B adopts, A is folded into B."""
    a, b = dict(ACCEPT), dict(REJECT)
    decides = [_decides(b, fallback=dict(b, _verify="non_durable: narration"))]
    kept: list[dict[str, Any]] = []
    if member_as == "kept":
        kept = [a]
    elif member_as == "yields":
        # Citing a later turn than B: it would win the row, but it yields to B.
        a["source_message_indices"] = [3, 1]
        b["source_message_indices"] = [1]
        decides.append(_decides(a, fallback=None))
    else:
        decides.append(_decides(a, S2_ID, fallback=None))
    result = dv.VerifyResult(kept=kept, dropped=[], decides=decides, standing=[(a, b)])
    adopting, kept_out, dropped = mp._route_decides(_state(), result)
    assert adopting == [(b, str(IDEA.memory_id))]
    assert not any(k is a for k in kept_out)
    (folded,) = [d for d in dropped if d["key"] == a["key"]]
    assert (folded["_verify"], folded["_duplicate_of"]) == ("same_claim", b["key"])


@pytest.mark.parametrize("case", ["rep said by assistant", "member listed", "rep loses"])
def test_member_written_when_rep_does_not_adopt(case: str) -> None:
    a = dict(ACCEPT)
    b = dict(SAID_BY_ASSISTANT) if case != "rep loses" else dict(REJECT, source_message_indices=[1])
    fallback = dict(b, _verify="non_durable: narration")
    decides = [_decides(b, fallback=fallback)]
    kept: list[dict[str, Any]] = []
    third: dict[str, Any] | None = None
    if case == "rep said by assistant":
        kept = [a]
    elif case == "member listed":
        decides.append(_decides(a, fallback=None))
    else:
        kept = [a]
        third = dict(REJECT, key="ci_cache_final_word", source_message_indices=[3])
        decides.append(_decides(third, fallback=None))
    result = dv.VerifyResult(kept=kept, dropped=[], decides=decides, standing=[(a, b)])
    adopting, kept_out, dropped = mp._route_decides(_state(), result)
    if case == "member listed":
        assert adopting == [(a, str(IDEA.memory_id))]
    elif case == "rep loses":
        assert adopting == [(third, str(IDEA.memory_id))]
        assert any(k is a for k in kept_out)
    else:
        assert adopting == [] and any(k is a for k in kept_out)
    assert not any(d.get("_duplicate_of") == b["key"] for d in dropped)


# --- the whole op ------------------------------------------------------------------------


async def test_set_from_messages_adopts_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """memory.set_from_messages over a plugin window: the extractor's one decision, cited
    to a user turn, adopts its writer's stored idea. One revision with the adopted tags,
    no peer flagged, and the reply counts it."""
    import server.memory.app.extract.handler as mx
    from server.observability import degradations
    from tests.unit.test_set_from_messages_fail_closed import _stub_projections

    degradations.begin()
    _stub_projections(monkeypatch)
    monkeypatch.setattr("server.memory.store.refusals.check_intake", AsyncMock())
    world = _World(monkeypatch, _answer(1, decides=[(0, 0)]))
    flagged: list[Any] = []

    async def mark(**kw: Any) -> str:
        flagged.append(kw)
        return "conflict"

    async def extract(state: WorkflowState, config: dict[str, Any]) -> WorkflowState:
        state.extracted_facts = [dict(ACCEPT)]
        return state

    links: list[Any] = []

    async def link(*args: Any, **kw: Any) -> int:
        links.append(kw.get("known_links"))
        return 0

    monkeypatch.setattr(mx, "_link_written_memories_to_evidence", link)
    monkeypatch.setattr("server.memory.app.conflicts.mark_peers_conflicted", mark)
    monkeypatch.setitem(mp._REGISTRY, "loom.llm_extract", extract)
    with pipeline_actor(ME):
        out = await mx.handle_memory_set_from_messages(
            MemorySetFromMessagesInput(
                org="o",
                namespace="n",
                agent="a",
                messages=MESSAGES,
                extra_tags=[CODING, "repo:r1"],
                pipeline_steps=[
                    {"step_id": "loom.llm_extract"},
                    {"step_id": "loom.verify_durable"},
                    {"step_id": "loom.bulk_write"},
                ],
            )
        )
    (revision,) = world.revisions
    assert revision["tags"] == memory_stage.adopted_tags(IDEA.tags, ["user"])
    assert out.adopted == 1 and out.written == [] and not flagged
    assert links == [[(IDEA.memory_key, str(IDEA.memory_id))]]


async def test_an_adopted_memory_links_to_the_turns_that_decided_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another session's row: linked by the id the capture holds, with no read for it."""
    from types import SimpleNamespace

    from server.memory.app import evidence
    from server.memory.app.extract import evidence as ev

    linked: list[dict[str, Any]] = []

    async def link(**kw: Any) -> None:
        linked.append(kw)

    class NoRead:
        async def query_all(self, *args: Any, **kw: Any) -> Any:
            raise AssertionError("an adopted row is not read back")

    monkeypatch.setattr(ev, "get_client", NoRead)
    monkeypatch.setattr(evidence, "link_belief_sources", link)
    inp = SimpleNamespace(org="o", namespace="n", agent="a", user_id="-", session_id="s1")
    key = IDEA.memory_key
    n = await ev._link_written_memories_to_evidence(
        inp,
        [],
        ["e1"],
        evidence_refs_by_memory_key={key: [("e1", 0, 40)]},
        evidence_scope_by_memory_key={key: ev.SCOPE_CITED},
        known_links=[(key, str(IDEA.memory_id))],
    )
    assert n == 1 and linked[0]["memory_links"] == [(key, str(IDEA.memory_id))]
