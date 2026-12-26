"""`procedure.revise` and `procedure.evolve` write the row they read. `memory.get` finds
the same user's procedure under another agent or session, and the write-back, which is
conditioned on that row's hash, addresses the tuple the row is stored under."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from typing import Any

import pytest
from fastapi import HTTPException

from server.knowledge.app import corrections_apply
from server.memory.api.models_procedure import ProcedureEvolveInput, ProcedureReviseInput
from server.memory.app import procedure_ledger
from server.memory.app.procedure_evolve import handle_procedure_evolve, handle_procedure_revise
from server.memory.domain.procedure_graph import ProcedureGraph, graph_digest

KEY = "procedure_ship"
SHA = "h"
VERSION = 7
_ASKED = {"org": "o", "namespace": "ns", "agent": "reader", "memory_key": KEY}


def _graph(*texts: str) -> dict[str, Any]:
    """A linear graph of `texts`."""
    nodes = [{"id": f"n{i}", "text": text} for i, text in enumerate(texts, 1)]
    edges = [{"src": f"n{i}", "dst": f"n{i + 1}"} for i in range(1, len(texts))]
    return {"nodes": nodes, "edges": edges}


def _stored_under(
    monkeypatch: pytest.MonkeyPatch, at: tuple[str, str, str], *, reads: tuple[str, ...] = (SHA,)
) -> list[Any]:
    """A store that holds one procedure under the agent, user and session `at`, and the
    writes that landed on it. The read finds the row whichever agent and session it is
    asked under, as `memory.get` does for the same user, and serves the hashes `reads` in
    turn, then the last of them; a write lands only under `at` with the row's hash `SHA`,
    and is refused as a failed precondition anywhere else, where the store holds no row."""
    value = {
        "situation": "when shipping",
        "name": "ship",
        "steps": ["a", "b"],
        "tags": [],
        "graph": _graph("a", "b"),
        "run_stats": {"total": 0, "ok": 0},
        "runs": [],
        "revision": 1,
    }
    landed: list[Any] = []
    served = list(reads)

    async def _get(inp: Any) -> Any:
        agent, user_id, session_id = at
        return NS(
            value=dict(value),
            content_sha256=served.pop(0) if len(served) > 1 else served[0],
            agent=agent,
            user_id=user_id,
            session_id=session_id,
            source_class="asserted",
        )

    async def _set(inp: Any) -> Any:
        if (inp.agent, inp.user_id, inp.session_id) != at or inp.if_match_sha256 != SHA:
            raise HTTPException(status_code=409, detail={"code": "PRECONDITION_FAILED"})
        landed.append(inp)
        return NS(memory_id="m", version=VERSION)

    async def _none(**_: Any) -> list[dict[str, Any]]:
        return []

    async def _no_wait(_seconds: float) -> None:
        return None

    monkeypatch.setattr("server.memory.app.handlers.handle_memory_get", _get)
    monkeypatch.setattr("server.memory.app.write.handle_memory_set", _set)
    monkeypatch.setattr(procedure_ledger, "unfolded", _none)
    # A write refused six times backs off between attempts; the failing run does not wait.
    monkeypatch.setattr("asyncio.sleep", _no_wait)
    return landed


# The row is stored under another agent and a named session, and under the empty session
# a build one release behind stored as sent.
_ELSEWHERE = [("writer", "-", "s1"), ("writer", "-", "")]


@pytest.mark.parametrize("at", _ELSEWHERE)
def test_revise_writes_the_row_it_read(
    monkeypatch: pytest.MonkeyPatch, at: tuple[str, str, str]
) -> None:
    """Fails when a revision of a procedure stored under another agent and session is
    written under the request's own tuple, where no row holds the hash it was read at:
    the write is refused on every attempt and the op answers 503 `ADMISSION_CONTENDED`."""
    landed = _stored_under(monkeypatch, at)
    out = asyncio.run(
        handle_procedure_revise(ProcedureReviseInput(**_ASKED, graph=_graph("a", "b", "verify")))
    )
    (write,) = landed
    assert (write.agent, write.user_id, write.session_id) == at
    assert (write.memory_key, write.if_match_sha256) == (KEY, SHA)
    assert write.value["revision"] == 2 and write.value["steps"] == ["a", "b", "verify"]
    assert (out.version, out.revision, out.prior_revision, out.outcome) == (VERSION, 2, 1, "opened")


@pytest.mark.parametrize("at", _ELSEWHERE)
def test_evolve_writes_the_row_it_read(
    monkeypatch: pytest.MonkeyPatch, at: tuple[str, str, str]
) -> None:
    """Fails when the evolved graph of a procedure stored under another agent and session
    is written under the request's own tuple, where no row holds the hash it was read
    at: the write is refused on every attempt and the op answers 503 `ADMISSION_CONTENDED`."""
    landed = _stored_under(monkeypatch, at)
    out = asyncio.run(handle_procedure_evolve(ProcedureEvolveInput(**_ASKED)))
    (write,) = landed
    assert (write.agent, write.user_id, write.session_id) == at
    assert (write.memory_key, write.if_match_sha256) == (KEY, SHA)
    assert (out.version, out.revision, out.folded_runs) == (VERSION, 1, 0)


def test_a_write_refused_at_the_stored_row_is_read_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails when a retry writes under the request's tuple, or with the hash of an
    earlier read: another writer's version lands between the read and the write, and the
    next attempt reads the row again and writes it where it is stored."""
    at = ("writer", "-", "s1")
    landed = _stored_under(monkeypatch, at, reads=("moved", SHA))
    out = asyncio.run(
        handle_procedure_revise(ProcedureReviseInput(**_ASKED, graph=_graph("a", "b", "verify")))
    )
    (write,) = landed
    assert (write.agent, write.user_id, write.session_id, write.if_match_sha256) == (*at, SHA)
    assert (out.version, out.revision) == (VERSION, 2)


def test_a_plan_item_revises_the_procedure_stored_under_an_empty_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when the accept of a correction plan ends in a 503 `ADMISSION_CONTENDED` on a
    `procedure` item whose stored target holds an empty session: the item's revision
    reads the row under that session and writes it there, and the item is `applied`."""
    at = ("cli", "-", "")
    landed = _stored_under(monkeypatch, at)
    serving = graph_digest(ProcedureGraph.model_validate(_graph("a", "b")))
    target = dict(zip(("agent", "user_id", "session_id"), at, strict=True))
    item = {
        "item": "steps",
        "action": "procedure",
        "target": {**target, "memory_key": KEY, "graph_digest": serving},
        "value": _graph("a", "b", "verify"),
    }
    plan = {"org": "o", "namespace": "ns", "correction_id": "c1"}
    outcome = asyncio.run(corrections_apply._revise(plan, item))
    (write,) = landed
    assert (write.agent, write.user_id, write.session_id) == at
    assert (outcome["state"], outcome["version"], outcome["revision"]) == ("applied", VERSION, 2)
    assert (outcome["memory_key"], outcome["under_test"]) == (KEY, True)
