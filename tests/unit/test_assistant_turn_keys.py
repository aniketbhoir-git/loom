"""A request's turn key runs one answer per question across replicas.

Two replicas share one fake ClickHouse (`cross_replica_fake`): a plain read on one misses
what the other wrote moments ago, a sequential read does not, and the lock table the
leases live in is linearizable. Each answer is opened and streamed as the chat route and
`assistant.ask` open and stream it, with a scripted model that can be held mid-answer.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from starlette.responses import JSONResponse

from server.assistant.api.models import AskOptions
from server.assistant.app import outcomes, routes, runtime, turn_keys
from server.auth.jwt import AuthInfo
from server.core import ch, idempotency, leases, request_tail, request_work, write_deadline
from server.core.errors import (
    AnswerAlreadyStartedError,
    AssistantUpstreamError,
    RateLimitedError,
    ValidationError,
)
from server.core.seal import SEALED
from server.llm import agent as model
from server.settings import settings
from server.transport import mcp
from tests.unit import claims_fake
from tests.unit._assistant_script import ScriptedModel, Turn
from tests.unit.cross_replica_fake import FakeCluster, FakeReplica, install
from tests.unit.test_assistant_authorization import (
    HEADERS,
    NS,
    ORG,
    QUESTION,
    ROUTE,
    _caller,
    _org_slot,
    _row,
)
from tests.unit.test_assistant_authorization import client as client  # the fixture
from tests.unit.test_assistant_authorization import world as world  # the fixture

KEY = "turn-1"
_RUN = "assistant-" + "0" * 32


class _Held(ScriptedModel):
    """A scripted model whose turns wait for `go` once the answer has started."""

    def __init__(self, turns: list[Turn | str]) -> None:
        super().__init__(turns)
        self.started = asyncio.Event()
        self.go = asyncio.Event()
        self.go.set()
        self.opened = 0  # model turns begun, those cut while held included

    async def stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[str]:
        self.opened += 1
        self.started.set()
        await self.go.wait()
        async for text in super().stream(*args, **kwargs):
            yield text


@pytest.fixture
def cluster(monkeypatch: pytest.MonkeyPatch, world: Any) -> FakeCluster:
    """Two replicas' stores, and answers that admit every caller and model call."""
    monkeypatch.setattr(settings, "assistant_max_context_bytes", 200_000)
    monkeypatch.setattr(settings, "assistant_max_tokens", 1_000_000)
    c = FakeCluster(lag_s=3.6)
    install(monkeypatch, c, idempotency)
    return c


def _model(monkeypatch: pytest.MonkeyPatch, *turns: Turn | str) -> _Held:
    scripted = _Held(list(turns) or ["Deploys freeze on Fridays."] * 4)
    monkeypatch.setattr(model, "model_for", lambda *_: scripted)
    return scripted


async def _ask(
    key: str | None, auth: AuthInfo | None = None, *, org: str = ORG
) -> tuple[runtime.Ticket, runtime.Answer]:
    """One whole answer, opened and ended as `runtime.ask` opens and ends it."""
    ticket = await runtime.open_answer(auth or _caller(), org, NS, turn_key=key)
    answer = runtime.Answer(ticket.answer_set)
    try:
        async for _ in runtime.stream(ticket, QUESTION, answer):
            pass
    finally:
        ticket.release()
        await ticket.end_turn()
    return ticket, answer


async def _refused(key: str, auth: AuthInfo | None = None) -> AnswerAlreadyStartedError:
    with pytest.raises(AnswerAlreadyStartedError) as refused:
        await runtime.open_answer(auth or _caller(), ORG, NS, turn_key=key)
    return refused.value


def _markers(cluster: FakeCluster) -> list[dict[str, Any]]:
    return cluster.table("loom.idempotency")


def _counted(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    counted: dict[str, list[str]] = {"duplicate": [], "unchecked": []}
    monkeypatch.setattr(turn_keys.metrics, "record_duplicate_turn", counted["duplicate"].append)
    monkeypatch.setattr(
        turn_keys.metrics,
        "record_turn_key_unchecked",
        lambda: counted["unchecked"].append("unchecked"),
    )
    return counted


def _on(cluster: FakeCluster, replica: FakeReplica, step: Any) -> asyncio.Task[Any]:
    """`step` as a task of its own on `replica`."""
    with cluster.on(replica):
        return asyncio.ensure_future(step)


def test_two_replicas_run_one_answer(cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = cluster.replica("a"), cluster.replica("b")
    scripted = _model(monkeypatch)
    counted = _counted(monkeypatch)

    async def run() -> None:
        scripted.go.clear()
        first = _on(cluster, a, _ask(KEY))
        await scripted.started.wait()
        with cluster.on(b):
            running = await _refused(KEY)
        scripted.go.set()
        _, answered = await first
        with cluster.on(b):
            completed = await _refused(KEY)
        assert (running.extra["reason"], running.extra["run_id"]) == ("running", answered.run_id)
        assert completed.extra == {"reason": "completed", "run_id": answered.run_id}
        assert answered.completion is not None and answered.completion.turn_key_checked is True

    asyncio.run(run())
    assert len(scripted.requests) == 1
    assert counted["duplicate"] == ["running", "completed"]
    assert cluster.locks == {}
    (marker,) = _markers(cluster)
    assert (marker["operation"], marker["status_code"], marker["body_hash"]) == (
        "assistant.ask",
        409,
        "",
    )
    assert json.loads(marker["response_body"])["state"] == "completed"
    # The row holds a run id and a state: no question, no answer, no key.
    assert "freeze" not in json.dumps(marker, default=str).lower()
    assert KEY not in json.dumps(marker, default=str)


def test_completed_is_read_inside_the_visibility_lag(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The marker read is sequential: without it, the replica that did not write the
    marker misses it for the lag and runs the question again."""
    a, b = cluster.replica("a"), cluster.replica("b")
    cluster.lag_s = 3600  # however slow the run, the plain read still misses the marker
    scripted = _model(monkeypatch)

    async def run() -> None:
        with cluster.on(a):
            await _ask(KEY)
        with cluster.on(b):
            assert (await _refused(KEY)).extra["reason"] == "completed"
        monkeypatch.setattr(idempotency, "own_write_reads", contextlib.nullcontext)
        with cluster.on(b):
            await _ask(KEY)

    asyncio.run(run())
    assert len(scripted.requests) == 2


def test_a_marker_written_between_the_read_and_the_take_refuses_completed(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first read ran before the other answer's marker landed and the take after
    its release: the read after the take finds the marker and gives the key back."""
    a, b = cluster.replica("a"), cluster.replica("b")
    scripted = _model(monkeypatch)
    real = idempotency.read_marker
    reads: list[str] = []

    async def read(owner: idempotency.Scope) -> dict[str, Any] | None:
        reads.append(owner.key)
        return None if len(reads) == 1 else await real(owner)

    async def run() -> None:
        with cluster.on(a):
            _, answered = await _ask(KEY)
        monkeypatch.setattr(idempotency, "read_marker", read)
        with cluster.on(b):
            refused = await _refused(KEY)
        assert refused.extra == {"reason": "completed", "run_id": answered.run_id}

    asyncio.run(run())
    assert len(reads) == 2 and len(scripted.requests) == 1
    assert cluster.locks == {}


@pytest.mark.parametrize("reason", ["running", "completed"])
def test_a_refused_repeat_keeps_no_argument_in_the_ledger(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    """A repeat refused as `running` or `completed` repeats an answer that may read or
    have read a labelled row, which its marker does not record: its ledger row keeps no
    argument, not even their digest, and says so (`request_work.note_repeat_unknown`). The
    answer it repeats withholds nothing for its key."""
    from server.core.event_source import ARGS_WITHHELD
    from server.observability import ledger

    scripted = _model(monkeypatch)
    emitted: list[Any] = []
    monkeypatch.setattr(ledger, "get_emitter", lambda: type("E", (), {"emit": emitted.append})())
    first, repeat = request_work.RequestWork(), request_work.RequestWork()
    a, b = cluster.replica("a"), cluster.replica("b")

    async def answer() -> None:
        with request_work.bind(first):
            await _ask(KEY)

    async def run() -> None:
        if reason == "running":
            scripted.go.clear()
        answering = _on(cluster, a, answer())
        await (scripted.started.wait() if reason == "running" else answering)
        with cluster.on(b), request_work.bind(repeat):
            assert (await _refused(KEY)).extra["reason"] == reason
            ledger.emit_agent_event(
                op_name="assistant.ask",
                identity={
                    "org": ORG,
                    "namespace": NS,
                    "agent": "-",
                    "user_id": "-",
                    "session_id": "-",
                },
                request_id="r",
                latency_ms=1,
                success=False,
                error_code="ANSWER_ALREADY_STARTED",
                memory_key="",
                raw_args={"org": ORG, "namespace": NS, "question": QUESTION, "turn_key": KEY},
                result=None,
            )
        (row,) = emitted
        args = dict(row.args)
        assert args[ARGS_WITHHELD] == "true" and "_sha256" not in args, args
        scripted.go.set()
        await answering

    asyncio.run(run())
    with request_work.bind(first):
        assert not request_work.args_withheld(ORG)
    with request_work.bind(repeat):
        assert request_work.args_withheld(ORG)


def test_a_client_that_leaves_releases_the_key_without_a_marker(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = cluster.replica("a"), cluster.replica("b")
    scripted = _model(monkeypatch)
    rows: list[dict[str, Any]] = []
    monkeypatch.setattr(routes, "emit_agent_event", lambda **kw: rows.append(kw))

    async def leave() -> None:
        ticket = await runtime.open_answer(_caller(), ORG, NS, turn_key=KEY)
        held = routes._Held(ticket, _row(), _org_slot(ORG), [])
        chunks = runtime.stream(ticket, QUESTION, held.answer, progress=True)
        response = routes._AnswerStream(routes._streamed(chunks, held), held)

        async def send(_message: dict[str, Any]) -> None:
            return None

        async def receive() -> dict[str, Any]:
            await scripted.started.wait()
            return {"type": "http.disconnect"}

        await response({"type": "http", "asgi": {"spec_version": "2.0"}}, receive, send)

    async def run() -> None:
        scripted.go.clear()
        with cluster.on(a):
            await asyncio.ensure_future(leave())
        assert cluster.locks == {} and _markers(cluster) == []
        scripted.go.set()
        with cluster.on(b):
            await _ask(KEY)

    asyncio.run(run())
    assert [row["error_code"] for row in rows] == ["HTTP_499"]
    # The first answer was cut while held; the retry ran to its end.
    assert scripted.opened == 2 and len(scripted.requests) == 1


def test_a_streamed_answer_is_marked_before_its_citations_go_out(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A client that leaves once it read `loom.citations`, before `loom.done`, finds the
    answer completed on any replica: its marker was written and its key released before
    that event went out."""
    a, b = cluster.replica("a"), cluster.replica("b")
    scripted = _model(monkeypatch)
    seen: list[tuple[int, dict[str, Any]]] = []

    async def run() -> None:
        with cluster.on(a):
            ticket = await runtime.open_answer(_caller(), ORG, NS, turn_key=KEY)
            answer = runtime.Answer(ticket.answer_set)
            chunks = runtime.stream(ticket, QUESTION, answer, progress=True)
            try:
                async for chunk in chunks:
                    if b'"loom.citations"' in chunk:
                        seen.append((len(_markers(cluster)), dict(cluster.locks)))
                        break
            finally:
                await chunks.aclose()  # type: ignore[attr-defined]
                ticket.release()
                await ticket.end_turn()
        with cluster.on(b):
            refused = await _refused(KEY)
        assert refused.extra == {"reason": "completed", "run_id": answer.run_id}

    asyncio.run(run())
    assert seen == [(1, {})]
    assert cluster.locks == {} and len(scripted.requests) == 1


@pytest.mark.parametrize("failure", ["model", "citations"])
def test_a_failed_answer_releases_the_key_without_a_marker(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    a, b = cluster.replica("a"), cluster.replica("b")
    failed = AssistantUpstreamError("failed", reason="model_failed")
    if failure == "model":
        scripted = _model(monkeypatch, Turn(raise_=failed), "Deploys freeze on Fridays.")
    else:
        scripted = _model(monkeypatch)

        async def unchecked(*_: Any) -> None:
            raise AssistantUpstreamError("unchecked", reason="unverified_citation")

        monkeypatch.setattr(runtime.citation_rows, "fill", unchecked)

    async def run() -> None:
        with cluster.on(a), pytest.raises(AssistantUpstreamError):
            await _ask(KEY)
        assert cluster.locks == {} and _markers(cluster) == []
        monkeypatch.setattr(runtime.citation_rows, "fill", _nothing)
        with cluster.on(b):
            await _ask(KEY)

    asyncio.run(run())
    assert len(scripted.requests) == 2


async def _nothing(*_: Any) -> None:
    return None


def _whole_response(*, withheld: bool) -> request_tail.RequestTailMiddleware:
    """`assistant.ask`'s whole answer behind the request tail, as the op serves it: the
    response goes out only past the request's required steps, one of which fails when
    `withheld`."""

    async def app(scope: Any, receive: Any, send: Any) -> None:
        answer = await runtime.ask(_caller(), ORG, NS, QUESTION, options=AskOptions(turn_key=KEY))
        if withheld:
            request_tail.fail_required()
        await JSONResponse({"run_id": answer.run_id})(scope, receive, send)

    return request_tail.RequestTailMiddleware(app)


def test_a_whole_answer_marks_its_key_once_its_response_is_delivered(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A whole answer that a failed required step withholds writes no marker and frees
    its key and its answer slot, so the retry runs; the retry's marker is written once its
    response went out, and refuses the next repeat as completed. Until then the answer
    keeps its slot beside its renewed lease."""
    a, b = cluster.replica("a"), cluster.replica("b")
    scripted = _model(monkeypatch)
    # What a repeat would meet as each message goes out (the markers, a held key), whether
    # the answer's slot is held then, and the run id the response delivered.
    sent: list[tuple[str, int, bool, bool]] = []
    delivered: list[str] = []
    scope = {"type": "http", "method": "POST", "path": "/v1/assistant.ask", "headers": []}

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        held = (bool(cluster.locks), bool(runtime._running))
        sent.append((message["type"], len(_markers(cluster)), *held))
        if message["type"] == "http.response.body":
            delivered.append(json.loads(message["body"])["run_id"])

    async def run() -> None:
        with cluster.on(a), pytest.raises(request_tail.RequiredTailError):
            await _whole_response(withheld=True)(scope, receive, send)
        assert sent == [] and cluster.locks == {} and _markers(cluster) == []
        assert runtime._running == {}
        with cluster.on(b):
            await _whole_response(withheld=False)(scope, receive, send)
        with cluster.on(a):
            refused = await _refused(KEY)
        assert refused.extra == {"reason": "completed", "run_id": delivered[0]}

    asyncio.run(run())
    assert sent == [
        ("http.response.start", 0, True, True),
        ("http.response.body", 0, True, True),
    ]
    assert len(scripted.requests) == 2 and len(_markers(cluster)) == 1
    assert cluster.locks == {} and runtime._running == {}


def test_a_whole_answer_without_a_key_gives_its_slot_back_before_its_response(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a turn key's end waits for the response: a whole answer with none frees its
    answer slot as its checks end."""
    _model(monkeypatch)
    held: list[bool] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        await runtime.ask(_caller(), ORG, NS, QUESTION)
        held.append(bool(runtime._running))
        await JSONResponse({})(scope, receive, send)

    async def run() -> None:
        scope = {"type": "http", "method": "POST", "path": "/v1/assistant.ask", "headers": []}
        with cluster.on(cluster.replica("a")):
            await request_tail.RequestTailMiddleware(app)(scope, _nothing, _nothing)

    asyncio.run(run())
    assert held == [False] and _markers(cluster) == [] and runtime._running == {}


def test_a_whole_answer_a_batch_answers_with_an_error_frees_its_key(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An MCP batch answers a mirrored entry with an error in place of its result, inside
    a 200: the answer writes no marker and frees its key and its slot, so the call sent
    alone, as the error asks, runs."""
    scripted = _model(monkeypatch)
    sent: list[dict[str, Any]] = []

    async def dispatch(entry: dict[str, Any]) -> dict[str, Any]:
        request_work.begin()  # the call's own bag, as its transport binds one
        result: dict[str, Any] = {}
        if entry["id"] == 1:
            options = AskOptions(turn_key=KEY)
            answer = await runtime.ask(_caller(), ORG, NS, QUESTION, options=options)
            assert request_work.mark_mirrored()
            result = {"run_id": answer.run_id}
        return {"jsonrpc": "2.0", "id": entry["id"], "result": result}

    async def app(scope: Any, receive: Any, send: Any) -> None:
        entries = [{"jsonrpc": "2.0", "id": i, "method": "tools/call"} for i in (1, 2)]
        await JSONResponse(await mcp._dispatch_batch(entries, dispatch))(scope, receive, send)

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    async def run() -> None:
        scope = {"type": "http", "method": "POST", "path": "/mcp", "headers": []}
        with cluster.on(cluster.replica("a")):
            await request_tail.RequestTailMiddleware(app)(scope, _nothing, send)
            assert cluster.locks == {} and _markers(cluster) == []
            assert runtime._running == {}
            await _ask(KEY)

    asyncio.run(run())
    assert sent[0]["status"] == 200
    first, second = json.loads(sent[1]["body"])
    assert first["error"]["message"] == "Send this request individually"
    assert second == {"jsonrpc": "2.0", "id": 2, "result": {}}
    assert len(scripted.requests) == 2 and len(_markers(cluster)) == 1


def test_a_marker_is_written_past_the_requests_write_deadline(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An answer's own deadline counts from its start, so it may complete after its
    request's write deadline: its marker is still written, and a repeat is refused."""
    a, b = cluster.replica("a"), cluster.replica("b")
    scripted = _model(monkeypatch)
    insert = FakeReplica.insert

    async def checked(self: FakeReplica, table: str, rows: list[Any], *a: Any, **k: Any) -> None:
        write_deadline.check("a ClickHouse insert")  # as the client checks each attempt
        await insert(self, table, rows, *a, **k)

    monkeypatch.setattr(FakeReplica, "insert", checked)

    async def run() -> None:
        with cluster.on(a):
            ticket = await runtime.open_answer(_caller(), ORG, NS, turn_key=KEY)
            monkeypatch.setattr(write_deadline, "DEADLINE_S", -1.0)
            write_deadline.start()  # drawn at admission, and passed by the answer's end
            answer = runtime.Answer(ticket.answer_set)
            try:
                async for _ in runtime.stream(ticket, QUESTION, answer, progress=True):
                    pass
            finally:
                ticket.release()
                await ticket.end_turn()
            assert write_deadline.passed()
        with cluster.on(b):
            refused = await _refused(KEY)
        assert refused.extra == {"reason": "completed", "run_id": answer.run_id}

    asyncio.run(run())
    assert len(scripted.requests) == 1 and cluster.locks == {}


def test_a_deadline_while_the_marker_is_written_fails_no_answer(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The answer's deadline ends with its checks: one that passes while a streamed
    answer's marker is written leaves the answer as completed as its marker says."""
    _model(monkeypatch)
    deadlines: list[asyncio.Timeout] = []
    opened, written = asyncio.timeout_at, idempotency.record_marker

    def timeout_at(when: float | None) -> asyncio.Timeout:
        deadlines.append(opened(when))
        return deadlines[-1]

    async def passed(*args: Any, **kwargs: Any) -> None:
        # The answer's deadline passes now, where it still holds, and its cancel lands
        # before the write.
        (deadline,) = deadlines
        with contextlib.suppress(RuntimeError):  # its scope has ended
            deadline.reschedule(asyncio.get_running_loop().time())
        await asyncio.sleep(0.05)
        await written(*args, **kwargs)

    monkeypatch.setattr(asyncio, "timeout_at", timeout_at)
    monkeypatch.setattr(idempotency, "record_marker", passed)

    async def run() -> list[bytes]:
        with cluster.on(cluster.replica("a")):
            ticket = await runtime.open_answer(_caller(), ORG, NS, turn_key=KEY)
            answer = runtime.Answer(ticket.answer_set)
            try:
                return [c async for c in runtime.stream(ticket, QUESTION, answer, progress=True)]
            finally:
                ticket.release()
                await ticket.end_turn()

    chunks = asyncio.run(run())
    assert chunks[-1] == b"data: [DONE]\n\n"
    assert len(_markers(cluster)) == 1 and cluster.locks == {}


def test_a_refusal_after_the_claim_releases_the_key(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch, world: Any
) -> None:
    _model(monkeypatch)
    world.over_cap = True

    async def run() -> None:
        with cluster.on(cluster.replica("a")), pytest.raises(RateLimitedError):
            await runtime.open_answer(_caller(), ORG, NS, turn_key=KEY)

    asyncio.run(run())
    assert cluster.locks == {} and _markers(cluster) == []


def test_a_lease_store_that_cannot_answer_runs_the_answer_unchecked(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripted = _model(monkeypatch)
    counted = _counted(monkeypatch)

    async def down(*_: Any, **__: Any) -> None:
        raise leases.LeaseUnavailable("the lease store did not answer")

    monkeypatch.setattr(leases, "take", down)

    async def run() -> tuple[runtime.Answer, request_work.RequestWork]:
        work = request_work.begin()
        with cluster.on(cluster.replica("a")):
            _, answered = await _ask(KEY)
        return answered, work

    answered, work = asyncio.run(run())
    assert answered.completion is not None and answered.completion.turn_key_checked is False
    assert counted["unchecked"] == ["unchecked"] and len(scripted.requests) == 1
    assert (work.answer_facts["turn_key_checked"], work.answer_facts["turn_key_state"]) == (
        "false",
        "unchecked",
    )
    # The marker still goes in: the next request with the key is refused.
    assert len(_markers(cluster)) == 1


def test_an_unreadable_marker_runs_unchecked_and_keeps_the_lease(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = cluster.replica("a"), cluster.replica("b")
    scripted = _model(monkeypatch)
    counted = _counted(monkeypatch)

    async def unread(_owner: idempotency.Scope) -> None:
        raise ConnectionError("the idempotency store did not answer")

    monkeypatch.setattr(idempotency, "read_marker", unread)

    async def run() -> runtime.Answer:
        scripted.go.clear()
        first = _on(cluster, a, _ask(KEY))
        await scripted.started.wait()
        with cluster.on(b):
            assert (await _refused(KEY)).extra["reason"] == "running"
        scripted.go.set()
        return (await first)[1]

    answered = asyncio.run(run())
    assert answered.completion is not None and answered.completion.turn_key_checked is False
    assert counted == {"duplicate": ["running"], "unchecked": ["unchecked"]}


def test_a_marker_refuses_completed_with_the_lease_store_down(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = cluster.replica("a"), cluster.replica("b")
    scripted = _model(monkeypatch)

    async def down(*_: Any, **__: Any) -> None:
        raise leases.LeaseUnavailable("the lease store did not answer")

    async def run() -> None:
        with cluster.on(a):
            _, answered = await _ask(KEY)
        monkeypatch.setattr(leases, "take", down)
        with cluster.on(b):
            assert (await _refused(KEY)).extra == {
                "reason": "completed",
                "run_id": answered.run_id,
            }

    asyncio.run(run())
    assert len(scripted.requests) == 1


@pytest.mark.parametrize("key", ["", "k" * 129, "a b", "a/b", "é", "a\n"])
def test_a_key_out_of_shape_is_refused_before_the_claim_reads_or_writes(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    _model(monkeypatch)

    async def run() -> None:
        with cluster.on(cluster.replica("a")), pytest.raises(ValidationError) as refused:
            await runtime.open_answer(_caller(), ORG, NS, turn_key=key)
        detail = outcomes.with_outcome(refused.value.to_detail(), 422)
        assert detail["reason"] == "turn_key_invalid"
        assert detail["next_step"] == "The request's turn key is invalid."

    asyncio.run(run())
    assert cluster.statements == []


def test_a_key_that_is_not_a_string_is_refused_as_an_option() -> None:
    """The model's own refusal, as for any option of the wrong type: no claim is made."""
    with pytest.raises(ValidationError) as refused:
        routes.ask_options({"turn_key": 42})
    assert refused.value.to_detail()["reason"] == "option_invalid"


def test_the_longest_key_and_every_allowed_character_claim() -> None:
    from server.assistant.domain.limits import valid_turn_key

    assert valid_turn_key("k" * 128)
    assert valid_turn_key("AZaz09._:-")


def test_a_key_is_the_callers_own(cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch) -> None:
    """Another subject, the same person through another acting party or pinned to an end
    user, or another org claims the same key while it is held; the same caller is
    refused."""
    held = _caller()
    others = [
        _caller(subject="bob"),
        _caller(impersonated_by="svc-gateway"),
        _caller(act="bot-1"),
        _caller(act="bot-2"),
        _caller(read_user_id="u-42"),
        _caller(org="globex"),
    ]

    async def run() -> None:
        with cluster.on(cluster.replica("a")):
            first = await turn_keys.claim(held, ORG, turn_key=KEY, run_id=_RUN)
            claims = [
                await turn_keys.claim(auth, auth.org, turn_key=KEY, run_id=_RUN) for auth in others
            ]
            assert [c.state for c in claims] == ["claimed"] * len(others)
            with pytest.raises(AnswerAlreadyStartedError):
                await turn_keys.claim(held, ORG, turn_key=KEY, run_id=_RUN)
            for claim in [first, *claims]:
                await turn_keys.settle(claim, completed=False, run_id=_RUN)

    asyncio.run(run())
    assert cluster.locks == {}


def test_a_holder_never_reaches_the_client(
    cluster: FakeCluster, caplog: pytest.LogCaptureFixture
) -> None:
    owner = idempotency.scope(
        json.dumps(["", KEY]),
        org=ORG,
        subject="alice",
        operation="assistant.ask",
        pinned_user="",
        acting_parties={},
        filed_under=ORG,
    )
    cluster.locks[f"assistant-turn:{owner.key}"] = {
        "holder": "host-1:42:abcd#not-a-run",
        "renewed": cluster.now(),
        "ttl": 60,
    }

    async def run() -> AnswerAlreadyStartedError:
        with cluster.on(cluster.replica("a")), caplog.at_level(logging.DEBUG):
            with pytest.raises(AnswerAlreadyStartedError) as refused:
                await turn_keys.claim(_caller(), ORG, turn_key=KEY, run_id=_RUN)
        return refused.value

    refused = asyncio.run(run())
    assert refused.extra == {"reason": "running", "run_id": ""}
    assert "host-1" not in json.dumps(refused.to_detail()) and "host-1" not in caplog.text


def test_the_turn_key_of_a_call_through_a_party_holds_the_party_in_its_client_key_alone(
    cluster: FakeCluster,
) -> None:
    """A turn through a party is claimed under the key whose client key names the party
    and which holds no party beside it: a lock under that key refuses the claim."""
    owner = idempotency.scope(
        json.dumps(["sa:ci", KEY]),
        org=ORG,
        subject="alice",
        operation="assistant.ask",
        pinned_user="",
        acting_parties={},
        filed_under=ORG,
    )
    cluster.locks[f"assistant-turn:{owner.key}"] = {
        "holder": "host-1:42:abcd#not-a-run",
        "renewed": cluster.now(),
        "ttl": 60,
    }

    async def run() -> AnswerAlreadyStartedError:
        through = _caller(impersonated_by="sa:ci")
        with cluster.on(cluster.replica("a")):
            with pytest.raises(AnswerAlreadyStartedError) as refused:
                await turn_keys.claim(through, ORG, turn_key=KEY, run_id=_RUN)
        return refused.value

    assert asyncio.run(run()).extra == {"reason": "running", "run_id": ""}


def test_a_crashed_holder_frees_the_key_at_its_ttl(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = cluster.replica("a"), cluster.replica("b")
    scripted = _model(monkeypatch)

    async def run() -> None:
        with cluster.on(a):
            crashed = await turn_keys.claim(_caller(), ORG, turn_key=KEY, run_id=_RUN)
        assert crashed.lease is not None
        crashed.lease.let_expire()  # its process is gone: nothing renews or releases it
        with cluster.on(b):
            assert (await _refused(KEY)).extra == {"reason": "running", "run_id": _RUN}
        cluster.advance(turn_keys.LEASE_TTL_S + 1)
        with cluster.on(b):
            await _ask(KEY)

    asyncio.run(run())
    assert len(scripted.requests) == 1


@pytest.mark.parametrize("completed", [True, False], ids=["completed", "failed"])
def test_a_holder_gone_before_the_take_read_it_is_never_refused_running(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch, completed: bool
) -> None:
    """The lease store names no holder when the key's holder released between the take's
    insert and its read. The marker is read again, since the holder may have completed
    after the first read: found, the repeat is refused `completed` with its run id; not
    found, the key is taken once more and the answer runs."""
    a, b = cluster.replica("a"), cluster.replica("b")
    scripted = _model(monkeypatch)
    take, read = leases.take, idempotency.read_marker
    taken: list[str] = []
    reads: list[str] = []

    async def gone(name: str, **kwargs: Any) -> leases.Lease | None:
        taken.append(name)
        if len(taken) == 1:
            raise leases.LeaseBusy(name, None)
        return await take(name, **kwargs)

    async def late(owner: idempotency.Scope) -> dict[str, Any] | None:
        reads.append(owner.key)  # the first read ran before the holder's marker landed
        return None if len(reads) == 1 else await read(owner)

    async def run() -> str:
        answered = ""
        if completed:
            with cluster.on(a):
                answered = (await _ask(KEY))[1].run_id
        monkeypatch.setattr(leases, "take", gone)
        monkeypatch.setattr(idempotency, "read_marker", late)
        with cluster.on(b):
            if completed:
                refused = await _refused(KEY)
                assert refused.extra == {"reason": "completed", "run_id": answered}
            else:
                await _ask(KEY)
        return answered

    asyncio.run(run())
    assert len(taken) == (1 if completed else 2) and len(scripted.requests) == 1
    assert cluster.locks == {}


def test_a_claim_reads_the_marker_twice_and_takes_the_lease_once(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three point statements before anything is spent: the marker read, the lease's
    insert and the read after it."""
    _model(monkeypatch)
    seen: list[tuple[str, str]] = []
    afford = runtime._afford

    async def spent(org: str, namespace: str) -> None:
        if not seen:  # the answer's admission; each model call checks again
            seen.extend(cluster.statements)
        await afford(org, namespace)

    monkeypatch.setattr(runtime, "_afford", spent)

    async def run() -> None:
        with cluster.on(cluster.replica("a")):
            await _ask(KEY)

    asyncio.run(run())
    assert len([sql for _, sql in seen if "FROM loom.idempotency" in sql]) == 2
    assert [sql.split("(")[0].strip() for _, sql in seen if sql.startswith("INSERT")] == [
        "INSERT INTO loom._migration_lock"
    ]


def test_no_key_touches_no_store(cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch) -> None:
    _model(monkeypatch)

    async def run() -> runtime.Answer:
        with cluster.on(cluster.replica("a")):
            return (await _ask(None))[1]

    answered = asyncio.run(run())
    assert answered.completion is not None and answered.completion.turn_key_checked is None
    assert [sql for _, sql in cluster.statements if "loom." in sql] == []


# ---- the Postgres authority ------------------------------------------------------


class _MarkerRows:
    """`loom.idempotency` and `loom.answer_keys` as the marker statements reach them."""

    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}
        self.keys: dict[str, bytes] = {}
        self.sent: list[tuple[str, tuple[Any, ...]]] = []
        self.locked = True

    async def fetchrow(self, sql: str, *args: Any) -> Any:
        self.sent.append((sql, args))
        assert sql == idempotency._PG_MARKER_READ
        row = self.rows.get(args)
        return None if row is None else {"response_body": row["response_body"], "expired": False}

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.sent.append((sql, args))
        assert sql == idempotency._READ_ANSWER_KEYS
        return [
            {"org": o, "key_hash": k, "key": self.keys[o]}
            for o, k in zip(*args, strict=True)
            if (o, k) in self.rows and o in self.keys
        ]

    async def fetchval(self, sql: str, *args: Any) -> Any:
        self.sent.append((sql, args))
        assert "pg_try_advisory_xact_lock_shared" in sql
        return self.locked

    async def execute(self, sql: str, *args: Any) -> str:
        self.sent.append((sql, args))
        if sql == idempotency._PG_MARKER_UPSERT:
            org, key, subject, operation, status, ttl = args
            self.rows[(org, key)] = {
                "subject": subject,
                "operation": operation,
                "status_code": status,
                "state": "done",
                "request_digest": "",
                "ttl": ttl,
                "response_body": None,
            }
        elif sql == idempotency._MAKE_ANSWER_KEYS:
            for org in args[0]:
                self.keys.setdefault(org, b"k" * 32)
        elif sql == idempotency._PG_MARKER_SEAL:
            self.rows[(args[0], args[1])]["response_body"] = args[2]
        else:
            raise AssertionError(sql)
        return "OK"


def _marker_pg(monkeypatch: pytest.MonkeyPatch) -> _MarkerRows:
    table = _MarkerRows()

    @asynccontextmanager
    async def connection() -> AsyncIterator[_MarkerRows]:
        yield table

    real = idempotency.pg

    class _Pg:
        def __getattr__(self, name: str) -> Any:
            return getattr(real, name)

    fake = _Pg()
    fake.enabled = lambda: True  # type: ignore[attr-defined]
    fake.connection = connection  # type: ignore[attr-defined]
    fake.transaction = connection  # type: ignore[attr-defined]
    monkeypatch.setattr(idempotency, "pg", fake)
    return table


def test_postgres_markers_are_sealed_rows_under_the_claim_lock(
    world: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(settings, "assistant_max_context_bytes", 200_000)
    monkeypatch.setattr(settings, "assistant_max_tokens", 1_000_000)
    scripted = _model(monkeypatch)
    lease_rows = claims_fake.lease_rows(monkeypatch)
    table = _marker_pg(monkeypatch)

    async def run() -> None:
        _, answered = await _ask(KEY)
        (((org, key), row),) = table.rows.items()
        assert (row["state"], row["request_digest"], row["status_code"]) == ("done", "", 409)
        assert row["ttl"] == settings.assistant_turn_key_window_s
        # Sealed as a stored answer is: the run id is not in the row's text.
        assert SEALED in row["response_body"] and answered.run_id not in json.dumps(row)
        assert (await _refused(KEY)).extra == {"reason": "completed", "run_id": answered.run_id}
        # An erasure's fence holds the org's keys: no marker, logged, and the key is free.
        table.rows.clear()
        table.locked = False
        with caplog.at_level(logging.WARNING):
            await _ask(KEY)
        assert table.rows == {} and "marker not written" in caplog.text
        assert lease_rows.rows == {}

    asyncio.run(run())
    assert len(scripted.requests) == 2


def test_the_chat_routes_duplicate_is_a_409_with_its_outcome() -> None:
    """Refused before any event: the body names the running answer and what to do."""
    refused = AnswerAlreadyStartedError(reason="running", run_id=_RUN)
    answered = routes._answered(refused, "rid-1")
    assert answered.status_code == 409 and answered.headers == {"X-Request-Id": "rid-1"}
    assert answered.detail == {
        "code": "ANSWER_ALREADY_STARTED",
        "message": "an answer with this turn key is running",
        "reason": "running",
        "run_id": _RUN,
        "next_step": "This question is already being answered; use that answer.",
        "outcome": "duplicate",
        "category": "input",
        "retryable": False,
    }


@pytest.mark.parametrize("streamed", [True, False])
def test_the_chat_route_refuses_a_repeat_before_its_headers(
    cluster: FakeCluster,
    client: tuple[Any, list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    streamed: bool,
) -> None:
    """A repeat of a completed answer's key is a 409 naming that answer, with no stream
    header and no model call; the row of the refused request carries its code."""
    http, rows = client
    # Outermost, as in production: the whole answer's marker waits for its response.
    http.app.add_middleware(request_tail.RequestTailMiddleware)
    replica = cluster.replica("a")
    for module in (ch, idempotency):  # the app answers in a thread of its own
        monkeypatch.setattr(module, "get_client", lambda: replica)
    scripted = _model(monkeypatch)
    after_response, left = request_tail.after_response, []

    def leaves(step: request_tail.ResponseEnd) -> bool:
        left.append(after_response(step))
        return left[-1]

    monkeypatch.setattr(request_tail, "after_response", leaves)
    body = {"messages": QUESTION, "loom": {"turn_key": KEY}}
    first = http.post(ROUTE, headers=HEADERS, json=body)
    assert first.status_code == 200, first.text
    assert first.json()["completion"]["turn_key_checked"] is True
    assert left == [True]  # the response ended the answer's turn key
    again = http.post(
        ROUTE, headers={**HEADERS, "X-Request-Id": "rid-2"}, json={**body, "stream": streamed}
    )
    assert again.status_code == 409, again.text
    assert not again.headers["content-type"].startswith("text/event-stream")
    assert again.headers["X-Request-Id"] == "rid-2"
    assert again.json()["detail"] == {
        "code": "ANSWER_ALREADY_STARTED",
        "message": "an answer with this turn key completed",
        "reason": "completed",
        "run_id": first.json()["id"],
        "next_step": "This question is already being answered; use that answer.",
        "outcome": "duplicate",
        "category": "input",
        "retryable": False,
    }
    assert [row["error_code"] for row in rows] == ["", "ANSWER_ALREADY_STARTED"]
    assert len(scripted.requests) == 1
