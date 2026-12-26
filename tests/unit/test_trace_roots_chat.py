"""A chat answer, whole or streamed, is one `assistant.chat` root over its model turns,
a refused answer is one root that carries its refusal, and one whose client left records
no outcome."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from tests.fixtures.span_capture import capture
from tests.unit.test_assistant_authorization import HEADERS, NS, ORG, QUESTION, ROUTE
from tests.unit.test_assistant_authorization import client as client
from tests.unit.test_assistant_authorization import world as world


@pytest.mark.parametrize("stream", [False, True])
def test_an_answer_is_one_chat_root_over_its_model_turns(
    monkeypatch: pytest.MonkeyPatch, client: Any, stream: bool
) -> None:
    http, rows = client
    with capture(monkeypatch, http.app) as cap:
        r = http.post(ROUTE, headers=HEADERS, json={"stream": stream, "messages": QUESTION})
    assert r.status_code == 200, r.text
    (root,) = cap.unit_roots()
    assert (root.name, root.attributes["loom.root"]) == ("assistant.chat", "chat")
    assert root.attributes["loom.call.outcome"] == "success"
    assert root.attributes["loom.operation"] == "assistant.ask"
    assert root.attributes["loom.user_id"] == "alice"
    # Named `-` until the answer is admitted, then the namespace it was admitted to.
    assert root.attributes["loom.namespace"] == NS
    assert root.attributes["langfuse.trace.tags"] == (f"org:{ORG}", f"namespace:{NS}")
    turns = [s for s in cap.spans() if s.name.startswith("llm.")]
    assert turns and {s.context.trace_id for s in turns} == {root.context.trace_id}
    (row,) = rows
    assert row["trace_id"] == f"{root.context.trace_id:032x}"
    assert cap.orphans() == []


def test_a_refused_answer_is_one_root_with_its_refusal(
    monkeypatch: pytest.MonkeyPatch, client: Any
) -> None:
    from server.assistant.app import routes

    async def none(*_: Any) -> str:
        return ""

    http, rows = client
    monkeypatch.setattr(routes, "default_namespace", none)
    headers = {"Authorization": HEADERS["Authorization"]}
    with capture(monkeypatch, http.app) as cap:
        r = http.post(ROUTE, headers=headers, json={"messages": QUESTION})
    assert r.status_code == 422
    (root,) = cap.unit_roots()
    assert root.attributes["loom.call.outcome"] == "refusal"
    assert len(rows) == 1 and cap.orphans() == []


async def test_a_client_that_leaves_mid_stream_ends_the_root_with_no_outcome(
    monkeypatch: pytest.MonkeyPatch, client: Any
) -> None:
    """Before ASGI 2.4 a disconnect cancels the body, and the route ends the answer as
    cancelled: no outcome of the answer's own."""
    http, rows = client
    body = json.dumps({"stream": True, "messages": QUESTION}).encode()
    request = [{"type": "http.request", "body": body, "more_body": False}]
    left = asyncio.Event()
    sent: list[bytes] = []

    async def receive() -> dict[str, Any]:
        if request:
            return request.pop()
        await left.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        if chunk := message.get("body"):
            sent.append(chunk)
            left.set()
            await asyncio.Event().wait()  # the client reads no further

    headers = {**HEADERS, "Content-Type": "application/json", "Content-Length": str(len(body))}
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": ROUTE,
        "raw_path": ROUTE.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }
    with capture(monkeypatch, http.app) as cap:
        await http.app(scope, receive, send)
    assert sent and b"data: [DONE]\n\n" not in sent
    (root,) = cap.unit_roots()
    assert root.name == "assistant.chat" and "loom.call.outcome" not in root.attributes
    (row,) = rows
    assert row["error_code"] == "HTTP_499" and cap.orphans() == []
    # Written as the response closes, still under the answer's root.
    assert row["trace_id"] == f"{root.context.trace_id:032x}"
