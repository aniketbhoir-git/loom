"""A corpus deployment sized as docs/operations/assistant.md#sizing-a-corpus-deployment
says answers a long thread through five rounds of two document reads without wrapping up,
where the default bounds end the same answer after one round; and an aggregate question
counts with the SQL tool, charts the rows and cites the statement, in one answer."""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncGenerator, Sequence
from dataclasses import replace
from typing import Any

import pytest

from server.assistant.app import runtime
from server.assistant.app.charts import CHART_TOOL
from server.assistant.domain import support as rule
from server.assistant.domain.answer_set import AnswerSet
from server.assistant.domain.budgets import WRAP_UP_MESSAGE
from server.core import request_work
from server.insights.domain.doc_sets import statement_of
from server.knowledge.app import facet_reads
from server.knowledge.domain.facet_counts import DeclaredField
from server.llm import agent as model
from server.llm.billing import Usage
from server.observability.event_args import request_work_columns
from server.settings import settings
from tests.unit._assistant_script import NAMESPACE, ORG, ScriptedModel, Turn, run_answer

SOURCE = {"type": "source", "namespace": NAMESPACE, "name": "runbooks", "kind": "web"}
# A facet field the source declares, so the answer is offered the facet tool beside SQL.
DECLARED = {"priority": DeclaredField(frozenset({"keyword"}))}
# A price reference with a rate, so the answer's cost is reserved and projected.
PRICED = "claude-haiku-4-5"
# The sized deployment's bounds, and the defaults they replace.
SIZED = {
    "assistant_max_tokens": 600_000,
    "assistant_max_context_bytes": 260_000,
    "assistant_max_output_tokens": 8_192,
}
DEFAULTS = {
    "assistant_max_tokens": 100_000,
    "assistant_max_context_bytes": 100_000,
    "assistant_max_output_tokens": 2_048,
}
# Each read's text: about 10 KB, so a round of two adds about 20 KB to every later turn.
TEXT = "Restart the queue worker after a deploy, then check its lag before paging. " * 133
ROUNDS = 5
# A thread of 30 messages, about 50 KB: the last request, about 200 KB, leaves about 8 KB
# of the wrap-up share of the context bound free, so a longer tool description does not
# end the answer early.
THREAD = [
    {"role": "user" if n % 2 == 0 else "assistant", "content": f"{n:02} " + "w" * 1_647}
    for n in range(30)
]


def _uri(n: int) -> str:
    return f"kb://acme/runbook-{n}.md"


ANSWER = f"Restart the queue worker after a deploy, then check its lag [doc:{_uri(ROUNDS)}]."


def _reads(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Every search finds one long excerpt, and every fetch reads a long document."""
    if name == "loom_fetch":
        uri = args["source_uri"]
        return {"found": True, "source_uri": uri, "revision": 1, "title": uri, "content": TEXT}
    hit = {"source_uri": _uri(0), "revision": 1, "title": "Runbook", "content": TEXT}
    return {"memory": {"results": []}, "knowledge": {"results": [hit]}}


class _Sized(ScriptedModel):
    """Plays its turns, reporting each request's input tokens as its bytes over four,
    and keeps each request's bytes (`sizes`); a request that asks it to finish is answered
    with `ANSWER` at once."""

    def __init__(self, turns: Sequence[Turn | str]) -> None:
        super().__init__(turns)
        self.sizes: list[int] = []

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
        turn: model.Turn,
    ) -> AsyncGenerator[str]:
        at = len(self.requests)
        if any(m.get("content") == WRAP_UP_MESSAGE for m in messages):
            self.turns[at:] = [Turn(text=ANSWER)]
        self.sizes.append(len(json.dumps([messages, tools]).encode()))
        self.turns[at] = replace(self.turns[at], usage=Usage(self.sizes[-1] // 4, 200))
        async for text in super().stream(messages, tools, max_tokens, turn):
            yield text


def _rounds() -> list[Turn | str]:
    reads = [
        Turn(
            calls=[
                ("loom_search", {"query": f"worker lag {n}"}),
                ("loom_fetch", {"source_uri": _uri(n)}),
            ]
        )
        for n in range(1, ROUNDS + 1)
    ]
    return [*reads, ANSWER]


def _catalogue(_op: str, _body: dict[str, Any]) -> dict[str, Any]:
    return {"sources": [SOURCE], "truncated": False}


def _run(
    monkeypatch: pytest.MonkeyPatch, question: str, turns: Sequence[Turn | str], **run: Any
) -> tuple[Any, list[Any], _Sized]:
    played = _Sized(turns)

    async def declared(_org: str, _namespaces: Sequence[str]) -> dict[str, DeclaredField]:
        return DECLARED

    monkeypatch.setattr(facet_reads, "declared", declared)
    monkeypatch.setattr(type(settings), "ch_users_per_statement", lambda _: True)
    answer, events = run_answer(
        monkeypatch,
        question,
        agent_model=played,
        tools_answer=_reads,
        reads=_catalogue,
        assistant_price_model=PRICED,
        assistant_answer_ceiling_usd=10.0,
        **run,
    )
    return answer, events, played


def _citations(events: list[Any]) -> dict[str, Any]:
    (event,) = [e for e in events if isinstance(e, dict) and e.get("object") == "loom.citations"]
    return event


def _fetched(answer: Any) -> int:
    return sum(r.op == "knowledge.get" for r in answer.state.receipts)


def test_a_sized_deployment_answers_a_long_thread_through_five_rounds_of_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer, events, played = _run(
        monkeypatch, "How do I restart the worker?", _rounds(), history=THREAD, **SIZED
    )
    event = _citations(events)
    assert (event["support"], event["wrapped_up"]) == (rule.SUPPORTED, False)
    assert event["history_used"]["read"] == len(THREAD) == 30
    assert _fetched(answer) == ROUNDS and len(played.sizes) == ROUNDS + 1
    assert {"loom_insights_query", "loom_knowledge_query"} <= set(played.offered[0])
    assert answer.state.input_tokens + answer.state.output_tokens < SIZED["assistant_max_tokens"]
    # The last request, the largest, fit under the wrap-up share of the context bound.
    share = settings.assistant_wrap_up_share * SIZED["assistant_max_context_bytes"]
    assert max(played.sizes) == played.sizes[-1] < share


def test_the_default_bounds_end_the_same_answer_after_one_round(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At the defaults the thread is cut to fit the history share, and the second turn
    is asked to finish: a turn the token budget, which counts a request's bytes, cannot
    hold, so the answer ends on it with one round read."""
    answer, events, played = _run(
        monkeypatch, "How do I restart the worker?", _rounds(), history=THREAD, **DEFAULTS
    )
    assert [
        e["trigger"] for e in events if isinstance(e, dict) and e.get("object") == "loom.wrap_up"
    ] == ["tokens"]
    assert events[-1]["error"]["reason"] == "token_budget"
    assert answer.state.history_used.read < len(THREAD)
    assert _fetched(answer) == 1 and len(played.sizes) == 1


def test_an_aggregate_question_counts_with_sql_charts_the_rows_and_cites_the_statement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sql = "SELECT toStartOfMonth(created) AS month, count() AS n FROM docs_late GROUP BY month"
    sets = {"late": {"contains": "deploy", "kinds": ["ticket"]}}
    ran = statement_of(sql, sets)
    hexdigest = hashlib.sha256(ran.encode()).hexdigest()
    digest = f"sha256:{hexdigest}/{len(ran)}"
    sent: list[str] = []

    def tools_answer(name: str, args: dict[str, Any]) -> dict[str, Any]:
        sent.append(name)
        if name == "loom_insights_query":
            return {
                "statement": ran,
                "columns": [{"name": "month", "type": "Date"}, {"name": "n", "type": "UInt64"}],
                "rows": [["2026-01-01", 5], ["2026-02-01", 7]],
                "sql_digest": digest,
                "doc_sets": [],
            }
        if name == "loom_insights_catalog":
            return {"tables": [{"name": "docs", "columns": [{"name": "source_uri"}]}]}
        return {"memory": {"results": []}, "knowledge": {"results": []}}

    monkeypatch.setattr(type(settings), "ch_users_per_statement", lambda _: True)
    chart = {"receipt": digest, "mark": "bar", "x": "month", "y": "n", "title": "Per month"}
    turns = [
        Turn(calls=[("loom_insights_query", {"sql": sql, "doc_sets": sets})]),
        Turn(calls=[(CHART_TOOL, chart)]),
        f"Twelve tickets mention a deploy.\n\n```sql\n{ran}\n```",
    ]
    work = request_work.begin()
    read = AnswerSet(NAMESPACE, (NAMESPACE,))
    ticket = runtime.Ticket(
        ORG, NAMESPACE, "answer-token", 1, "viewer", read, work=work, reader_digest="reader"
    )
    answer, events = run_answer(
        monkeypatch,
        "how many tickets per month mention a deploy?",
        turns=turns,
        tools_answer=tools_answer,
        reads=_catalogue,
        ticket=ticket,
        progress=True,
    )
    assert answer.state is not None and answer.state.corpus
    assert answer.state.planned == ["search.query", "insights.catalog"]
    assert sent[-1] == "loom_insights_query"
    event = _citations(events)
    assert event["support"] == rule.SUPPORTED
    assert [c["verified"] for c in event["citations"]] == [True]
    (counted,) = [s for s in event["steps"] if s["op"] == "insights.query"]
    assert counted["statement"] == ran
    # The chart plots the query's rows, after the text and before the citations.
    (charted,) = answer.charts
    assert (charted.receipt, charted.points) == (digest, 2)
    assert [(v["x"], v["y"]) for v in charted.spec["data"]["values"]] == [
        ("2026-01-01", 5),
        ("2026-02-01", 7),
    ]
    objects = [e.get("object") for e in events if isinstance(e, dict)]
    assert objects.index("loom.text_done") < objects.index("loom.chart")
    assert objects.index("loom.chart") < objects.index("loom.citations")
    assert event["charts_dropped"] == []
    columns = request_work_columns(work)
    assert columns["out_charts"] == f"{hexdigest[:12]}:bar:2"
    assert "out_charts_dropped" not in columns
