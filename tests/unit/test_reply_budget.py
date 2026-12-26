"""The reply budget (`server.transport.reply_budget`): the lowest of the call's, the
connection's and, over MCP, the transport's ceiling, and a reply fitted to it by its op's
shape, measured as each transport sends it."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

from server.code.api.models_common import _LessonsOut
from server.code.domain.units import reply_chars
from server.core.errors import BackendUnavailableError, ReplyBudgetTooSmallError
from server.core.read_envelope import (
    NextCall,
    ReplyBudget,
    bind_budget,
    budget_share,
    current_budget,
    value_at,
    with_values,
)
from server.knowledge.api.models_knowledge import KnowledgeListOutput
from server.knowledge.app.document_reads import list_resume
from server.memory.api.models_context_offload import ContextFetchOutput
from server.memory.api.models_decision import DecisionRow
from server.memory.api.models_search import MemorySearchOutput
from server.memory.app.context_offload import fetch_resume
from server.memory.domain import prompt_fence
from server.operations.registry import ALL_OPERATIONS, OPERATIONS_BY_NAME
from server.operations.reply_shape import DEFAULT_SHAPE, ReplyShape
from server.settings import settings
from server.transport import reply_budget as reply_budgets
from server.transport.mcp_outcome import _kept_hits
from server.transport.reply_budget import (
    CLIP_MARKER,
    CUT_NEXT_DROPPED,
    HTTP_MEASURE,
    LIVE_HANDLE_UNSTORED,
    MIN_MARGIN_CHARS,
    InvalidConnectionParam,
    Measure,
    connection_reply_chars,
    fit_answer,
    fit_reply,
    ledger_cut,
    reply_budget,
    without,
)

MCP_MEASURE = Measure(whole=reply_chars, ascii=True)
ITEMS = ReplyShape(kind="items", paths=("results",), narrow=("top_k",))
ROWS = ReplyShape(kind="rows", paths=("rows",), narrow=("limit", "sql"))
WHOLE = ReplyShape(kind="whole", narrow=("namespaces",))


def _hits(n: int, size: int = 300) -> list[dict[str, Any]]:
    return [{"key": f"k{i:02d}", "content": "x" * size} for i in range(n)]


async def _fit(
    payload: dict[str, Any],
    chars: int,
    shape: ReplyShape,
    *,
    bound_by: str = "call",
    measure: Measure = HTTP_MEASURE,
    **kw: Any,
):
    budget = ReplyBudget(chars, bound_by, kw.pop("clamped_from", None))  # type: ignore[arg-type]
    return await fit_reply(
        payload,
        budget,
        op=kw.pop("op", "memory.search"),
        args=kw.pop("args", {}),
        shape=shape,
        measure=measure,
        **kw,
    )


# ------------------------------------------------------------------ the bound


# What an MCP budget says of how the reply is sent: fenced, with the coverage line.
_MCP = {"fences_copied_text": True, "writes_coverage_line": True}


@pytest.mark.parametrize(
    ("call", "connection", "mcp", "expected"),
    [
        (40_000, 20_000, True, ReplyBudget(20_000, "connection", 40_000, **_MCP)),
        (5_000, 20_000, True, ReplyBudget(5_000, "call", None, **_MCP)),
        (100_000, None, True, ReplyBudget(48_000, "transport_ceiling", 100_000, **_MCP)),
        (None, None, True, ReplyBudget(48_000, "transport_ceiling", None, **_MCP)),
        (None, 9_000, True, ReplyBudget(9_000, "connection", None, **_MCP)),
        (None, None, False, ReplyBudget()),
        (100_000, None, False, ReplyBudget(100_000, "call", None)),
        (20_000, 20_000, True, ReplyBudget(20_000, "call", None, **_MCP)),
    ],
)
def test_the_budget_is_the_lowest_bound_and_names_it(call, connection, mcp, expected):
    """The lowest bound, named; an MCP budget says the reply is sent fenced, with the
    coverage sentence on a line of its own, an HTTP one that it is sent as it is."""
    assert reply_budget(call, connection, mcp=mcp) == expected


def test_the_transport_ceiling_is_read_on_every_call(monkeypatch):
    monkeypatch.setattr(settings, "mcp_reply_max_chars", 12_000)
    expected = ReplyBudget(12_000, "transport_ceiling", **_MCP)
    assert reply_budget(None, None, mcp=True) == expected


@pytest.mark.parametrize("raw", ["0", "-1", "1000001", "abc", "", "1e3", "٣"])
def test_a_connection_value_out_of_range_or_not_a_number_is_refused(raw):
    with pytest.raises(InvalidConnectionParam, match="from 1 to 1,000,000"):
        connection_reply_chars({"reply_chars": raw})


def test_a_connection_value_is_read_as_a_whole_number():
    assert connection_reply_chars({"reply_chars": "20000"}) == 20_000
    assert connection_reply_chars({}) is None


def test_a_connection_value_past_the_conversion_limit_is_refused_as_out_of_range():
    with pytest.raises(InvalidConnectionParam):
        connection_reply_chars({"reply_chars": "9" * 5_000})


def test_a_share_of_the_budget_lowers_it_for_the_body_alone():
    assert current_budget() == ReplyBudget()
    with budget_share(1_000):
        assert current_budget() == ReplyBudget(), "no budget: a share changes nothing"
    with bind_budget(ReplyBudget(8_000, "connection", 20_000)):
        with budget_share(3_000):
            assert current_budget() == ReplyBudget(3_000, "connection", 20_000)
        assert current_budget() == ReplyBudget(8_000, "connection", 20_000)
        with budget_share(None), budget_share(9_000):
            assert current_budget().chars == 8_000, "a larger share or none keeps the budget"
        with budget_share(-5):
            assert current_budget().chars == 0
    assert current_budget() == ReplyBudget()


# ------------------------------------------------------------------ items


async def test_items_drop_from_the_end_in_serve_order():
    payload = {"results": _hits(20), "abstain": False}
    one = HTTP_MEASURE.item(payload["results"][0])
    skeleton = HTTP_MEASURE.whole(
        {
            "results": [],
            "abstain": False,
            "truncated": True,
            "cut": {"reason": "reply_budget", "dropped": 20},
        }
    )
    fitted = await _fit(payload, skeleton + 12 * one + one // 2, ITEMS)
    kept = fitted.payload["results"]
    assert [h["key"] for h in kept] == [f"k{i:02d}" for i in range(12)]
    assert fitted.payload["truncated"] is True
    assert fitted.payload["cut"] == {"reason": "reply_budget", "dropped": 8}
    assert [h["key"] for h in fitted.dropped] == [f"k{i:02d}" for i in range(12, 20)]
    assert HTTP_MEASURE.whole(fitted.payload) <= skeleton + 12 * one + one // 2
    assert ledger_cut(fitted.cut) == "reply_budget:8:0"


async def test_a_reply_that_fits_is_served_as_it_is():
    payload = {"results": _hits(3)}
    fitted = await _fit(payload, 10_000, ITEMS)
    assert fitted.payload is payload and fitted.cut is None and fitted.dropped == []


async def test_one_hit_past_the_ceiling_is_clipped_and_keeps_its_own_next():
    hit = {"key": "k", "content": "é" * 60_000, "next": {"op": "knowledge.get", "arguments": {}}}
    fitted = await _fit(
        {"results": [hit]}, 48_000, ITEMS, bound_by="transport_ceiling", measure=MCP_MEASURE
    )
    (served,) = fitted.payload["results"]
    assert served["content"].endswith(CLIP_MARKER)
    assert served["next"] == hit["next"]
    assert fitted.payload["cut"] == {"reason": "transport_ceiling", "dropped": 0, "clipped": 1}
    assert reply_chars(fitted.payload) <= 48_000
    # An escaped character is six characters on the wire: the clip counts them.
    assert reply_chars(fitted.payload) > 48_000 - 64


async def test_a_clamped_call_value_is_named_in_applied_even_when_nothing_is_cut():
    fitted = await _fit(
        {"results": _hits(1)}, 48_000, ITEMS, bound_by="transport_ceiling", clamped_from=100_000
    )
    assert fitted.payload["applied"] == [
        {
            "field": "reply_chars",
            "requested": 100_000,
            "served": 48_000,
            "setting": "mcp_reply_max_chars",
        }
    ]
    assert fitted.cut is None
    by_connection = await _fit(
        {"results": [], "applied": [{"field": "top_k"}]},
        20_000,
        ITEMS,
        bound_by="connection",
        clamped_from=40_000,
    )
    assert by_connection.payload["applied"] == [
        {"field": "top_k"},
        {"field": "reply_chars", "requested": 40_000, "served": 20_000},
    ]


async def test_a_refusal_names_the_least_budget_and_a_retry_there_is_served():
    payload = {"results": _hits(5), "coverage": {"summary": "s" * 400}}
    with pytest.raises(ReplyBudgetTooSmallError) as refused:
        await _fit(payload, 50, ITEMS)
    least = refused.value.extra["min_reply_chars"]
    assert refused.value.extra["reason"] == "reply_budget_too_small"
    assert refused.value.extra["bound_by"] == "call"
    assert refused.value.extra["narrow"] == ["top_k"]
    assert f"at least {least}" in refused.value.extra["next_step"]
    fitted = await _fit(payload, least, ITEMS)
    assert HTTP_MEASURE.whole(fitted.payload) <= least
    assert fitted.payload["coverage"] == payload["coverage"]


async def test_a_filled_continuation_longer_than_its_placeholder_steps_back_until_it_fits():
    parked: list[tuple[int, int]] = []

    async def park(dropped: list[Any], kept: int) -> NextCall:
        parked.append((len(dropped), kept))
        return NextCall(op="memory.search", arguments={"page": "p" * 400})

    hits = [*_hits(8, 120), {"key": "short", "content": ""}]
    payload = {"results": hits}
    budget = HTTP_MEASURE.whole(payload) - 1
    fitted = await _fit(payload, budget, ITEMS, park=park)
    assert HTTP_MEASURE.whole(fitted.payload) <= budget
    served = len(fitted.payload["results"])
    assert fitted.payload["cut"]["dropped"] == len(hits) - served == len(fitted.dropped)
    # Each step parks the tail again from where it now starts.
    assert len(parked) >= 3
    assert [kept for _, kept in parked] == sorted((kept for _, kept in parked), reverse=True)
    assert all(n + kept == len(hits) for n, kept in parked)
    assert fitted.payload["cut"]["next"] == {
        "op": "memory.search",
        "arguments": {"page": "p" * 400},
    }


async def test_items_over_several_sections_drop_the_last_section_first():
    shape = ReplyShape(kind="items", paths=("memory.results", "knowledge.results"))
    payload = {"memory": {"results": _hits(3)}, "knowledge": {"results": _hits(3)}}
    one = HTTP_MEASURE.item(payload["memory"]["results"][0])
    base = HTTP_MEASURE.whole(
        {
            "memory": {"results": []},
            "knowledge": {"results": []},
            "truncated": True,
            "cut": {"reason": "reply_budget", "dropped": 6},
        }
    )
    fitted = await _fit(payload, base + 4 * one + 2, shape)
    assert len(fitted.payload["memory"]["results"]) == 3
    assert len(fitted.payload["knowledge"]["results"]) == 1
    assert payload["knowledge"]["results"] == _hits(3), "the handler's payload is not changed"


def _counted(measure: Measure) -> tuple[Measure, list[int]]:
    """`measure`, with each full measure it makes recorded by its result."""
    calls: list[int] = []

    def whole(payload: dict[str, Any]) -> int:
        calls.append(measure.whole(payload))
        return calls[-1]

    return dataclasses.replace(measure, whole=whole), calls


@pytest.mark.parametrize(("handle", "steps_back"), [("p" * 8, False), ("p" * 4_000, True)])
async def test_fitting_many_items_measures_the_whole_reply_a_fixed_number_of_times(
    handle: str, steps_back: bool
):
    """Besides the measure that finds the reply over: the skeleton, the result, and one
    per step back (each parks the tail again), which a continuation no longer than its
    placeholder never takes."""
    parked: list[int] = []

    async def park(dropped: list[Any], kept: int) -> NextCall:
        parked.append(kept)
        return NextCall(op="memory.search", arguments={"page": handle})

    measure, calls = _counted(HTTP_MEASURE)
    payload = {"results": _hits(500, 200)}
    fitted = await _fit(payload, 40_000, ITEMS, measure=measure, park=park)
    assert 0 < len(fitted.payload["results"]) < 500
    steps = len(parked) - 1
    assert (steps > 0) is steps_back
    assert len(calls) == 1 + 2 + steps
    assert calls[-1] <= 40_000


async def test_fitting_a_long_range_measures_the_whole_reply_a_fixed_number_of_times():
    out = ContextFetchOutput(found=True, blob_key="b", content="é" * 1_000_000, offset=0)
    measure, calls = _counted(MCP_MEASURE)
    fitted = await _fit(
        out.model_dump(mode="json"),
        48_000,
        _fetch_shape(),
        measure=measure,
        op="context.fetch",
        args={"blob_key": "b"},
        result=out,
    )
    assert 0 < len(fitted.payload["content"]) < 1_000_000
    # The uncut answer, the least reply with its continuation, the cut that keeps the most
    # beside it, whose continuation names a longer offset, and the cut short by that.
    assert len(calls) == 4 and calls[-1] <= 48_000


def _fenced_chars(payload: dict[str, Any]) -> int:
    """The structured content of `payload` as MCP counts it when it sends it fenced."""
    return reply_chars(prompt_fence.fence_untrusted(payload, "0a1b2c3d")[0])


FENCED_MEASURE = Measure(whole=_fenced_chars, ascii=True, fenced=True)


def _copied_precedents(n: int) -> list[dict[str, Any]]:
    """`n` decisions copied from outside Loom, as `decision.precedents` lists them. The
    fence reads a decision's text by the key that holds the decision
    (`prompt_fence.UNTRUSTED_FIELDS_UNDER`)."""
    return [
        DecisionRow(
            memory_key=f"decision/export-queue-{i:02d}",
            namespace="team",
            source_class="imported",
            category="deploy",
            scenario=f"Which queue carries the nightly export of region {i}",
            reasoning="The shared queue drops a job that runs past its lease.",
            outcome="The export runs on its own queue with a two hour lease.",
            alternatives=["Keep the shared queue", "Split the export in two"],
            decision_maker="Ana",
            realized_outcome="No export was dropped in the month after.",
        ).model_dump(mode="json")
        for i in range(n)
    ]


@pytest.mark.parametrize("path", ["precedents", "found.precedents"])
def test_an_item_is_measured_with_the_fences_its_lists_key_brings(path: str) -> None:
    """On a transport that sends its reply fenced, each item of a list measures what it
    adds to the reply measured whole, for a reply of one, two and three items: the list is
    fenced under its own key, the last of its path. Fails when an item is fenced with no
    key above it, which leaves out the text the fence reads by that key (a copied
    decision's, under `precedents`)."""
    rows = _copied_precedents(3)

    def sent(n: int) -> int:
        held: Any = rows[:n]
        for key in reversed(path.split(".")):
            held = {key: held}
        return FENCED_MEASURE.whole(held)

    for count in (1, 2, 3):
        # A list's first item is sent with no separator before it.
        shares = [sent(n) - sent(n - 1) + (0 if n > 1 else 2) for n in range(1, count + 1)]
        assert FENCED_MEASURE.entries(path, rows[:count]) == shares, count
    assert FENCED_MEASURE.entry(path, rows[1]) == sent(2) - sent(1)
    # A value with no list above it is fenced by its own fields alone.
    assert FENCED_MEASURE.item(rows[1]) < sent(2) - sent(1)


def test_an_item_under_a_key_that_brings_no_fence_measures_as_it_does_alone() -> None:
    """A list under a key the fence reads no field by (`results`) measures each copied item
    that holds no field the fence reads on an answer's own record as the item is fenced
    alone, and a transport that fences nothing measures it as it is."""
    hits = [{**hit, "source_class": "imported"} for hit in _hits(3)]
    alone = [FENCED_MEASURE.item(hit) for hit in hits]
    assert FENCED_MEASURE.entries("results", hits) == alone
    assert FENCED_MEASURE.entries("memory.results", hits) == alone
    assert all(size > reply_chars(hit) + 2 for size, hit in zip(alone, hits, strict=True))
    assert MCP_MEASURE.entries("results", hits) == [reply_chars(hit) + 2 for hit in hits]
    assert HTTP_MEASURE.entries("results", hits) == [HTTP_MEASURE.item(hit) for hit in hits]


def test_an_item_under_a_key_that_leaves_a_field_unfenced_measures_it_as_written() -> None:
    """An outline entry's title is its heading, which the fence leaves as written under
    `sections` (`prompt_fence.UNFENCED_FIELDS_UNDER`): a copied entry measures what the
    reply sends, less than the entry fenced alone."""
    entries = [
        {"title": f"Rollout {i}", "path": f"rollout-{i}", "source_class": "imported"}
        for i in range(2)
    ]
    sent = MCP_MEASURE.entries("sections", entries)
    assert FENCED_MEASURE.entries("sections", entries) == sent
    assert all(FENCED_MEASURE.item(e) > size for e, size in zip(entries, sent, strict=True))


@pytest.mark.parametrize(
    ("shape", "paths"),
    [
        (OPERATIONS_BY_NAME["decision.precedents"].reply_shape, ("precedents",)),
        (
            dataclasses.replace(ITEMS, paired=(("results", "precedents"),)),
            ("results", "precedents"),
        ),
    ],
    ids=("the fitted list", "a list paired with it"),
)
async def test_a_cut_of_items_fenced_by_their_lists_key_parks_its_tail_once(
    shape: ReplyShape | None, paths: tuple[str, ...]
) -> None:
    """A cut of copied decisions, held in the fitted list or in a list paired with it
    (`ReplyShape.paired`), keeps the prefix its items' measures name: the whole reply is
    measured to find it over, for its skeleton and for the result, and the tail is parked
    once. Fails when an item is measured without the fences its list's key brings: the
    cut then keeps a prefix that does not fit, and steps back an item at a time, parking
    the tail again at each step."""
    parked: list[int] = []

    async def park(dropped: list[Any], kept: int) -> NextCall:
        parked.append(kept)
        return NextCall(op="decision.precedents", arguments={"page": "p" * 64})

    assert shape is not None
    measure, calls = _counted(FENCED_MEASURE)
    lists = {"results": _hits(12, 100), "precedents": _copied_precedents(12)}
    payload = {path: lists[path] for path in paths}
    budget = FENCED_MEASURE.whole(payload) // 2
    fitted = await _fit(
        payload, budget, shape, measure=measure, park=park, op="decision.precedents"
    )
    kept = len(fitted.payload[paths[0]])
    assert 0 < kept < 12 and calls[-1] <= budget
    assert all(len(fitted.payload[path]) == kept for path in paths)
    assert (parked, len(calls)) == ([kept], 3)
    # The next item is left out for want of room, not by a low estimate.
    next_item = sum(FENCED_MEASURE.entry(path, payload[path][kept]) for path in paths)
    assert budget - calls[-1] < next_item


_PLAIN = ReplyShape(kind="items", paths=("rows",), narrow=("limit",))


@pytest.mark.parametrize(
    ("rows", "clipped"),
    [
        ([{"source_uri": f"doc/{i}", "description": "d" * 3_000} for i in range(3)], True),
        ([{"source_uri": f"doc/{i}", "title": "t" * 3_000} for i in range(3)], False),
    ],
    ids=("a text field to clip", "nothing to clip"),
)
async def test_a_retry_at_the_least_budget_serves_an_item_whole_or_clipped(
    rows: list[dict[str, Any]], clipped: bool
):
    payload = {"rows": rows, "notes": "n" * 600}
    skeleton = {**payload, "rows": [], "truncated": True}
    base = HTTP_MEASURE.whole({**skeleton, "cut": {"reason": "reply_budget", "dropped": 3}})
    # Below the skeleton, and above it with room for no item, not even a clipped one.
    for chars in (50, base + 10):
        with pytest.raises(ReplyBudgetTooSmallError) as refused:
            await _fit(payload, chars, _PLAIN, op="knowledge.list")
        least = refused.value.extra["min_reply_chars"]
        fitted = await _fit(payload, least, _PLAIN, op="knowledge.list")
        (served,) = fitted.payload["rows"]
        assert served["source_uri"] == "doc/0"
        assert served.get("description", "").endswith(CLIP_MARKER) is clipped
        assert fitted.payload["cut"]["dropped"] == 2
        assert HTTP_MEASURE.whole(fitted.payload) <= least


def _cursor_resume(args: Any, _result: Any, kept: int) -> NextCall:
    return NextCall(op="knowledge.list", arguments={**args, "cursor": "c" * 150})


@pytest.mark.parametrize(
    ("rows", "clipped"),
    [
        ([{"source_uri": f"doc/{i}", "description": "d" * 3_000} for i in range(3)], True),
        ([{"source_uri": f"doc/{i}", "title": "t" * 3_000} for i in range(3)], False),
    ],
    ids=("a text field to clip", "nothing to clip"),
)
async def test_a_retry_at_the_least_budget_serves_an_item_beside_the_cursor_it_names(
    rows: list[dict[str, Any]], clipped: bool
) -> None:
    """The least a refusal names counts the continuation the reply names, here a cursor of
    the answer's own sent twice (`cut.next` and `next_cursor`), not the skeleton's
    placeholder: a retry at it serves an item."""
    shape = dataclasses.replace(
        _PLAIN, resume=_cursor_resume, resume_field=("next_cursor", "cursor")
    )
    payload = {"rows": rows, "next_cursor": None}
    with pytest.raises(ReplyBudgetTooSmallError) as refused:
        await _fit(payload, 50, shape, op="knowledge.list")
    least = refused.value.extra["min_reply_chars"]
    fitted = await _fit(payload, least, shape, op="knowledge.list")
    (served,) = fitted.payload["rows"]
    assert served.get("description", "").endswith(CLIP_MARKER) is clipped
    assert fitted.payload["next_cursor"] == fitted.payload["cut"]["next"]["arguments"]["cursor"]
    assert HTTP_MEASURE.whole(fitted.payload) <= least


async def test_a_refusal_after_a_clip_that_overflows_names_the_least_reply() -> None:
    """A budget past the skeleton that a clip of the first item overflows once the
    continuation is filled in is refused for the least reply, as a budget below the
    skeleton is, not for the size of the clip it tried: a retry at it is served."""
    shape = dataclasses.replace(
        _PLAIN, resume=_cursor_resume, resume_field=("next_cursor", "cursor")
    )
    rows = [{"source_uri": f"doc/{i}", "description": "d" * 3_000} for i in range(3)]
    payload = {"rows": rows, "next_cursor": None}
    with pytest.raises(ReplyBudgetTooSmallError) as below:
        await _fit(payload, 50, shape, op="knowledge.list")
    least = below.value.extra["min_reply_chars"]
    with pytest.raises(ReplyBudgetTooSmallError) as clipped:
        await _fit(payload, 400, shape, op="knowledge.list")
    assert clipped.value.extra["min_reply_chars"] == least
    fitted = await _fit(payload, least, shape, op="knowledge.list")
    assert [r["source_uri"] for r in fitted.payload["rows"]] == ["doc/0"]


async def test_a_retry_at_the_least_budget_counts_what_rides_with_an_item_it_cannot_clip() -> None:
    """With the text block the longer half of the reply with no item (a sentence before its
    JSON, here), and an item that cannot be clipped written outside ASCII, the sum the cut
    checks, the skeleton plus the item and the entry paired with it, both escaped, is the
    larger size: a refusal names it, and a retry at it serves the item."""
    lead = "s" * 2_000

    def whole(payload: dict[str, Any]) -> int:
        escaped = json.dumps(payload, default=str)
        return max(len(lead) + len(json.dumps(payload, ensure_ascii=False)), len(escaped))

    measure = Measure(whole=whole, ascii=True)
    shape = dataclasses.replace(_PLAIN, paired=(("rows", "notes"),))
    rows = [{"source_uri": f"doc/{i}", "title": "港" * 200} for i in range(3)]
    payload = {"rows": rows, "notes": ["注" * 200 for _ in rows]}
    with pytest.raises(ReplyBudgetTooSmallError) as refused:
        await _fit(payload, 50, shape, measure=measure, op="knowledge.list")
    least = refused.value.extra["min_reply_chars"]
    fitted = await _fit(payload, least, shape, measure=measure, op="knowledge.list")
    assert [r["source_uri"] for r in fitted.payload["rows"]] == ["doc/0"]
    assert len(fitted.payload["notes"]) == 1
    assert whole(fitted.payload) <= least


async def test_a_clip_cuts_a_text_field_and_never_an_address():
    hit = {"source_uri": "doc/" + "a" * 3_000, "description": "d" * 2_000, "title": "t"}
    fitted = await _fit({"rows": [hit]}, 4_000, _PLAIN, op="knowledge.list")
    (served,) = fitted.payload["rows"]
    assert served["source_uri"] == hit["source_uri"] and served["title"] == "t"
    assert served["description"].endswith(CLIP_MARKER)
    with pytest.raises(ReplyBudgetTooSmallError):
        await _fit({"rows": [{"source_uri": hit["source_uri"]}]}, 2_000, _PLAIN)


async def test_a_reply_within_its_budget_names_the_rest_its_parker_names():
    """An answer that holds part of a list (a parked page that read some of its refs) is
    cut within its budget too: it keeps every item and names the rest its parker names.
    A parker that names none leaves the reply as it is."""
    asked: list[tuple[int, int]] = []

    async def park(dropped: list[Any], kept: int) -> NextCall | None:
        asked.append((len(dropped), kept))
        return NextCall(op="knowledge.search", arguments={"page": "page/k@7"})

    payload = {"results": _hits(3, 100)}
    fitted = await _fit(payload, 10_000, ITEMS, park=park, op="knowledge.search")
    assert fitted.payload["results"] == payload["results"] and fitted.dropped == []
    assert fitted.payload["truncated"] is True
    assert fitted.payload["cut"] == {
        "reason": "reply_budget",
        "dropped": 0,
        "next": {"op": "knowledge.search", "arguments": {"page": "page/k@7"}},
    }
    assert {dropped for dropped, _ in asked} == {0}

    async def done(dropped: list[Any], kept: int) -> NextCall | None:
        return None

    assert (await _fit(payload, 10_000, ITEMS, park=done)).payload is payload


def _shed_extra(_args: Any, item: Any, _render: Any) -> Any | None:
    """An item without its `extra`, which it carries beside its own fields."""
    if "extra" not in item:
        return None
    return {k: v for k, v in item.items() if k != "extra"}


async def test_a_reply_that_fits_once_shed_names_the_rest_its_parker_names() -> None:
    """A reply that fits once its items shed what they carry is served uncut only as any
    reply that fits is: when no parker names the rest of the answer. Else it is cut as
    shed, every item kept, with the rest its parker names."""
    shape = dataclasses.replace(ITEMS, shed=_shed_extra)
    lean = {"results": _hits(3, 100)}
    payload = {"results": [{**hit, "extra": "y" * 300} for hit in lean["results"]]}
    chars = HTTP_MEASURE.whole(lean) + 200

    async def park(dropped: list[Any], kept: int) -> NextCall | None:
        return NextCall(op="knowledge.search", arguments={"page": "page/k@7"})

    async def done(dropped: list[Any], kept: int) -> NextCall | None:
        return None

    cut = await _fit(payload, chars, shape, park=park, op="knowledge.search")
    served = await _fit(payload, chars, shape, park=done, op="knowledge.search")

    assert cut.payload["results"] == lean["results"] and cut.dropped == []
    assert cut.payload["cut"] == {
        "reason": "reply_budget",
        "dropped": 0,
        "next": {"op": "knowledge.search", "arguments": {"page": "page/k@7"}},
    }
    assert served.payload == lean


async def _refused(dropped: list[Any], kept: int) -> NextCall | None:
    raise RuntimeError("insert refused")


async def test_a_parker_that_cannot_store_cuts_with_no_next_and_says_so(caplog):
    """A parker whose page cannot be stored leaves the reply cut with no `next`, logged,
    and the reply's `degraded` names it after the notes the answer carried. The request's
    own notes gain nothing, which a later parker of the reply would store with its page.
    A continuation that is no parker's is no page handle: its failure fails the fit."""
    from server.observability import degradations

    degradations.begin()
    payload = {"results": _hits(10), "degraded": ["rerank: input_order_kept"]}
    budget = HTTP_MEASURE.whole(payload) // 2
    with caplog.at_level("WARNING", logger="server.transport.reply_budget"):
        fitted = await _fit(payload, budget, ITEMS, park=_refused)
    assert HTTP_MEASURE.whole(fitted.payload) <= budget
    assert fitted.payload["cut"]["dropped"] > 0 and "next" not in fitted.payload["cut"]
    assert fitted.payload["degraded"] == [
        "rerank: input_order_kept",
        f"memory.search: {CUT_NEXT_DROPPED} (RuntimeError)",
    ]
    assert "insert refused" in caplog.text
    assert degradations.current() == []

    def broken(args: Any, result: Any, kept: int) -> NextCall | None:
        raise RuntimeError("no such cursor")

    with pytest.raises(RuntimeError, match="no such cursor"):
        await _fit(payload, budget, dataclasses.replace(ITEMS, resume=broken))


async def test_a_parker_that_cannot_store_is_tried_once_however_far_the_cut_steps_back(caplog):
    """The note of a failed store can outgrow the `next` the cut was measured with: each
    step back cuts the reply with no `next` again, and never tries the store again."""
    tries: list[int] = []

    async def refused(dropped: list[Any], kept: int) -> NextCall | None:
        tries.append(kept)
        raise BackendUnavailableError("the page store refused the insert " + "x" * 200)

    payload = {"results": _hits(60, 10)}
    budget = HTTP_MEASURE.whole(payload) // 2
    with caplog.at_level("WARNING", logger="server.transport.reply_budget"):
        fitted = await _fit(payload, budget, ITEMS, park=refused)
    served = len(fitted.payload["results"])
    assert HTTP_MEASURE.whole(fitted.payload) <= budget
    assert len(tries) == 1 and served < tries[0], "the cut stepped back past the failed store"
    assert fitted.payload["cut"]["dropped"] == 60 - served and "next" not in fitted.payload["cut"]
    assert caplog.text.count("reply cut page not stored") == 1


async def test_a_cut_that_names_no_next_keeps_the_continuation_a_next_reads_past():
    """A continuation of the answer's own that a cut's `next` reads past (a listing's page
    of its next documents, which a parked page continues to) goes when the cut names a
    `next`, and stays when it names none, so the reply still names where the answer goes
    on."""
    shape = ReplyShape(
        kind="items", paths=("knowledge.results",), replaced_by_next=("knowledge.cut",)
    )
    own = {"reason": "limit", "next": {"op": "search.query", "arguments": {"page": "page/l@0"}}}
    payload = {"knowledge": {"results": _hits(10), "cut": own}}
    budget = HTTP_MEASURE.whole(payload) // 2

    async def parks(dropped: list[Any], kept: int) -> NextCall | None:
        return NextCall(op="search.query", arguments={"page": "page/c@0"})

    parked = await _fit(payload, budget, shape, park=parks, op="search.query")
    assert "cut" not in parked.payload["knowledge"]
    assert parked.payload["cut"]["next"]["arguments"] == {"page": "page/c@0"}
    unstored = await _fit(payload, budget, shape, park=_refused, op="search.query")
    assert unstored.payload["knowledge"]["cut"] == own and "next" not in unstored.payload["cut"]
    assert HTTP_MEASURE.whole(unstored.payload) <= budget


async def test_a_page_within_its_budget_that_names_its_rest_is_no_counted_cut(monkeypatch):
    """A page whose reply fits but names the rest of its list carries a cut that left
    nothing out: the ledger row records it, and the reply-cut count, which says how often
    budgets cut replies, does not. A reply cut to its budget is counted."""
    from server.core import request_work
    from server.knowledge.api.models_knowledge import KnowledgeSearchInput, KnowledgeSearchOutput
    from server.operations.registry import OPERATIONS_BY_NAME
    from server.transport import reply_budget as budgets

    counted: list[str] = []
    ledger: list[str] = []
    monkeypatch.setattr(
        budgets.metrics, "record_reply_cut", lambda op_class, reason: counted.append(reason)
    )
    monkeypatch.setattr(
        request_work, "note_reply", lambda chars, cut="": ledger.append(cut) if cut else None
    )

    def parker(result: Any, auth: Any, input: Any) -> Any:
        async def park(dropped: list[Any], kept: int) -> NextCall:
            return NextCall(op="knowledge.search", arguments={"page": "page/k@7"})

        return park

    monkeypatch.setitem(budgets.PARKERS, "knowledge.search", parker)
    op = OPERATIONS_BY_NAME["knowledge.search"]
    asked = KnowledgeSearchInput(org="acme", namespace="team", query="plan")
    out = KnowledgeSearchOutput(results=[], embedding_model="m")
    payload = {"results": _hits(20)}

    async def fitted(chars: int) -> Any:
        with bind_budget(ReplyBudget(chars, "call")):
            return await budgets.fit_answer(
                op, out, payload, input_obj=asked, auth=None, measure=HTTP_MEASURE
            )

    page = await fitted(50_000)
    assert page.cut is not None and page.cut.dropped == 0
    assert ledger == ["reply_budget:0:0"] and counted == []
    cut = await fitted(2_000)
    assert cut.cut is not None and cut.cut.dropped
    assert counted == ["reply_budget"]


# --------------------------------------------- what an answer holds for this caller alone

NOTES = [{"key": f"n{i}", "content": "y" * 300, "private": True} for i in range(3)]
_LISTED = {"private_total": 3, "private_namespace": "personal-ada"}
# Per op whose answer carries the caller's private notes: the answer without them, and them.
BESIDE = {
    "memory.search": ({"results": _hits(20)}, {"private_results": NOTES}),
    "search.query": ({"memory": {"results": _hits(20)}}, {"memory.private_results": NOTES}),
    "memory.list": ({"entries": _hits(20)}, {"private_entries": NOTES, **_LISTED}),
}


async def _answered(
    name: str,
    payload: dict[str, Any],
    chars: int,
    result: Any = None,
    more: dict[str, Any] | None = None,
    measure: Measure = HTTP_MEASURE,
) -> Any:
    op = OPERATIONS_BY_NAME[name]
    if more is None:
        more = {"agent": "a"} if name == "memory.list" else {"query": "plan"}
    asked = op.input_model.model_validate({"org": "acme", "namespace": "team", **more})
    with bind_budget(ReplyBudget(chars, "call")):
        return await fit_answer(op, result, payload, input_obj=asked, auth=None, measure=measure)


@pytest.mark.parametrize("name", list(BESIDE))
async def test_private_notes_never_cost_a_reply_a_row(name, monkeypatch):
    """A reply holds the rows it would hold with no note, over its budget and within it, and
    of the notes what the budget has room for."""
    monkeypatch.setattr(reply_budgets, "PARKERS", {})
    team, notes = BESIDE[name]
    path, *about = notes
    both = with_values(team, notes)
    size = HTTP_MEASURE.whole(team)

    for chars in (1_500, size - 1, size):
        alone = await _answered(name, team, chars)
        fitted = await _answered(name, both, chars)
        assert without(fitted.payload, [*notes, "degraded"]) == alone.payload, chars
        assert fitted.kept == {**alone.kept, path: (0, 0, 3)}
        assert HTTP_MEASURE.whole(fitted.payload) <= chars

    # Room for one note, and for the word that the others are missing.
    some = await _answered(name, both, size + 700)
    assert value_at(some.payload, path) == NOTES[:1] and some.kept == {path: (0, 1, 3)}
    assert {k: some.payload[k] for k in about} == {k: notes[k] for k in about}
    assert some.payload["degraded"] == [f"{name}: private_notes_unread"] and some.cut is None
    assert HTTP_MEASURE.whole(some.payload) <= size + 700

    every = await _answered(name, both, HTTP_MEASURE.whole(both))
    assert every.payload == both and every.kept == {}


LESSONS = [
    {"path": "a.py", "memory_key": f"m{i}", "namespace": "team", "excerpt": "z" * 300}
    for i in range(3)
]
# Per op whose answer carries lessons: its own rows and a call to it.
WITH_LESSONS = {
    "code.search": ({"results": _hits(20)}, {"query": "plan"}),
    "code.grep": ({"matches": _hits(20)}, {"pattern": "plan"}),
    "code.read": ({"results": _hits(20)}, {"path": "a.py"}),
    "code.callers": ({"edges": _hits(20)}, {"name": "f"}),
    "code.callees": ({"edges": _hits(20)}, {"name": "f"}),
    "code.impact": ({"impacted_symbols": _hits(20)}, {"name": "f"}),
    "code.enclosing": ({"results": _hits(20)}, {"locations": ["a.py:1"]}),
    "code.outline": ({"declarations": _hits(20)}, {"path": "a.py"}),
}


# MCP's measure of a reply: its JSON with every non-ASCII character escaped.
MCP_MEASURE = Measure(whole=reply_chars, ascii=True)


async def _with_lessons(
    name: str, payload: dict[str, Any], chars: int, measure: Measure = HTTP_MEASURE
) -> Any:
    return await _answered(name, payload, chars, more=WITH_LESSONS[name][1], measure=measure)


@pytest.mark.parametrize("measure", [HTTP_MEASURE, MCP_MEASURE], ids=["http", "mcp"])
@pytest.mark.parametrize("name", list(WITH_LESSONS))
async def test_lessons_never_cost_a_reply_a_row_or_fail_it(name, measure, monkeypatch):
    """A code answer holds the rows it would hold with no lessons, over its budget and
    within it, is never refused for them, and of the lessons holds the first that fit,
    adding the others to `lessons_left_out`, as either transport measures its reply."""
    monkeypatch.setattr(reply_budgets, "PARKERS", {})
    own, _ = WITH_LESSONS[name]
    lessons = {"lessons": LESSONS, "lessons_left_out": 2}
    both = {**own, **lessons}
    size = measure.whole(own)

    for chars in (1_500, size - 1, size):
        alone = await _with_lessons(name, own, chars, measure)
        fitted = await _with_lessons(name, both, chars, measure)
        assert without(fitted.payload, list(lessons)) == alone.payload, chars
        assert fitted.kept == {**alone.kept, "lessons": (0, 0, 3)}
        assert measure.whole(fitted.payload) <= chars

    # Room for the count of every lesson and for no lesson.
    counted = {**own, "lessons_left_out": 5}
    none = await _with_lessons(name, both, measure.whole(counted), measure)
    assert none.payload == counted and none.kept == {"lessons": (0, 0, 3)}

    # Room for one lesson and the count of the others.
    one = {**own, "lessons": LESSONS[:1], "lessons_left_out": 4}
    some = await _with_lessons(name, both, measure.whole(one), measure)
    assert some.payload == one
    assert some.kept == {"lessons": (0, 1, 3)} and some.cut is None

    # An answer that counts no lesson yet counts those the reply leaves out.
    uncounted = await _with_lessons(name, {**own, "lessons": LESSONS}, measure.whole(one), measure)
    assert uncounted.payload == {**own, "lessons": LESSONS[:1], "lessons_left_out": 2}

    every = await _with_lessons(name, both, measure.whole(both), measure)
    assert every.payload == both and every.kept == {}


async def test_a_cut_code_answer_continues_in_its_rows_with_its_lessons_on_each_page(
    monkeypatch,
):
    """An op cut by the default shape names a `next` in its own rows, never in its lessons:
    following it serves every row once, in order, with no `set_changed`, and each page
    holds the first lessons that fit the room its rows leave and counts the others."""
    monkeypatch.setattr(reply_budgets, "PARKERS", {})
    own, call = WITH_LESSONS["code.grep"]
    answer = {**own, "lessons": LESSONS, "lessons_left_out": 0}
    served: list[Any] = []
    lessons_held: list[int] = []
    resume: dict[str, Any] = {}
    for _ in range(len(own["matches"])):
        page = await _answered("code.grep", answer, 2_700, more={**call, **resume})
        assert "set_changed" not in page.payload
        held = page.payload.get("lessons", [])
        assert held == LESSONS[: len(held)]
        assert page.payload["lessons_left_out"] == len(LESSONS) - len(held)
        served += page.payload["matches"]
        lessons_held.append(len(held))
        if page.cut is None:
            break
        resume = {
            k: v
            for k, v in page.payload["cut"]["next"]["arguments"].items()
            if k.startswith("reply_")
        }
    assert served == own["matches"]
    # The full pages had room for no lesson; the last, with fewer rows, holds one.
    assert lessons_held == [0, 0, 1]


def test_every_op_that_carries_lessons_fits_them_beside_its_rows():
    """Each op whose answer carries file lessons fits its rows without them and then the
    lessons its reply has room for, counted in `lessons_left_out`, and is one the test above
    runs; but a task pack, whose lessons are the items its shape pages."""
    carrying = {
        name
        for name, op in OPERATIONS_BY_NAME.items()
        if isinstance(op.output_model, type) and issubclass(op.output_model, _LessonsOut)
    }
    assert carrying - {"code.context_pack"} == set(WITH_LESSONS)
    for name in WITH_LESSONS:
        shape = OPERATIONS_BY_NAME[name].reply_shape
        assert shape is not None and shape.spare == ("lessons", "lessons_left_out"), name
        assert shape.spare_left_out == "lessons_left_out", name


async def test_the_ledgers_cut_counts_no_private_note(monkeypatch):
    """An `all_mine` search ranks the caller's notes among the team's rows: the ledger row,
    filed in the team, counts the rows of the team its reply carried and left out."""
    from server.core import request_work

    monkeypatch.setattr(reply_budgets, "PARKERS", {})
    noted: dict[str, Any] = {}
    monkeypatch.setattr(request_work, "note_reply", lambda chars, cut="": noted.update(cut=cut))
    monkeypatch.setattr(
        request_work, "narrow_reply_carried", lambda op, carried: noted.update(carried=carried)
    )
    rows = _hits(6)
    for i in (1, 4, 5):
        rows[i] |= {"private": True, "namespace": "personal-ada"}
    out = MemorySearchOutput(results=[], embedding_model="m")
    out._team_part = out.model_copy()

    async def cut_at(kept: int) -> dict[str, Any]:
        room = HTTP_MEASURE.whole({"results": rows[:kept]}) + 200
        fitted = await _answered("memory.search", {"results": rows}, room, out)
        assert len(fitted.payload["results"]) == kept
        return noted

    assert await cut_at(2) == {"cut": "reply_budget:2:0", "carried": {"results": (0, 1, 3)}}
    # None of the team's rows was left out: to the team the reply is not cut.
    assert await cut_at(4) == {"cut": "", "carried": {"results": (0, 3, 3)}}


def test_a_text_summary_prints_the_notes_its_reply_holds():
    full = {"memory": {"results": _hits(1), "private_results": NOTES}}
    note = {"degraded": ["search.query: private_notes_unread"]}
    sent = {"memory": {"results": _hits(1), "private_results": NOTES[:1]}, **note}
    shape = OPERATIONS_BY_NAME["search.query"].reply_shape
    assert _kept_hits(full, sent, shape) == (sent, None)
    assert _kept_hits(full, full, shape) == (full, None)


async def test_a_step_back_to_the_last_item_clips_it_rather_than_serve_none():
    async def park(dropped: list[Any], kept: int) -> NextCall:
        return NextCall(op="memory.search", arguments={"page": "p" * 900})

    hits = _hits(3, 1_000)
    budget = 1_900
    fitted = await _fit({"results": hits}, budget, ITEMS, park=park)
    (served,) = fitted.payload["results"]
    assert served["key"] == "k00" and served["content"].endswith(CLIP_MARKER)
    assert fitted.payload["cut"] == {
        "reason": "reply_budget",
        "dropped": 2,
        "clipped": 1,
        "next": {"op": "memory.search", "arguments": {"page": "p" * 900}},
    }
    assert HTTP_MEASURE.whole(fitted.payload) <= budget


# ------------------------------------------------------------------ rows


async def test_rows_drop_with_no_continuation():
    rows = [[i, "v" * 50] for i in range(30)]
    payload = {"columns": ["a", "b"], "rows": rows, "row_count": 30, "truncated": False}
    fitted = await _fit(payload, 1_000, ROWS, op="insights.query")
    served = fitted.payload["rows"]
    assert served == rows[: len(served)] and 0 < len(served) < 30
    assert fitted.payload["row_count"] == len(served)
    assert "next" not in fitted.payload["cut"]
    assert fitted.payload["cut"]["dropped"] == 30 - len(served)


@pytest.mark.parametrize(
    ("op", "other_hits", "documents"),
    [
        (
            "search.query",
            {"memory": {"results": _hits(3)}, "knowledge": {"results": []}},
            {"knowledge": {"results": _hits(3)}},
        ),
        ("knowledge.search", {"results": [], "live": {"results": _hits(3)}}, {"results": _hits(3)}),
    ],
)
async def test_a_refusal_offers_snippet_chars_only_for_an_answer_with_document_hits(
    op, other_hits, documents
):
    """Fails when a refusal measured as HTTP sends the reply offers `snippet_chars`, which
    cuts document hits only, for an answer of other hits alone: a caller who follows the hint
    is refused again."""
    shape = OPERATIONS_BY_NAME[op].reply_shape
    assert shape is not None and "snippet_chars" in shape.narrow
    for payload, offered in (
        (other_hits, [field for field in shape.narrow if field != "snippet_chars"]),
        ({**other_hits, **documents}, list(shape.narrow)),
    ):
        with pytest.raises(ReplyBudgetTooSmallError) as refused:
            await _fit(payload, 50, shape, op=op)
        assert refused.value.extra["narrow"] == offered


async def test_one_row_past_a_connection_budget_is_refused_with_no_larger_reply_chars():
    payload = {"columns": ["a"], "rows": [["v" * 5_000]], "row_count": 1}
    with pytest.raises(ReplyBudgetTooSmallError) as refused:
        await _fit(payload, 2_000, ROWS, bound_by="connection", op="insights.query")
    extra = refused.value.extra
    assert extra["bound_by"] == "connection"
    assert extra["narrow"] == ["limit", "sql"]
    assert "Retry with reply_chars" not in extra["next_step"]
    assert "sql (select fewer columns, or aggregate)" in extra["next_step"]
    assert extra["min_reply_chars"] > 5_000
    assert refused.value.message.endswith(extra["next_step"])


# ------------------------------------------------------------------ ranges


def _fetch_shape() -> ReplyShape:
    return ReplyShape(
        kind="ranges",
        paths=("content",),
        narrow=("limit", "pattern"),
        resume=fetch_resume,
        resume_field=("next_offset", "offset"),
    )


async def test_a_fetch_cut_by_characters_continues_where_the_served_text_ends():
    text = "".join(chr(ord("a") + i % 26) for i in range(20_000))
    out = ContextFetchOutput(
        found=True,
        blob_key="b",
        content=text,
        total_chars=50_000,
        offset=1_000,
        next_offset=21_000,
    )
    args = {"blob_key": "b", "offset": 1_000, "limit": 20_000}
    fitted = await _fit(
        out.model_dump(mode="json"),
        8_000,
        _fetch_shape(),
        op="context.fetch",
        args=args,
        result=out,
    )
    served = fitted.payload["content"]
    assert text.startswith(served) and 0 < len(served) < len(text)
    assert fitted.payload["next_offset"] == 1_000 + len(served)
    assert fitted.payload["cut"]["next"] == {
        "op": "context.fetch",
        "arguments": {**args, "offset": 1_000 + len(served)},
    }
    assert fitted.payload["cut"]["clipped"] == 1
    assert HTTP_MEASURE.whole(fitted.payload) <= 8_000


async def test_a_range_cut_names_the_least_reply_with_its_own_continuation() -> None:
    """A cut of a text led by a run of whitespace the page can hold keeps it through its
    first non-blank character, and a refusal names the least reply that does, measured
    with the continuation it names, here longer than the skeleton's placeholder: a retry
    at that budget is served past the whitespace, and a budget one short of the reply
    through that character is served the whitespace alone, up to it."""
    text = " " * 5 + "x" * 1_000

    def resume(_args: Any, _result: Any, kept: int) -> NextCall:
        return NextCall(op="context.fetch", arguments={"offset": kept, "pad": "p" * 300})

    shape = ReplyShape(kind="ranges", paths=("content",), narrow=("limit",), resume=resume)
    with pytest.raises(ReplyBudgetTooSmallError) as refused:
        await _fit({"content": text}, 50, shape, op="context.fetch")
    least = refused.value.extra["min_reply_chars"]
    served = (await _fit({"content": text}, least, shape, op="context.fetch")).payload
    assert served["content"].strip() and text.startswith(served["content"])
    assert HTTP_MEASURE.whole(served) <= least
    # One short of the reply through the first "x": the page holds the five spaces.
    short = least - MIN_MARGIN_CHARS + 4
    blank = (await _fit({"content": text}, short, shape, op="context.fetch")).payload
    assert blank["content"] == " " * 5 and HTTP_MEASURE.whole(blank) <= short


async def test_a_leading_whitespace_run_longer_than_the_ceiling_is_paged() -> None:
    """A fetched text led by more whitespace than the transport ceiling holds is served a
    page of it, never refused for a budget no call can send."""
    text = " " * 60_000 + "x"
    out = ContextFetchOutput(found=True, blob_key="b", content=text, offset=0)
    fitted = await _fit(
        out.model_dump(mode="json"),
        48_000,
        _fetch_shape(),
        bound_by="transport_ceiling",
        measure=MCP_MEASURE,
        op="context.fetch",
        args={"blob_key": "b"},
        result=out,
    )
    served = fitted.payload["content"]
    assert served and not served.strip() and len(served) < 60_000
    assert fitted.payload["next_offset"] == len(served)
    assert MCP_MEASURE.whole(fitted.payload) <= 48_000


async def test_a_range_cut_with_no_continuation_serves_no_page_of_whitespace() -> None:
    """A range with no continuation serves no page of the whitespace that leads its text,
    which no call could read on from: it is refused for the reply through the first
    non-blank character, and a retry at that budget is served past the whitespace."""
    text = " " * 300 + "x" * 1_000
    shape = ReplyShape(kind="ranges", paths=("content",), narrow=("limit",))
    with pytest.raises(ReplyBudgetTooSmallError) as refused:
        await _fit({"content": text}, 200, shape, op="knowledge.get")
    least = refused.value.extra["min_reply_chars"]
    served = (await _fit({"content": text}, least, shape, op="knowledge.get")).payload
    assert served["content"].strip() and text.startswith(served["content"])
    assert HTTP_MEASURE.whole(served) <= least


async def test_a_range_cut_whose_continuation_outgrows_its_text_stops_at_its_floor() -> None:
    """A continuation that grows faster than the text a cut keeps sends the cut's retries
    below the first non-blank character of a text led by a run of whitespace the page
    holds: the cut stops there, at the least reply, which the budget a refusal names
    serves."""
    text = " " * 5 + "x" * 1_000

    def resume(_args: Any, _result: Any, kept: int) -> NextCall:
        return NextCall(op="context.fetch", arguments={"pad": "p" * (2 * kept)})

    shape = ReplyShape(kind="ranges", paths=("content",), narrow=("limit",), resume=resume)
    with pytest.raises(ReplyBudgetTooSmallError) as refused:
        await _fit({"content": text}, 50, shape, op="context.fetch")
    least = refused.value.extra["min_reply_chars"]
    served = (await _fit({"content": text}, least, shape, op="context.fetch")).payload
    assert served["content"] == text[:6]
    assert HTTP_MEASURE.whole(served) <= least


def test_a_fetch_by_pattern_skips_the_matches_served_whole():
    content = "\n".join([*(f"{n}: match {'m' * 40}" for n in range(1, 6)), "7- context", "9: last"])
    out = ContextFetchOutput(found=True, blob_key="b", content=content, offset=10)
    args = {"blob_key": "b", "pattern": "match", "offset": 10}
    cut_in_third = content.index("3:") + 5
    nxt = fetch_resume(args, out, cut_in_third)
    assert nxt == NextCall(op="context.fetch", arguments={**args, "offset": 12})
    # No match line served whole: the one cut short is skipped, so the walk goes on.
    assert fetch_resume(args, out, 4) == NextCall(
        op="context.fetch", arguments={**args, "offset": 11}
    )
    assert fetch_resume(args, out.model_copy(update={"found": False}), 4) is None


async def test_a_range_cut_that_keeps_no_character_is_refused_and_its_retry_reads_on():
    out = ContextFetchOutput(found=True, blob_key="b", content="x" * 5_000, offset=40)
    payload = out.model_dump(mode="json")
    args = {"blob_key": "b", "offset": 40}
    base = HTTP_MEASURE.whole(payload) - 5_000
    with pytest.raises(ReplyBudgetTooSmallError) as refused:
        await _fit(payload, base + 40, _fetch_shape(), op="context.fetch", args=args, result=out)
    least = refused.value.extra["min_reply_chars"]
    fitted = await _fit(payload, least, _fetch_shape(), op="context.fetch", args=args, result=out)
    served = len(fitted.payload["content"])
    assert served >= 1
    assert fitted.payload["cut"]["next"]["arguments"]["offset"] == 40 + served


async def test_the_call_input_is_dumped_only_for_a_cut(monkeypatch):
    """Most replies fit: `fit_answer` dumps the call's input only when a cut builds a
    continuation from it, and then once."""
    from server.memory.api.models_context_offload import ContextFetchInput
    from server.operations.registry import OPERATIONS_BY_NAME
    from server.transport.reply_budget import fit_answer

    dumps: list[dict[str, Any]] = []
    real = ContextFetchInput.model_dump

    def counted(self: ContextFetchInput, **kw: Any) -> dict[str, Any]:
        dumps.append(kw)
        return real(self, **kw)

    monkeypatch.setattr(ContextFetchInput, "model_dump", counted)
    op = OPERATIONS_BY_NAME["context.fetch"]
    asked = ContextFetchInput(org="acme", namespace="team", agent="a", blob_key="b", offset=40)
    out = ContextFetchOutput(found=True, blob_key="b", content="x" * 5_000, offset=40)
    payload = out.model_dump(mode="json")

    async def fitted(chars: int) -> Any:
        with bind_budget(ReplyBudget(chars, "call")):
            return await fit_answer(
                op, out, payload, input_obj=asked, auth=None, measure=HTTP_MEASURE
            )

    assert (await fitted(50_000)).payload is payload and dumps == []
    cut = (await fitted(2_000)).payload
    assert cut["cut"]["next"]["arguments"]["offset"] == 40 + len(cut["content"])
    assert len(dumps) == 1


async def test_text_of_a_read_with_no_declared_shape_is_cut_in_its_longest_field():
    payload = {"title": "t", "body": "b" * 9_000, "note": "n" * 100}
    fitted = await _fit(payload, 2_000, ReplyShape(kind="ranges"), op="knowledge.get")
    assert fitted.payload["title"] == "t" and fitted.payload["note"] == "n" * 100
    assert payload["body"].startswith(fitted.payload["body"])
    assert "next" not in fitted.payload["cut"]


async def test_a_default_shape_cuts_the_largest_list_or_the_longest_text():
    recall = {"turns": _hits(40), "query_tokens": ["alpha", "beta"], "order": "recent"}
    fitted = await _fit(recall, 4_000, DEFAULT_SHAPE, op="memory.recall")
    assert fitted.payload["query_tokens"] == ["alpha", "beta"]
    assert 0 < len(fitted.payload["turns"]) < 40
    assert fitted.payload["cut"]["dropped"] == 40 - len(fitted.payload["turns"])
    document = {"content": "c" * 9_000, "tags": ["a", "b"], "title": "t"}
    fitted = await _fit(document, 2_000, DEFAULT_SHAPE, op="knowledge.get")
    assert document["content"].startswith(fitted.payload["content"])
    assert fitted.payload["tags"] == ["a", "b"] and fitted.payload["cut"]["clipped"] == 1
    with pytest.raises(ReplyBudgetTooSmallError):
        await _fit({"results": {"k": "v" * 5_000}}, 1_000, DEFAULT_SHAPE, op="memory.bulk_get")


async def test_an_answer_is_read_as_a_page_only_by_a_shape_that_names_its_span():
    """Fails when the guard reads a `range` or `complete` the answer of a shape with no
    `span` carries as a page's, or offers the fields of a shape that names one to narrow
    by to an answer that holds no span."""
    span = {"char_start": 0, "char_end": 9_000}
    answer = {"content": "c" * 9_000, "range": span, "complete": True, "evidence": "complete"}
    unpaged = ReplyShape(kind="self", narrow=("limit",))
    fitted = (await _fit(answer, 2_000, unpaged, op="code.read")).payload
    assert (fitted["range"], fitted["complete"], fitted["evidence"]) == (span, True, "complete")
    paged = ReplyShape(
        kind="self",
        paths=("content",),
        span="range",
        narrow=("chars",),
        derived=(("content", ("range",)),),
    )
    fitted = (await _fit(answer, 2_000, paged, op="knowledge.get")).payload
    assert "range" not in fitted and (fitted["complete"], fitted["evidence"]) == (False, "partial")
    cases = ((unpaged, {}, ["limit"]), (paged, {"range": span}, ["chars"]), (paged, {}, []))
    for shape, held, narrow in cases:
        with pytest.raises(ReplyBudgetTooSmallError) as refused:
            await _fit({"content": "c" * 9_000, **held}, 20, shape, op="knowledge.get")
        assert refused.value.extra["narrow"] == narrow, held


# ------------------------------------------------------------------ whole


async def test_a_whole_reply_is_never_cut():
    payload = {"namespaces": [{"name": "acme", "turns": ["t" * 1_000] * 29}], "truncated": False}
    size = HTTP_MEASURE.whole(payload)
    assert 29_000 < size < 50_000
    assert (await _fit(payload, 50_000, WHOLE, op="erasure.speaker_preview")).payload is payload

    async def park(dropped: list[Any], kept: int) -> NextCall:
        raise AssertionError("a whole reply parks nothing")

    with pytest.raises(ReplyBudgetTooSmallError) as refused:
        await _fit(payload, 20_000, WHOLE, op="erasure.speaker_preview", park=park)
    assert refused.value.extra["min_reply_chars"] == size + MIN_MARGIN_CHARS
    assert refused.value.extra["narrow"] == ["namespaces"]
    assert payload["namespaces"][0]["turns"] == ["t" * 1_000] * 29


# ------------------------------------------------------------------ list resume


async def test_a_cut_list_resumes_after_its_last_row_served():
    out = KnowledgeListOutput(rows=[])
    out._row_cursor = lambda i: f"cursor-after-{i}"
    rows = [{"source_uri": f"doc/{i}", "title": "t" * 200} for i in range(10)]
    shape = ReplyShape(
        kind="items",
        paths=("rows",),
        narrow=("limit",),
        resume=list_resume,
        resume_field=("next_cursor", "cursor"),
    )
    args = {"namespace": "acme", "limit": 10}
    fitted = await _fit(
        {"rows": rows, "next_cursor": None},
        1_500,
        shape,
        op="knowledge.list",
        args=args,
        result=out,
    )
    kept = len(fitted.payload["rows"])
    assert 0 < kept < 10
    assert fitted.payload["next_cursor"] == f"cursor-after-{kept - 1}"
    assert fitted.payload["cut"]["next"]["arguments"] == {
        **args,
        "cursor": f"cursor-after-{kept - 1}",
    }


async def test_a_cut_list_with_no_row_cursors_drops_the_cursor_past_its_rows():
    """A stale_since page has no row cursors: a cut names no continuation, and the page's
    own cursor, which points past every row it held, is not served beside the cut."""
    rows = [{"source_uri": f"doc/{i}", "description": "d" * 200} for i in range(10)]
    shape = ReplyShape(
        kind="items",
        paths=("rows",),
        narrow=("limit",),
        resume=list_resume,
        resume_field=("next_cursor", "cursor"),
    )
    fitted = await _fit(
        {"rows": rows, "next_cursor": "past-the-tenth-row"},
        1_500,
        shape,
        op="knowledge.list",
        args={"namespace": "acme", "order": "stale_since"},
        result=KnowledgeListOutput(rows=[]),
    )
    assert 0 < len(fitted.payload["rows"]) < 10
    assert fitted.payload["next_cursor"] is None
    assert "next" not in fitted.payload["cut"]


def test_a_list_with_no_row_cursors_has_no_continuation():
    assert list_resume({}, KnowledgeListOutput(rows=[]), 3) is None
    out = KnowledgeListOutput(rows=[])
    out._row_cursor = lambda i: "c"
    assert list_resume({}, out, 0) is None


def test_the_mcp_measure_counts_escapes_as_the_wire_does():
    value = {"t": "日本\u202e"}
    assert MCP_MEASURE.item(value) == len(json.dumps(value)) + 2
    assert (
        HTTP_MEASURE.item(value)
        == len(json.dumps(value, ensure_ascii=False, separators=(",", ":"))) + 1
    )
    assert MCP_MEASURE.prefix("é" * 10, 13) == 2
    assert HTTP_MEASURE.prefix("é" * 10, 3) == 3


async def test_a_cut_last_page_without_a_cursor_field_gets_a_null_one():
    """MCP's lean shape drops a null `next_cursor`: a cut of the last page still carries the
    field, so a client paging by it does not read the page as complete."""
    out = KnowledgeListOutput(rows=[])
    out._row_cursor = lambda i: f"cursor-after-{i}"
    rows = [{"source_uri": f"doc/{i}", "title": "t" * 200} for i in range(10)]
    shape = ReplyShape(
        kind="items",
        paths=("rows",),
        narrow=("limit",),
        resume=list_resume,
        resume_field=("next_cursor", "cursor"),
    )
    fitted = await _fit(
        {"rows": rows},
        1_500,
        shape,
        op="knowledge.list",
        args={"namespace": "acme"},
        result=out,
        measure=MCP_MEASURE,
    )
    kept = len(fitted.payload["rows"])
    assert fitted.payload["next_cursor"] == f"cursor-after-{kept - 1}"
    unresumed = await _fit(
        {"rows": rows},
        1_500,
        shape,
        op="knowledge.list",
        args={},
        result=KnowledgeListOutput(rows=[]),
        measure=MCP_MEASURE,
    )
    assert "next_cursor" in unresumed.payload and unresumed.payload["next_cursor"] is None


async def test_every_op_in_the_catalogue_is_reachable_under_the_mcp_ceiling():
    """The catalogue is past the MCP ceiling: each page fits it and names, in `next` and
    `next_cursor`, the call that lists the ops after the last it kept, and the pages list
    every op once, in name order. With no budget the catalogue is served whole."""
    op = OPERATIONS_BY_NAME["ops.capabilities"]
    budget = reply_budget(None, None, mcp=True)
    assert op.reply_shape is not None and budget.chars is not None
    args: dict[str, Any] = {}
    names: list[str] = []
    pages = 0
    while True:
        out = await op.handler(op.input_model(**args))
        payload = out.model_dump(mode="json")
        fitted = await fit_reply(
            payload,
            budget,
            op=op.name,
            args=args,
            shape=op.reply_shape,
            measure=MCP_MEASURE,
            result=out,
        )
        assert MCP_MEASURE.whole(fitted.payload) <= budget.chars
        names += [o["name"] for o in fitted.payload["ops"]]
        pages += 1
        if fitted.cut is None:
            assert fitted.payload["next_cursor"] is None
            break
        call = fitted.payload["cut"]["next"]
        assert call["op"] == op.name
        assert call["arguments"]["cursor"] == fitted.payload["next_cursor"] == names[-1]
        args = call["arguments"]
    assert pages > 1 and names == sorted(o.name for o in ALL_OPERATIONS)
    whole = await op.handler(op.input_model())
    served = await fit_reply(
        whole.model_dump(mode="json"),
        ReplyBudget(),
        op=op.name,
        args={},
        shape=op.reply_shape,
        measure=HTTP_MEASURE,
        result=whole,
    )
    assert served.cut is None and [o["name"] for o in served.payload["ops"]] == names


# ------------------------------------------------------------------ what an answer carries


READER = ReplyShape(
    kind="items",
    paths=("results",),
    narrow=("top_k",),
    derived=(("results", ("reader_block", "reader_instructions")),),
)


def _reader_answer(n: int) -> dict[str, Any]:
    hits = [{"memory_key": f"note-{i:02d}", "content": f"excerpt {i:02d} " * 20} for i in range(n)]
    block = "\n\n".join(f"[note-{i:02d}] " + hit["content"] for i, hit in enumerate(hits))
    return {"results": hits, "reader_block": block, "reader_instructions": "Cite each key."}


async def test_a_cut_drops_the_reader_block_with_the_hits_it_was_rendered_from():
    payload = _reader_answer(12)
    fitted = await _fit(payload, HTTP_MEASURE.whole(payload) // 3, READER)
    body = json.dumps(fitted.payload)
    served = {hit["memory_key"] for hit in fitted.payload["results"]}
    assert 0 < len(served) < 12
    assert "reader_block" not in fitted.payload and "reader_instructions" not in fitted.payload
    left_out = {f"note-{i:02d}" for i in range(12)} - served
    assert not any(key in body for key in left_out), "an excerpt of a hit left out was served"


async def test_a_cut_that_clips_the_one_hit_drops_its_reader_block():
    payload = _reader_answer(1)
    payload["results"][0]["content"] = "long " * 2_000
    fitted = await _fit(payload, 2_000, READER)
    assert fitted.payload["cut"]["clipped"] == 1
    assert "reader_block" not in fitted.payload


async def test_a_cut_of_another_section_keeps_the_reader_block():
    shape = ReplyShape(
        kind="items",
        paths=("memory.results", "knowledge.results"),
        derived=(("memory.results", ("memory.reader_block",)),),
    )
    memory = _reader_answer(3)
    payload = {
        "memory": {"results": memory["results"], "reader_block": memory["reader_block"]},
        "knowledge": {"results": _hits(10)},
    }
    fitted = await _fit(payload, HTTP_MEASURE.whole(payload) - 1_000, shape)
    assert len(fitted.payload["memory"]["results"]) == 3
    assert fitted.payload["memory"]["reader_block"] == memory["reader_block"]
    assert 0 < len(fitted.payload["knowledge"]["results"]) < 10


def _folded(n: int) -> list[dict[str, Any]]:
    return [
        {**hit, "alternates": [{"ref": f"copy-{hit['key']}", "why": "same_text"}]}
        for hit in _hits(n)
    ]


async def test_a_cut_of_folded_hits_leaves_out_the_count_of_their_copies():
    """`dedupe_collapsed` counts the copies of every hit an answer held: a cut that leaves
    out a hit leaves it out, so the copies a page of the cut counts are counted once. A
    cut of another section of `search.query` keeps the knowledge section's count."""
    knowledge = OPERATIONS_BY_NAME["knowledge.search"].reply_shape
    unified = OPERATIONS_BY_NAME["search.query"].reply_shape
    assert knowledge is not None and unified is not None
    payload = {"results": _folded(10), "dedupe_collapsed": {"same_text": 10}}
    fitted = await _fit(payload, HTTP_MEASURE.whole(payload) // 2, knowledge)
    assert 0 < len(fitted.payload["results"]) < 10
    assert "dedupe_collapsed" not in fitted.payload
    section = {"results": _folded(3), "dedupe_collapsed": {"same_text": 3}}
    payload = {"knowledge": section, "tracker": {"results": _hits(10)}}
    fitted = await _fit(payload, HTTP_MEASURE.whole(payload) - 1_000, unified)
    assert fitted.payload["knowledge"] == section
    assert 0 < len(fitted.payload["tracker"]["results"]) < 10
    payload = {"knowledge": {**section, "results": _folded(10)}}
    fitted = await _fit(payload, HTTP_MEASURE.whole(payload) // 2, unified)
    assert "dedupe_collapsed" not in fitted.payload["knowledge"]


async def test_a_cut_the_answer_carried_is_merged_with_the_fits():
    payload = {"results": _hits(20), "truncated": True, "cut": {"reason": "cap", "dropped": 5}}
    fitted = await _fit(payload, HTTP_MEASURE.whole(payload) // 2, ITEMS)
    dropped = 20 - len(fitted.payload["results"])
    assert fitted.payload["cut"] == {"reason": "cap", "dropped": 5 + dropped}
    assert fitted.cut is not None
    assert (fitted.cut.reason, fitted.cut.dropped) == ("reply_budget", dropped)
    assert ledger_cut(fitted.cut) == f"reply_budget:{dropped}:0"


async def test_a_default_cut_never_shortens_an_envelope_field():
    payload = {
        "entries": _hits(6, 200),
        "ignored_args": [f"unknown_{i}" for i in range(400)],
        "degraded": ["answer: partial " * 40],
    }
    fitted = await _fit(payload, HTTP_MEASURE.whole(payload) - 600, DEFAULT_SHAPE)
    assert fitted.payload["ignored_args"] == payload["ignored_args"]
    assert fitted.payload["degraded"] == payload["degraded"]
    assert 0 < len(fitted.payload["entries"]) < 6
    assert fitted.kept == {"entries": (0, len(fitted.payload["entries"]), 6)}


# ------------------------------------------------------------------ live items

LIVE = ReplyShape(
    kind="items",
    paths=("results", "live.results"),
    narrow=("top_k",),
    live_paths=("live.results",),
)


def _live(n: int, size: int = 40) -> list[dict[str, Any]]:
    return [
        {"id": f"l{i}", "provider": "drive", "title": f"Doc {i}", "content": "y" * size}
        for i in range(n)
    ]


class _Parkers:
    """A stored parker and a live one that record what each was given."""

    def __init__(self, live_call: NextCall | None = None) -> None:
        self.stored: list[tuple[list[str], int]] = []
        self.live: list[tuple[list[str], int]] = []
        self.live_answer = live_call

    async def park(self, dropped: list[Any], kept: int) -> NextCall:
        self.stored.append(([item["key"] for item in dropped], kept))
        return NextCall(op="search.query", arguments={"page": "page/p@0"})

    async def park_live(self, dropped: list[Any], kept: int) -> NextCall | None:
        self.live.append(([item["id"] for item in dropped], kept))
        return self.live_answer


_NEXT_LIVE = NextCall(
    op="live.query",
    arguments={"org": "acme", "handle": "lh_acme_" + "0" * 32, "offset": 0, "limit": 3},
)


async def test_a_cut_parks_its_stored_items_and_stores_its_live_items_apart():
    """Live items come last: a cut that leaves out a stored item leaves out every live
    one, parks the stored ones alone and hands the live ones to their own parker, and
    names both calls; the counts and the ledger hold both."""
    parkers = _Parkers(_NEXT_LIVE)
    payload = {"results": _hits(3, 600), "live": {"results": _live(3)}}
    base = HTTP_MEASURE.whole({"results": _hits(2, 600), "live": {"results": []}})
    fitted = await _fit(
        payload,
        base + 500,
        LIVE,
        op="search.query",
        park=parkers.park,
        park_live=parkers.park_live,
    )
    assert [h["key"] for h in fitted.payload["results"]] == ["k00", "k01"]
    assert fitted.payload["live"]["results"] == []
    assert parkers.stored and all(keys == ["k02"] and kept == 2 for keys, kept in parkers.stored)
    assert parkers.live == [(["l0", "l1", "l2"], 0)], "stored once for the live items kept"
    cut = fitted.payload["cut"]
    assert cut["dropped"] == 4 and "clipped" not in cut
    assert cut["next"] == {"op": "search.query", "arguments": {"page": "page/p@0"}}
    assert cut["next_live"] == {"op": "live.query", "arguments": _NEXT_LIVE.arguments}
    assert (fitted.live_dropped, fitted.live_handle) == (3, True)
    assert ledger_cut(fitted.cut, live=3, live_handle=True) == "reply_budget:4:0:3:true"


async def test_a_cut_of_live_items_alone_names_no_stored_page():
    """A cut that keeps every stored item asks no stored parker and names no `next`."""
    parkers = _Parkers(_NEXT_LIVE)
    payload = {"results": _hits(2, 100), "live": {"results": _live(3, 400)}}
    budget = HTTP_MEASURE.whole(payload) - 300
    fitted = await _fit(
        payload, budget, LIVE, op="search.query", park=parkers.park, park_live=parkers.park_live
    )
    assert len(fitted.payload["results"]) == 2
    kept_live = len(fitted.payload["live"]["results"])
    assert kept_live < 3
    assert parkers.stored == []
    assert parkers.live == [([f"l{i}" for i in range(kept_live, 3)], kept_live)]
    cut = fitted.payload["cut"]
    assert "next" not in cut and cut["next_live"]["op"] == "live.query"
    assert cut["dropped"] == 3 - kept_live == fitted.live_dropped
    assert HTTP_MEASURE.whole(fitted.payload) <= budget


async def test_the_live_handle_is_stored_once_for_the_cut_the_fit_settles_on():
    """A stored page longer than its placeholder steps the cut back, parking the stored
    items again at each step; the live handle is stored once, for the cut the fit settles
    on, since every step measured the live placeholder, which is at least as long."""
    parkers = _Parkers(_NEXT_LIVE)
    long_page = NextCall(op="search.query", arguments={"page": "p" * 600})

    async def park(dropped: list[Any], kept: int) -> NextCall:
        parkers.stored.append(([item["key"] for item in dropped], kept))
        return long_page

    payload = {"results": _hits(10, 100), "live": {"results": _live(3)}}
    budget = HTTP_MEASURE.whole({"results": _hits(8, 100), "live": {"results": []}}) + 300
    fitted = await _fit(
        payload, budget, LIVE, op="search.query", park=park, park_live=parkers.park_live
    )
    assert len({kept for _, kept in parkers.stored}) > 1, "the cut stepped back"
    kept = len(fitted.payload["results"])
    assert parkers.stored[-1][1] == kept < 8
    assert parkers.live == [(["l0", "l1", "l2"], 0)]
    assert fitted.payload["cut"]["next_live"] == {
        "op": "live.query",
        "arguments": _NEXT_LIVE.arguments,
    }
    assert (fitted.live_dropped, fitted.live_handle) == (3, True)
    assert HTTP_MEASURE.whole(fitted.payload) <= budget


async def test_a_live_store_that_names_no_handle_leaves_the_counts():
    """A live parker that stores nothing (the store refused or failed) leaves no
    `next_live`, which the reply's `degraded` names after the notes the answer carried:
    the cut still counts the live items it left out."""
    parkers = _Parkers(None)
    payload = {
        "results": _hits(1, 100),
        "live": {"results": _live(3, 400)},
        "degraded": ["rerank: input_order_kept"],
    }
    budget = HTTP_MEASURE.whole(payload) - 300
    fitted = await _fit(
        payload, budget, LIVE, op="search.query", park=parkers.park, park_live=parkers.park_live
    )
    cut = fitted.payload["cut"]
    assert "next_live" not in cut and "next" not in cut
    assert fitted.payload["degraded"] == [
        "rerank: input_order_kept",
        f"search.query: {LIVE_HANDLE_UNSTORED}",
    ]
    assert cut["dropped"] == fitted.live_dropped > 0
    assert fitted.live_handle is False
    assert (
        ledger_cut(fitted.cut, live=fitted.live_dropped)
        == f"reply_budget:{fitted.live_dropped}:0:{fitted.live_dropped}:false"
    )


@pytest.mark.parametrize("measure", [HTTP_MEASURE, MCP_MEASURE], ids=["http", "mcp"])
async def test_the_note_of_an_unstored_live_handle_fits_where_its_placeholder_did(
    measure: Measure,
):
    """The note takes less room than the `next_live` placeholder the cut was measured
    with, so the reply that names it stays within every budget the cut fits."""
    payload = {"results": _hits(2, 60), "live": {"results": _live(4, 120)}}
    parkers = _Parkers(None)
    kw: dict[str, Any] = {
        "op": "knowledge.search",
        "measure": measure,
        "park": parkers.park,
        "park_live": parkers.park_live,
    }
    with pytest.raises(ReplyBudgetTooSmallError) as refused:
        await _fit(payload, 1, LIVE, **kw)
    for budget in range(refused.value.extra["min_reply_chars"], measure.whole(payload)):
        fitted = await _fit(payload, budget, LIVE, **kw)
        assert fitted.payload["degraded"] == [f"knowledge.search: {LIVE_HANDLE_UNSTORED}"]
        assert measure.whole(fitted.payload) <= budget, budget


async def test_a_cut_of_live_items_alone_keeps_the_room_of_the_stored_page():
    """A cut that keeps every stored item names no `next`, so the live items after them
    take the room the skeleton kept for it."""
    parkers = _Parkers(_NEXT_LIVE)
    # The stored page repeats the call's arguments: here about 400 characters.
    args = {"org": "acme", "query": "q" * 300}
    payload = {"results": _hits(1, 100), "live": {"results": _live(4, 150)}}
    kept = {
        "results": _hits(1, 100),
        "live": {"results": _live(4, 150)[:2]},
        "truncated": True,
        "cut": {
            "reason": "reply_budget",
            "dropped": 2,
            "next_live": {"op": "live.query", "arguments": _NEXT_LIVE.arguments},
        },
    }
    # The skeleton's live placeholder names a longer handle than the real one.
    budget = HTTP_MEASURE.whole(kept) + 40
    fitted = await _fit(
        payload,
        budget,
        LIVE,
        op="search.query",
        args=args,
        park=parkers.park,
        park_live=parkers.park_live,
    )
    assert [h["id"] for h in fitted.payload["live"]["results"]] == ["l0", "l1"]
    assert "next" not in fitted.payload["cut"] and parkers.stored == []
    assert HTTP_MEASURE.whole(fitted.payload) <= budget


async def test_one_stored_item_before_live_items_is_measured_without_the_stored_page():
    """Keeping the one stored item, clipped or whole, leaves out live items alone and
    names no `next`: the clip takes the room the stored page would have, and a refusal
    names the least budget of a reply without it."""
    parkers = _Parkers(_NEXT_LIVE)
    # The stored page repeats the call's arguments: here about 400 characters.
    args = {"org": "acme", "query": "q" * 300}
    payload = {"results": _hits(1, 5_000), "live": {"results": _live(3)}}
    served = {
        "results": [{"key": "k00", "content": "x" * 200 + CLIP_MARKER}],
        "live": {"results": []},
        "truncated": True,
        "cut": {
            "reason": "reply_budget",
            "dropped": 3,
            "clipped": 1,
            "next_live": {"op": "live.query", "arguments": _NEXT_LIVE.arguments},
        },
    }
    budget = HTTP_MEASURE.whole(served)
    kw: dict[str, Any] = {"op": "search.query", "args": args, "park_live": parkers.park_live}
    fitted = await _fit(payload, budget, LIVE, park=parkers.park, **kw)
    [hit] = fitted.payload["results"]
    assert hit["content"].endswith(CLIP_MARKER) and len(hit["content"]) > 150 + len(CLIP_MARKER)
    assert fitted.payload["live"]["results"] == [] and parkers.stored == []
    assert "next" not in fitted.payload["cut"] and fitted.payload["cut"]["clipped"] == 1
    assert HTTP_MEASURE.whole(fitted.payload) <= budget
    with pytest.raises(ReplyBudgetTooSmallError) as refused:
        await _fit(payload, 200, LIVE, park=parkers.park, **kw)
    least = refused.value.extra["min_reply_chars"]
    fitted = await _fit(payload, least, LIVE, park=parkers.park, **kw)
    # Within the placeholder's slack of the reply it names, not a stored page above it.
    assert 0 <= least - HTTP_MEASURE.whole(fitted.payload) < 64


async def test_every_stored_item_before_live_items_is_measured_without_the_stored_page():
    """Keeping every stored item leaves out live items alone and names no `next`: short
    stored items are kept whole within a budget the stored page alone would overrun, and
    a refusal names the least budget of the reply that keeps them."""
    parkers = _Parkers(_NEXT_LIVE)
    # The stored page repeats the call's arguments: here about 400 characters, far more
    # than the two stored items take.
    args = {"org": "acme", "query": "q" * 300}
    payload = {"results": _hits(2, 30), "live": {"results": _live(3, 400)}}
    kept = {
        "results": _hits(2, 30),
        "live": {"results": []},
        "truncated": True,
        "cut": {
            "reason": "reply_budget",
            "dropped": 3,
            "next_live": {"op": "live.query", "arguments": _NEXT_LIVE.arguments},
        },
    }
    # The skeleton's live placeholder names a longer handle than the real one.
    budget = HTTP_MEASURE.whole(kept) + 40
    stored_page = {"op": "search.query", "arguments": {**args, "page": "0" * 64}}
    assert HTTP_MEASURE.whole({**kept, "cut": {**kept["cut"], "next": stored_page}}) > budget
    kw: dict[str, Any] = {"op": "search.query", "args": args, "park_live": parkers.park_live}
    fitted = await _fit(payload, budget, LIVE, park=parkers.park, **kw)
    assert fitted.payload["results"] == _hits(2, 30)
    assert fitted.payload["live"]["results"] == [] and parkers.stored == []
    assert "next" not in fitted.payload["cut"] and "clipped" not in fitted.payload["cut"]
    assert HTTP_MEASURE.whole(fitted.payload) <= budget
    with pytest.raises(ReplyBudgetTooSmallError) as refused:
        await _fit(payload, 200, LIVE, park=parkers.park, **kw)
    least = refused.value.extra["min_reply_chars"]
    assert least - MIN_MARGIN_CHARS <= budget, "the reply that keeps both, with no stored page"
    fitted = await _fit(payload, least, LIVE, park=parkers.park, **kw)
    assert fitted.payload["results"] == _hits(2, 30) and "next" not in fitted.payload["cut"]


async def test_a_least_reply_without_a_parker_names_no_next_for_live_items_alone():
    """Fails when the least reply a refusal names counts a `next` the cut never names:
    without a parker, the cut that keeps the one stored item, clipped, before live items
    leaves out live items alone and names no resume call, so the least is that reply."""
    resumed = NextCall(op="search.query", arguments={"cursor": "c" * 400})
    shape = dataclasses.replace(LIVE, resume=lambda args, result, kept: resumed)
    payload = {"results": _hits(1, 5_000), "live": {"results": _live(3)}}
    with pytest.raises(ReplyBudgetTooSmallError) as refused:
        await _fit(payload, 20, shape, op="search.query")
    least = {
        "results": [{"key": "k00", "content": CLIP_MARKER}],
        "live": {"results": []},
        "truncated": True,
        "cut": {"reason": "reply_budget", "dropped": 3, "clipped": 1},
    }
    assert refused.value.extra["min_reply_chars"] == HTTP_MEASURE.whole(least) + MIN_MARGIN_CHARS
    fitted = await _fit(payload, 2_000, shape, op="search.query")
    assert "next" not in fitted.payload["cut"] and fitted.payload["cut"]["clipped"] == 1


async def test_a_connection_that_cannot_page_a_live_handle_stores_none():
    """A connection whose listing reaches no `live.query` gets no `next_live`, and no
    handle is stored for it: the cut counts the live items as not held."""
    parkers = _Parkers(_NEXT_LIVE)
    payload = {"results": _hits(1, 100), "live": {"results": _live(3, 400)}}
    budget = HTTP_MEASURE.whole(payload) - 300

    def render(call: NextCall) -> dict[str, Any] | None:
        return None if call.op == "live.query" else {"op": call.op, "arguments": call.arguments}

    fitted = await _fit(
        payload, budget, LIVE, park=parkers.park, park_live=parkers.park_live, render=render
    )
    assert parkers.live == []
    assert "next_live" not in fitted.payload["cut"] and "degraded" not in fitted.payload
    assert fitted.live_dropped > 0 and fitted.live_handle is False


async def test_a_stored_park_that_fails_stores_no_live_handle():
    """The stored items are parked first: a park that fails cuts the reply with neither
    continuation, which its `degraded` names, and stores no live handle."""
    parkers = _Parkers(_NEXT_LIVE)
    payload = {"results": _hits(3, 600), "live": {"results": _live(3)}}
    base = HTTP_MEASURE.whole({"results": _hits(2, 600), "live": {"results": []}})
    fitted = await _fit(
        payload, base + 500, LIVE, op="search.query", park=_refused, park_live=parkers.park_live
    )
    cut = fitted.payload["cut"]
    assert cut["dropped"] > 3 and "next" not in cut and "next_live" not in cut
    assert fitted.payload["degraded"] == [f"search.query: {CUT_NEXT_DROPPED} (RuntimeError)"]
    assert parkers.live == []
    assert (fitted.live_dropped, fitted.live_handle) == (3, False)


async def test_a_live_item_is_never_clipped():
    """A live item has no address in Loom to read the rest at: it is served whole or left
    out, and a reply that cannot hold the first one whole is refused, where a stored one
    would be clipped."""
    big = _live(1, 5_000)
    with pytest.raises(ReplyBudgetTooSmallError) as refused:
        await _fit({"results": [], "live": {"results": big}}, 2_000, LIVE)
    assert refused.value.extra["min_reply_chars"] > 5_000
    stored = await _fit({"results": _hits(1, 5_000), "live": {"results": []}}, 2_000, LIVE)
    assert stored.payload["cut"]["clipped"] == 1


def test_a_cut_with_no_live_item_left_out_keeps_its_ledger_form():
    from server.core.read_envelope import Cut

    cut = Cut(reason="reply_budget", dropped=4)
    assert ledger_cut(cut) == ledger_cut(cut, live=0, live_handle=True) == "reply_budget:4:0"


def test_live_paths_come_last_in_every_op_shape():
    """A cut leaves out live items whole after every stored one, so a parked list never
    sits behind a live item: each shape's live paths end its paths."""
    shapes = {op.name: op.reply_shape for op in ALL_OPERATIONS if op.reply_shape is not None}
    live = {name: shape.live_paths for name, shape in shapes.items() if shape.live_paths}
    assert live == {
        "search.query": ("live.results",),
        "knowledge.search": ("live.results",),
    }
    for name, paths in live.items():
        assert shapes[name].paths[-len(paths) :] == paths, name


def test_the_text_block_measure_counts_the_lines_mcp_writes_before_the_json() -> None:
    """`units.text_block_chars` is the length of the text block MCP writes
    (`lean_results.tool_text`) for an ASCII answer: the line on the markers when the fence
    fences a copied item, when the answer holds a marker as read though nothing is fenced,
    and with `noted`; the coverage sentence's line; neither over HTTP. Fails when the line
    on the markers is counted only for what the fence fenced."""
    from server.code.domain.units import text_block_chars
    from server.core.read_envelope import Coverage
    from server.live.api.models import LiveQueryOutput
    from server.transport.lean_results import tool_text

    mcp = ReplyBudget(
        chars=10_000, bound_by="call", fences_copied_text=True, writes_coverage_line=True
    )
    note = len(prompt_fence.UNTRUSTED_NOTE) + 1
    marker = prompt_fence.fenced_line("text", "kept as read")
    copied = {"calls": [{"source_class": "imported", "content": "copied words"}]}
    marked = {"calls": [{"rows": f"id,title\n1,{marker}"}]}
    plain = {"calls": [{"rows": "id,title\n1,plain"}]}
    for sent in (copied, marked, plain):
        assert text_block_chars(sent, mcp) == len(tool_text(LiveQueryOutput, sent)), sent
    assert text_block_chars(marked, mcp) == reply_chars(marked) + note
    assert text_block_chars(plain, mcp) == reply_chars(plain)
    assert text_block_chars(plain, mcp, noted=True) == reply_chars(plain) + note
    coverage = Coverage(complete=False, summary="Searched live sources; one was cut off.")
    covered = {**marked, "coverage": coverage.model_dump(mode="json")}
    assert text_block_chars(covered, mcp, coverage) == len(tool_text(LiveQueryOutput, covered))
    http = ReplyBudget(chars=10_000, bound_by="call")
    assert text_block_chars(covered, http, coverage) == reply_chars(covered)
