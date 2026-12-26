"""`search.query` runs each corpus as a registered section under one deadline, and its
coverage names every leg's state.

The runner tests register stand-in sections in an empty registry; the others run the
built-in sections with their reads stood in, as `search_sections` and the handler run
them.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import math
import time
from collections.abc import Awaitable, Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import pytest

from server.core import cut_deadline, request_work
from server.core.errors import BackendUnavailableError, ValidationError
from server.core.read_envelope import (
    Applied,
    Coverage,
    CoverageNotes,
    LegCoverage,
    SourceNote,
    fanout_coverage,
    finish_coverage,
)
from server.knowledge.app import catalog_section, knowledge_search
from server.memory.api.models_loom_search import SearchInput
from server.memory.app.loom_search import fanout, sections
from server.memory.app.loom_search.answer_first import HELD_BACK, Lead
from server.memory.app.loom_search.sections import (
    SECTION_MIN_WINDOW_S,
    BudgetDeadline,
    SearchPlan,
    SectionResult,
    register_section,
    run_sections,
)
from server.memory.app.loom_search.tracker_leg import TrackerSearchPlan
from tests.unit._search_plan import NO_DEADLINE, knowledge_plan, search_plan, section_plan

ORG = "acme"
HOME = "home"
# How far past its deadline the answer may leave.
CUT_GRACE_S = 0.25
# The setting a down-rank's factor comes from when the namespace sets none.
_FACTOR = "search_archived_down_rank_factor"
# The knowledge section's last step, which the `reads` fixture stands in.
_PUBLISHED_KNOWLEDGE = fanout._published_knowledge


class _At:
    """A deadline `seconds` from now."""

    def __init__(self, seconds: float) -> None:
        self.at = time.monotonic() + seconds

    def left(self) -> float:
        return self.at - time.monotonic()


@dataclass
class _Stub:
    """A section whose run awaits `act` and serves what it returns; `skip` makes
    `applies` skip it with that reason."""

    name: str
    act: Callable[[], Awaitable[Any]]
    skip: str | None = None
    runs: list[str] = field(default_factory=list)

    def applies(self, plan: SearchPlan) -> LegCoverage | None:
        if self.skip is None:
            return None
        return LegCoverage(leg=self.name, state="skipped", reason=self.skip)

    async def run(self, plan: SearchPlan) -> SectionResult:
        self.runs.append(self.name)
        value = await self.act()
        return SectionResult(self.name, value, LegCoverage(leg=self.name, state="searched"))


def _serving(value: Any, after_s: float = 0.0) -> Callable[[], Awaitable[Any]]:
    async def act() -> Any:
        await asyncio.sleep(after_s)
        return value

    return act


def _raising(error: BaseException) -> Callable[[], Awaitable[Any]]:
    async def act() -> Any:
        raise error

    return act


def _blocking(cancelled: list[str], name: str) -> Callable[[], Awaitable[Any]]:
    async def act() -> Any:
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(name)
            raise

    return act


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Registers the stand-ins given, in order, in place of the built-in sections."""
    monkeypatch.setattr(sections, "_SECTIONS", {})

    def register(*stubs: _Stub) -> None:
        for stub in stubs:
            register_section(stub)

    return register


def _states(results: list[SectionResult]) -> list[tuple[str, str, str | None]]:
    return [(r.leg.leg, r.leg.state, r.leg.reason) for r in results]


async def test_a_section_past_the_deadline_is_cut_off_and_its_peers_are_served(
    registry: Callable[..., None],
) -> None:
    """Fails when the call waits for a section past its deadline, leaves the late one
    running, or drops the answers of the sections that finished in time."""
    cancelled: list[str] = []
    registry(
        _Stub("memory", _serving({"results": [{"memory_key": "a"}]})),
        _Stub("knowledge", _blocking(cancelled, "knowledge")),
        _Stub("profile", _serving({"results": []}, after_s=0.05)),
    )
    deadline = _At(0.5)
    results = await run_sections(section_plan("memory", "knowledge", "profile"), deadline)
    assert time.monotonic() < deadline.at + CUT_GRACE_S
    assert _states(results) == [
        ("memory", "searched", None),
        ("knowledge", "cut_off", "deadline"),
        ("profile", "searched", None),
    ]
    assert results[0].value == {"results": [{"memory_key": "a"}]}
    assert results[1].value == {"results": [], "cut_off": "deadline"}
    assert cancelled == ["knowledge"]
    assert all(r.leg.ms is not None for r in (results[0], results[2]))


async def test_a_section_reads_what_is_left_of_its_deadline(
    registry: Callable[..., None],
) -> None:
    """A section that bounds a wait of its own reads the deadline `run_sections` runs it
    under (`cut_deadline.left_s`), and nothing outside a section does: fails when a section
    reads no deadline, another's, or the deadline leaks past the sections."""

    async def left() -> float:
        return cut_deadline.left_s()

    registry(_Stub("memory", left))
    results = await run_sections(section_plan("memory"), _At(5.0))
    assert 4.0 < results[0].value <= 5.0
    assert cut_deadline.left_s() == math.inf
    results = await run_sections(section_plan("memory"), NO_DEADLINE)
    assert results[0].value == NO_DEADLINE.left()


async def test_a_section_s_cut_is_declared_as_one_that_moves(
    registry: Callable[..., None],
) -> None:
    """A section and a section's last step run under a cut that moves out while another
    call is a provider wait (`BudgetDeadline`), declared as one (`cut_deadline.cut_by`), so
    it bounds the local reranker's wait for its slot but not the inference it would run
    after the wait: fails when either declares a fixed cut (`cut_deadline.fixed_at`)."""

    async def fixed() -> float:
        return cut_deadline.fixed_at()

    registry(_Stub("memory", fixed))
    results = await run_sections(section_plan("memory"), _At(5.0))
    assert results[0].value == math.inf
    seen: list[float] = []

    async def step() -> SectionResult:
        seen.append(cut_deadline.fixed_at())
        return SectionResult(
            "knowledge", {"results": []}, LegCoverage(leg="knowledge", state="searched")
        )

    first = SectionResult(
        "knowledge", {"results": []}, LegCoverage(leg="knowledge", state="searched")
    )
    await sections.finish_section(first, step, _At(5))
    assert seen == [math.inf]


async def test_a_failed_section_is_unavailable_with_its_code(
    registry: Callable[..., None],
) -> None:
    """Fails when a failed section reads as searched or as empty, hides its error code,
    passes a plain error's text (a statement, an address) to the caller, or reports its
    own timeout as a failure rather than a cut."""
    statement = "Code: 60. DB::Exception: Table loom.memory does not exist"
    registry(
        _Stub("memory", _raising(BackendUnavailableError("the store is away"))),
        _Stub("knowledge", _raising(RuntimeError(statement))),
        _Stub("profile", _raising(TimeoutError())),
        _Stub("conversations", _serving({"results": []})),
    )
    results = await run_sections(
        section_plan("memory", "knowledge", "profile", "conversations"), NO_DEADLINE
    )
    assert _states(results) == [
        ("memory", "unavailable", "BACKEND_UNAVAILABLE"),
        ("knowledge", "unavailable", "INTERNAL_ERROR"),
        ("profile", "cut_off", "timeout"),
        ("conversations", "searched", None),
    ]
    assert results[0].value == {"error": "BACKEND_UNAVAILABLE: the store is away", "results": []}
    assert results[1].value == {"error": "RuntimeError", "results": []}
    assert statement not in json.dumps([r.value for r in results])
    cov = Coverage(complete=True, legs=[r.leg for r in results], summary="")
    finished = finish_coverage(cov, empty=True, view="summary")
    assert not finished.complete
    assert "memory" in finished.summary


async def test_an_unselected_section_is_neither_run_nor_listed(
    registry: Callable[..., None],
) -> None:
    """Fails when a section the request left out runs or gets a leg, or a section that
    skips itself is started."""
    memory = _Stub("memory", _serving({"results": []}))
    knowledge = _Stub("knowledge", _serving({"results": []}))
    profile = _Stub("profile", _serving({"results": []}), skip="filtered_out")
    registry(memory, knowledge, profile)
    results = await run_sections(section_plan("knowledge", "profile"), NO_DEADLINE)
    assert _states(results) == [
        ("knowledge", "searched", None),
        ("profile", "skipped", "filtered_out"),
    ]
    assert (memory.runs, knowledge.runs, profile.runs) == ([], ["knowledge"], [])


async def test_no_deadline_waits_for_every_section(registry: Callable[..., None]) -> None:
    """Fails when a call with no request budget cuts a section that answers late."""
    registry(
        _Stub("memory", _serving({"results": []}, after_s=0.6)),
        _Stub("knowledge", _serving({"results": []}, after_s=0.3)),
    )
    assert NO_DEADLINE.left() == math.inf
    results = await run_sections(section_plan("memory", "knowledge"), NO_DEADLINE)
    assert _states(results) == [("memory", "searched", None), ("knowledge", "searched", None)]


async def test_a_caller_cancellation_cancels_every_section(
    registry: Callable[..., None],
) -> None:
    """Fails when a caller that goes away leaves a section running, or the cancellation
    is answered as a cut instead of raised."""
    cancelled: list[str] = []
    registry(
        _Stub("memory", _blocking(cancelled, "memory")),
        _Stub("knowledge", _blocking(cancelled, "knowledge")),
    )
    call = asyncio.create_task(run_sections(section_plan("memory", "knowledge"), NO_DEADLINE))
    await asyncio.sleep(0.05)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert sorted(cancelled) == ["knowledge", "memory"]


def test_a_second_section_of_a_name_is_refused(registry: Callable[..., None]) -> None:
    """Fails when two sections can answer under one name."""

    class _Other(_Stub):
        pass

    registry(_Stub("memory", _serving({})))
    register_section(_Stub("memory", _serving({})))  # the same section, imported again
    with pytest.raises(ValueError, match="registered twice"):
        register_section(_Other("memory", _serving({})))


@pytest.fixture
def search_budget_ms(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[int], None]]:
    """Sets `search.query`'s latency budget for the test and binds a request to it."""
    from server.observability import budgets
    from server.operations import registry  # loaded before the request's time starts
    from server.settings import settings

    assert "search.query" in registry.OPERATIONS_BY_NAME
    monkeypatch.setattr(settings, "latency_budget_multiplier", 1.0)

    def budget(ms: int) -> None:
        budgets.get_overrides().set("search.query", ms)
        request_work.begin()

    yield budget
    budgets.get_overrides().clear("search.query")


async def test_a_provider_call_in_flight_extends_the_budget_deadline(
    registry: Callable[..., None], search_budget_ms: Callable[[int], None]
) -> None:
    """Fails when the deadline taken from the op's budget passes while a section still
    waits on a model provider, which the budget leaves out: a slow embedder would cut
    every section that waits on it."""

    async def embedding_then_hits() -> Any:
        with request_work.provider_wait():
            await asyncio.sleep(1.0)
        return {"results": [{"memory_key": "a"}]}

    registry(
        _Stub("memory", embedding_then_hits),
        _Stub("profile", _serving({"results": []}, after_s=0.05)),
    )
    search_budget_ms(700)  # 0.4 s left past the reserve, which the embedder outlasts
    results = await run_sections(
        section_plan("memory", "profile"), BudgetDeadline(min_window_s=0.0)
    )
    assert _states(results) == [("memory", "searched", None), ("profile", "searched", None)]
    assert results[0].value == {"results": [{"memory_key": "a"}]}


async def test_a_spent_budget_still_gives_the_sections_their_window(
    registry: Callable[..., None], search_budget_ms: Callable[[int], None]
) -> None:
    """Fails when a preparation that spent the op's budget leaves the sections no time,
    so every one is cut before it reads and the answer is empty, or when the window lets
    a slow section hold the answer past it."""
    cancelled: list[str] = []
    registry(
        _Stub("memory", _serving({"results": [{"memory_key": "a"}]}, after_s=0.05)),
        _Stub("profile", _blocking(cancelled, "profile")),
    )
    search_budget_ms(100)
    await asyncio.sleep(0.15)  # the preparation spent the budget
    deadline = BudgetDeadline()
    results = await run_sections(section_plan("memory", "profile"), deadline)
    assert _states(results) == [("memory", "searched", None), ("profile", "cut_off", "deadline")]
    assert time.monotonic() < deadline.made + SECTION_MIN_WINDOW_S + CUT_GRACE_S
    assert cancelled == ["profile"]


@dataclass
class _Reads:
    """What the stood-in reads answer and what they were asked."""

    memory: Callable[[], Awaitable[Any]] | None = None
    knowledge_skipped: list[str] = field(default_factory=list)
    # The coverage notes of the knowledge search whose hits the section serves.
    knowledge_notes: CoverageNotes = field(default_factory=CoverageNotes)
    # The dumped hits the knowledge section serves.
    knowledge_results: list[dict[str, Any]] = field(default_factory=list)
    # What an `all_mine` conversation search's own fan-out left unread.
    conversations_skipped: list[str] = field(default_factory=lambda: ["team-x", "team-y"])
    asked: list[str] = field(default_factory=list)
    # The live catalogue lines each namespace holds; one not named holds a line.
    catalog_lines: dict[str, int] = field(default_factory=dict)


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> _Reads:
    """The built-in sections with their reads stood in: each answers empty unless the
    test says otherwise, and records that it ran."""
    from server.auth import fanout as auth_fanout
    from server.knowledge.api.models_conversations import ConversationSearchOutput
    from server.knowledge.app.source_access import ReadPlan
    from server.memory.api.models_search import MemorySearchOutput

    got = _Reads()

    async def namespaces(org: str, namespace: str, scope: str) -> tuple[list[str], list[str]]:
        return [namespace], ["team-x", "team-y"] if scope == "all_mine" else []

    async def knowledge_fanout(org: str, scope: str, **_kinds: Any) -> auth_fanout.Fanout | None:
        """The knowledge fan-out the catalogue section reads: what the knowledge search
        left unread."""
        if scope != "all_mine":
            return None
        return auth_fanout.Fanout(org=org, namespaces=tuple(got.knowledge_skipped), cap=0)

    async def memory(inp: Any, *, repo_namespace: str) -> MemorySearchOutput:
        got.asked.append("memory")
        if got.memory is not None:
            await got.memory()
        out = MemorySearchOutput(results=[], embedding_model="fake", term_leg="empty")
        out._settled_input = inp
        return out

    async def nothing(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def knowledge_scope(
        input: Any, repo_namespace: str, _scope: Any = None
    ) -> tuple[str, ReadPlan]:
        return "knowledge", ReadPlan(input.org)

    async def knowledge(*_args: Any) -> str:
        got.asked.append("knowledge")
        return "knowledge"

    async def published(*_args: Any) -> Any:
        section = {
            "results": list(got.knowledge_results),
            "namespaces_skipped": got.knowledge_skipped,
        }
        return fanout._Knowledge(section, None, got.knowledge_notes)

    async def profile(*_args: Any, **_kwargs: Any) -> list[Any]:
        got.asked.append("profile")
        return []

    async def turns(conv_input: Any) -> ConversationSearchOutput:
        got.asked.append("conversations")
        unread = got.conversations_skipped if conv_input.namespace_scope == "all_mine" else []
        coverage = fanout_coverage("conversations", unread=unread, hits=0, view="full")
        return ConversationSearchOutput(hits=[], coverage=coverage)

    async def tracker(*_args: Any, **_kwargs: Any) -> None:
        got.asked.append("tracker")

    async def catalog(*_args: Any, **_kwargs: Any) -> tuple[list[Any], None]:
        return [], None

    async def catalog_lines(org: str, namespaces: Sequence[str]) -> dict[str, int]:
        return {ns: got.catalog_lines.get(ns, 1) for ns in namespaces}

    monkeypatch.setattr(auth_fanout, "namespaces_to_search", namespaces)
    monkeypatch.setattr(catalog_section.catalog_store, "live_lines", catalog_lines)
    monkeypatch.setattr(knowledge_search.fanout, "fanout_to_search", knowledge_fanout)
    monkeypatch.setattr(catalog_section, "search", catalog)
    monkeypatch.setattr(fanout, "memory_with_repo_decisions", memory)
    monkeypatch.setattr(fanout, "drop_off_line_search_hits", nothing)
    monkeypatch.setattr("server.memory.app.loom_search.plan._prepare_knowledge", knowledge_scope)
    monkeypatch.setattr(fanout, "_run_knowledge", knowledge)
    monkeypatch.setattr(fanout, "_published_knowledge", published)
    monkeypatch.setattr(fanout, "search_profile", profile)
    monkeypatch.setattr(fanout, "_conversation_leg", turns)
    monkeypatch.setattr(fanout, "tracker_leg", tracker)
    return got


_TRACKER = TrackerSearchPlan(ORG, ("tracker-a",), deadline=math.inf, namespace_limit=1)


def _legs(cov: Coverage) -> dict[str, tuple[str, str | None]]:
    return {leg.leg: (leg.state, leg.reason) for leg in cov.legs}


@dataclass
class _FirstPass:
    """A knowledge search's first pass whose one hit is a rule promoted for another bot,
    so serving it asks for a wider search; over mirrored items, renewing it waits until
    it is cancelled."""

    stopped: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        from types import SimpleNamespace

        from server.knowledge.api.models_knowledge import KnowledgeSearchOutput, _SearchHit

        rule = _SearchHit(
            source_uri="rule",
            content="Ship on a weekday.",
            chunk_idx=0,
            tags=["source-kind:assistant_turn", "agent:another-bot"],
            distance=0.2,
            similarity=0.8,
            score=0.8,
            namespace=HOME,
        )
        self.output = KnowledgeSearchOutput(results=[rule], embedding_model="fake")
        self.request = SimpleNamespace(base=SimpleNamespace(input=SimpleNamespace(top_k=1)))

    def wider(self, top_k: int) -> int:
        return top_k

    async def blocked(self, step: str) -> Any:
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            self.stopped.append(step)
            raise

    async def current(self) -> Any:
        return await self.blocked("renewal")

    def discard(self) -> None:
        self.stopped.append("discarded")


@pytest.mark.parametrize("mirrored", [False, True], ids=["widening", "mirror_renewal"])
async def test_a_knowledge_step_past_the_deadline_is_cut_and_served_nowhere(
    reads: _Reads, monkeypatch: pytest.MonkeyPatch, mirrored: bool
) -> None:
    """Fails when a knowledge step that runs past the deadline is not cut, keeps running
    once cut, or leaves a part of its searches to be served: the widening past another
    bot's rules, which runs in the section, and over mirrored items the publication
    check, which runs once every section answered."""
    from server.knowledge.app import repo_docs
    from server.knowledge.app.source_access import ReadPlan

    first = _FirstPass()

    async def scope(*_args: Any) -> tuple[str, ReadPlan]:
        return "knowledge", ReadPlan(ORG, marked=mirrored)

    async def first_pass(*_args: Any) -> _FirstPass:
        return first

    async def widening(*_args: Any) -> Any:
        return await first.blocked("widening")

    monkeypatch.setattr("server.memory.app.loom_search.plan._prepare_knowledge", scope)
    monkeypatch.setattr(fanout, "_run_knowledge", first_pass)
    monkeypatch.setattr(fanout, "_published_knowledge", _PUBLISHED_KNOWLEDGE)
    monkeypatch.setattr(repo_docs, "run_repo_search", widening)
    plan = await search_plan(org=ORG, namespace=HOME, query="deploy day", namespace_scope="this")
    deadline = _At(0.4)
    payload, cov = await fanout.search_sections(plan, deadline)
    assert time.monotonic() < deadline.at + CUT_GRACE_S
    assert _legs(cov)["knowledge"] == ("cut_off", "deadline")
    assert _legs(cov)["memory"] == ("searched", None)
    assert payload["knowledge"] == {"results": [], "cut_off": "deadline"}
    assert first.stopped == ["renewal" if mirrored else "widening", "discarded"]


async def test_a_finished_mirrored_knowledge_search_outlasts_a_section_cut_at_the_deadline(
    reads: _Reads, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a section that runs to the deadline leaves the publication check of a
    knowledge search over mirrored items no time, so the knowledge leg is cut although
    its search finished, or when the answer leaves past the deadline."""
    from server.knowledge.app.source_access import ReadPlan

    async def scope(*_args: Any) -> tuple[str, ReadPlan]:
        return "knowledge", ReadPlan(ORG, marked=True)

    async def published(*_args: Any) -> Any:
        await asyncio.sleep(0.05)  # the check reads the items' keys again
        return fanout._Knowledge({"results": []}, None, CoverageNotes())

    cancelled: list[str] = []
    reads.memory = _blocking(cancelled, "memory")
    monkeypatch.setattr("server.memory.app.loom_search.plan._prepare_knowledge", scope)
    monkeypatch.setattr(fanout, "_published_knowledge", published)
    plan = await search_plan(org=ORG, namespace=HOME, query="deploy day", namespace_scope="this")
    deadline = _At(0.5)
    payload, cov = await fanout.search_sections(plan, deadline)
    assert time.monotonic() < deadline.at + CUT_GRACE_S
    assert _legs(cov)["memory"] == ("cut_off", "deadline") and cancelled == ["memory"]
    assert _legs(cov)["knowledge"] == ("searched", None)
    assert payload["knowledge"] == {"results": []}


async def test_a_last_step_reads_the_section_deadline_as_its_cut() -> None:
    """Fails when `finish_section` runs its step without the deadline it cuts it at
    (`cut_deadline`), so a wait in the step that can fail open, the local reranker's for
    its slot, would run to the cut and lose the section's hits. The knowledge step reaches
    one when it widens: `fanout._knowledge_section` runs `repo_docs.run_repo_search`, whose
    base knowledge search keeps its reranker."""
    seen: list[float] = []

    async def step() -> SectionResult:
        seen.append(cut_deadline.left_s())
        return SectionResult(
            "knowledge", {"results": []}, LegCoverage(leg="knowledge", state="searched")
        )

    first = SectionResult(
        "knowledge", {"results": []}, LegCoverage(leg="knowledge", state="searched")
    )
    deadline = _At(5)
    finished = await sections.finish_section(first, step, deadline)
    assert finished.leg.state == "searched"
    assert len(seen) == 1 and 0 < seen[0] <= 5
    assert cut_deadline.left_s() == math.inf  # the caller's own context carries none


async def test_a_tracker_section_cut_at_the_deadline_claims_no_duplicate_check(
    reads: _Reads, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a tracker section the deadline cut lands in the answer as if it had
    answered, so the text says the duplicate check found no likely duplicate when it
    never finished."""
    from server.memory.api.models_loom_search import SearchOutput
    from server.transport.mcp_tools import search_answer

    cancelled: list[str] = []

    async def slow(*_args: Any, **_kwargs: Any) -> None:
        await _blocking(cancelled, "tracker")()

    monkeypatch.setattr(fanout, "tracker_leg", slow)
    plan = await search_plan(
        org=ORG,
        namespace=HOME,
        query="crash in merge",
        namespace_scope="this",
        tracker_plan=_TRACKER,
    )
    payload, cov = await fanout.search_sections(plan, _At(0.3))
    assert _legs(cov)["tracker"] == ("cut_off", "deadline") and cancelled == ["tracker"]
    assert "tracker" not in payload
    payload.pop(fanout.SERVED_MEMORY_HITS)
    coverage = finish_coverage(cov, empty=True, view="summary")
    out = SearchOutput.model_validate({**payload, "coverage": coverage}).model_dump()
    answer = search_answer(out, {"query": plan.query}, HOME)
    text = str(answer["content"][0]["text"])
    assert "duplicate" not in text and "tracker record" not in text
    assert "issues and releases (cut off: ran out of time)" in text


async def test_one_selected_section_is_the_one_leg(reads: _Reads) -> None:
    """Fails when a request for one corpus runs the others, lists them in coverage, or
    calls the answer incomplete for leaving them out."""
    plan = await search_plan(
        org=ORG, namespace=HOME, query="deploy day", namespace_scope="this", sections=["knowledge"]
    )
    payload, cov = await fanout.search_sections(plan, NO_DEADLINE)
    assert reads.asked == ["knowledge"]
    assert _legs(cov) == {"knowledge": ("searched", None)}
    assert finish_coverage(cov, empty=True, view="summary").complete
    for name in ("memory", "profile", "conversations"):
        assert payload[name] == fanout.NOT_SELECTED
    assert "tracker" not in payload


async def test_reviewed_only_skips_every_corpus_that_records_no_review(
    reads: _Reads,
) -> None:
    """Fails when a `reviewed_only` search runs a corpus that records no review, calls the
    answer incomplete for skipping them, or answers a refusal of the memory leg as an
    empty section."""
    plan = await search_plan(
        org=ORG, namespace=HOME, query="deploy day", reviewed_only=True, tracker_plan=_TRACKER
    )
    payload, cov = await fanout.search_sections(plan, NO_DEADLINE)
    assert reads.asked == ["memory"]
    assert _legs(cov) == {
        "memory": ("partial", "fanout_limit"),
        "knowledge": ("skipped", "filtered_out"),
        "profile": ("skipped", "filtered_out"),
        "conversations": ("skipped", "filtered_out"),
        "tracker": ("skipped", "filtered_out"),
        "catalog": ("skipped", "filtered_out"),
    }
    assert payload["knowledge"] == fanout.not_searched("reviewed_only")
    this = await search_plan(
        org=ORG, namespace=HOME, query="deploy day", namespace_scope="this", reviewed_only=True
    )
    _, cov = await fanout.search_sections(this, NO_DEADLINE)
    assert finish_coverage(cov, empty=True, view="summary").complete

    refusal = ValidationError("reviewed_only cannot read this memory kind")
    reads.memory = _raising(refusal)
    with pytest.raises(ValidationError) as raised:
        await fanout.search_sections(this, NO_DEADLINE)
    assert raised.value is refusal


async def test_a_narrowed_read_and_a_blank_query_skip_what_they_cannot_answer(
    reads: _Reads,
) -> None:
    """Fails when a token scoped below the namespace reads conversations or the tracker,
    which hold no bound it could apply, a blank question under a filter searches
    conversations, or one with no filter is served."""
    narrowed = await search_plan(
        org=ORG,
        namespace=HOME,
        query="deploy day",
        namespace_scope="this",
        narrowed=True,
        tracker_plan=_TRACKER,
    )
    _, cov = await fanout.search_sections(narrowed, NO_DEADLINE)
    assert _legs(cov)["conversations"] == _legs(cov)["tracker"] == ("skipped", "identity")
    assert "conversations" not in reads.asked and "tracker" not in reads.asked

    blank = await search_plan(
        org=ORG, namespace=HOME, query=" ", namespace_scope="this", tags=["ops"]
    )
    _, cov = await fanout.search_sections(blank, NO_DEADLINE)
    assert _legs(cov)["conversations"] == ("skipped", "no_query")
    with pytest.raises(ValidationError) as refused:
        await search_plan(org=ORG, namespace=HOME, query=" ", namespace_scope="this")
    assert refused.value.code == "ORDER_RECENT_NEEDS_A_WORD"


async def test_a_failed_leg_leaves_the_answer_incomplete_and_the_others_served(
    reads: _Reads,
) -> None:
    """Fails when a failed memory leg is answered as an empty section, takes the other
    sections down with it, or leaves the answer complete."""
    reads.memory = _raising(BackendUnavailableError("the store is away"))
    plan = await search_plan(org=ORG, namespace=HOME, query="deploy day", namespace_scope="this")
    payload, cov = await fanout.search_sections(plan, NO_DEADLINE)
    assert payload["memory"] == {"error": "BACKEND_UNAVAILABLE: the store is away", "results": []}
    assert _legs(cov) == {
        "memory": ("unavailable", "BACKEND_UNAVAILABLE"),
        "knowledge": ("searched", None),
        "profile": ("searched", None),
        "conversations": ("searched", None),
        "catalog": ("searched", None),
    }
    assert not finish_coverage(cov, empty=True, view="summary").complete


async def test_the_fanout_names_unread_namespaces_on_each_leg(reads: _Reads) -> None:
    """Fails when a namespace the fan-out's limit left unread is not named on the legs
    that read the fan-out, or the knowledge, catalogue and conversations legs name other
    names than their own scopes left unread."""
    reads.knowledge_skipped = ["docs-z"]
    reads.conversations_skipped = ["team-y"]
    plan = await search_plan(org=ORG, namespace=HOME, query="deploy day")
    _, cov = await fanout.search_sections(plan, NO_DEADLINE)
    unread = {leg.leg: (leg.state, leg.reason, leg.namespaces) for leg in cov.legs}
    fanned = ("partial", "fanout_limit", ["team-x", "team-y"])
    assert unread == {
        "memory": fanned,
        "knowledge": ("partial", "fanout_limit", ["docs-z"]),
        "profile": fanned,
        "conversations": ("partial", "fanout_limit", ["team-y"]),
        "catalog": ("partial", "fanout_limit", ["docs-z"]),
    }
    assert not finish_coverage(cov, empty=True, view="summary").complete


async def test_the_catalogues_namespace_bound_leaves_the_answer_complete_and_its_gap_recorded(
    reads: _Reads, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a knowledge fan-out past the catalogue's line bound leaves its leg
    partial: every search over that many lines would answer incomplete and record no gap
    when nothing answers it. The leg names the namespaces it left out."""
    from server.knowledge.app import gaps as gaps_app
    from server.memory.app.loom_search import handler
    from server.settings import settings

    fanned = [HOME, *(f"docs-{n:02}" for n in range(39))]

    async def forty(org: str, scope: str, **_kinds: Any) -> Any:
        return knowledge_search.fanout.Fanout(
            org=org, namespaces=tuple(fanned), cap=len(fanned), named=True
        )

    misses: list[dict[str, Any]] = []
    full = catalog_section.INDEX_LINES_MAX
    reads.catalog_lines = dict.fromkeys(fanned, full)
    monkeypatch.setattr(knowledge_search.fanout, "fanout_to_search", forty)
    monkeypatch.setattr(gaps_app, "record_miss", lambda **kw: misses.append(kw))
    monkeypatch.setattr(gaps_app, "reads_whole_namespace", lambda: True)
    monkeypatch.setattr(settings, "knowledge_gaps_enabled", True)
    plan = await search_plan(org=ORG, namespace=HOME, query="deploy day", namespace_scope="this")
    payload, cov = await fanout.search_sections(plan, NO_DEADLINE)
    [leg] = [leg for leg in cov.legs if leg.leg == "catalog"]
    assert (leg.state, leg.reason) == ("searched", "namespace_bound")
    assert leg.namespaces == fanned[catalog_section.SCOPE_LINES_MAX // full :]
    done = finish_coverage(cov, empty=True, view="summary")
    assert done.complete
    handler._record_gap_miss(plan, payload, done)
    assert [m["op"] for m in misses] == ["search.query"]


async def test_the_documents_leg_carries_its_sources_withheld_copies_and_floor_trim(
    reads: _Reads, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when the answer drops the source states read beside the knowledge search,
    the copies its reads withheld, or the hits its similarity floor dropped."""
    from server.core.read_envelope import SourceCoverage
    from server.knowledge.app import coverage_sources, coverage_tally

    behind = SourceCoverage(name="wiki", kind="web", state="behind")

    async def sources(*_args: Any, **_kwargs: Any) -> list[SourceCoverage]:
        return [behind]

    async def knowledge(*_args: Any) -> str:
        coverage_tally.add_withheld("unverified_copy", [("docs", "copy-a"), ("docs", "copy-a")])
        return "knowledge"

    async def published(*_args: Any) -> Any:
        section = {"results": [], "namespaces_skipped": [], fanout.BELOW_FLOOR_DROPPED: 2}
        return fanout._Knowledge(section, None, CoverageNotes())

    monkeypatch.setattr(coverage_sources, "coverage_sources", sources)
    monkeypatch.setattr(fanout, "_run_knowledge", knowledge)
    monkeypatch.setattr(fanout, "_published_knowledge", published)
    plan = await search_plan(org=ORG, namespace=HOME, query="deploy day", namespace_scope="this")
    _, cov = await fanout.search_sections(plan, NO_DEADLINE)
    finished = finish_coverage(cov, empty=True, view="full")
    assert finished.sources == [behind]
    assert finished.withheld == {"unverified_copy": 1}
    assert finished.trimmed == {"below_floor": 2}
    assert not finished.complete


@pytest.mark.parametrize("mirrored", [False, True])
async def test_the_label_scope_of_the_memory_hits_marks_no_other_leg(
    reads: _Reads, monkeypatch: pytest.MonkeyPatch, mirrored: bool
) -> None:
    """Fails when the label scope the memory hits are labelled from marks the knowledge
    leg partial for the audience, or when what the knowledge section's publication check
    over mirrored items withheld, which runs once every section answered, is left off its
    leg: each counting section counts its own reads."""
    from server.auth import audience_label, reach
    from server.core import label_scope
    from server.knowledge.app import coverage_tally
    from server.knowledge.app.source_access import ReadPlan
    from server.memory.api.models_search import MemorySearchOutput, _MemorySearchHit

    hit = _MemorySearchHit(
        memory_key="a", memory_type="semantic", content_excerpt="a", distance=0.1, similarity=0.9
    )
    hit._row_identity = ("writer", "-", "-")

    async def memory(inp: Any, *, repo_namespace: str) -> MemorySearchOutput:
        out = MemorySearchOutput(results=[hit], embedding_model="fake", term_leg="empty")
        out._settled_input = inp
        return out

    async def knowledge_scope(*_args: Any) -> tuple[str, ReadPlan]:
        return "knowledge", ReadPlan(ORG, marked=mirrored)

    async def published(*_args: Any) -> Any:
        coverage_tally.add_withheld("unverified_copy", [("docs", "copy-a")])
        return fanout._Knowledge({"results": [], "namespaces_skipped": []}, None, CoverageNotes())

    async def scope(org: str, targets: Any) -> label_scope.LabelScope:
        # As `request_scope` notes a scope whose label sets name a namespace the audience cut.
        reach.note_uncounted()
        return label_scope.LabelScope(targets=tuple(sorted(targets)))

    async def labels(org: str, namespaces: Any) -> dict[str, str]:
        return dict.fromkeys(namespaces, "internal")

    monkeypatch.setattr(fanout, "memory_with_repo_decisions", memory)
    monkeypatch.setattr("server.memory.app.loom_search.plan._prepare_knowledge", knowledge_scope)
    monkeypatch.setattr(fanout, "_published_knowledge", published)
    plan = await search_plan(org=ORG, namespace=HOME, query="deploy day", namespace_scope="this")
    monkeypatch.setattr(label_scope, "scope", scope)
    monkeypatch.setattr(audience_label, "audience_labels", labels)
    # Bound as a request is, so a mark that every leg of the request reads would land.
    with reach.bound(reach.Reach(org=ORG)):
        _, cov = await fanout.search_sections(plan, NO_DEADLINE)
    assert hit.audience_label == "internal"
    assert _legs(cov)["knowledge"] == ("searched", None)
    assert finish_coverage(cov, empty=True, view="full").withheld == {"unverified_copy": 1}


async def test_a_source_filter_judges_the_documents_leg_by_its_selected_sources(
    reads: _Reads, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A search filtered to `wiki`, current, in a namespace whose `archive` fails to
    sync. Fails when the answer lists `archive`, which could serve no hit, or reads as
    incomplete for its state."""
    from server.knowledge.api.models_knowledge import KnowledgeSearchInput
    from server.knowledge.app import coverage_sources
    from server.knowledge.app.knowledge_search import SearchRequest, SearchScope
    from server.knowledge.app.repo_docs import RepoSearchRequest
    from server.knowledge.app.source_access import ReadPlan
    from server.knowledge.app.source_filter import SourceSelection
    from server.knowledge.domain.sources import KnowledgeSource

    def listed(name: str, state: Any) -> Any:
        return coverage_sources._Listed(f"id-{name}", True, name, "wiki", state, None, None)

    async def states(org: str, namespaces: list[str]) -> dict[str, tuple[Any, ...]]:
        found = (listed("archive", "not_syncing"), listed("wiki", "current"))
        return {ns: found if ns == HOME else () for ns in namespaces}

    monkeypatch.setattr(coverage_sources, "_read", states)
    asked = KnowledgeSearchInput(org=ORG, namespace=HOME, query="deploy day")
    prepared = RepoSearchRequest(SearchRequest(asked, (HOME,), ()), None, "", 0.0)
    plan = await search_plan(org=ORG, namespace=HOME, query="deploy day", namespace_scope="this")
    plan = dataclasses.replace(plan, knowledge=(prepared, ReadPlan(ORG)))
    _, cov = await fanout.search_sections(plan, NO_DEADLINE)
    every = finish_coverage(cov, empty=True, view="full")
    assert {s.name for s in every.sources} == {"archive", "wiki"} and not every.complete
    wiki = KnowledgeSource(org=ORG, namespace=HOME, name="wiki", kind="wiki", source_id="id-wiki")
    sourced = SearchScope((HOME,), (), SourceSelection.of([wiki]))
    selected = dataclasses.replace(plan, source_scope=sourced)
    _, cov = await fanout.search_sections(selected, NO_DEADLINE)
    finished = finish_coverage(cov, empty=True, view="full")
    assert [(s.name, s.state) for s in finished.sources] == [("wiki", "current")]
    assert finished.complete


_NOTE_KEYS = ("connect_to_read", "source_withheld", "rechecked", "recheck_unavailable")


async def test_the_knowledge_section_hands_its_notes_to_the_answer(
    reads: _Reads, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when the notes of the search the knowledge section serves miss the answer's
    coverage, a failed recheck of a hit the answer does not serve is named, or a section
    that noted nothing adds a key to the block."""
    from server.memory.app.loom_search import handler
    from server.observability import capture_consent
    from server.settings import settings

    async def nothing(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(settings, "knowledge_gaps_enabled", False)
    monkeypatch.setattr("server.memory.app.loom_search.plan.repo_namespace_in_scope", nothing)
    monkeypatch.setattr("server.memory.app.loom_search.plan.prepare_tracker_search", nothing)
    monkeypatch.setattr(capture_consent, "narrow_to", nothing)
    search = SearchInput(org=ORG, namespace=HOME, query="deploy day", coverage="full")
    plain = (await handler.handle_search(search)).model_dump(mode="json")["coverage"]
    assert not set(_NOTE_KEYS) & set(plain)
    wiki = SourceNote(name="Team wiki", namespace=HOME, link="https://loom.example.com/c")
    reads.knowledge_notes.add(
        CoverageNotes(
            sources=[("connect_to_read", wiki)], rechecked=2, recheck_unavailable=["r1", "r2"]
        )
    )
    from server.knowledge.api.models_knowledge import _SearchHit

    served = _SearchHit(
        source_uri="doc://served",
        content="deploy day",
        chunk_idx=0,
        tags=[],
        distance=0.1,
        similarity=0.9,
        namespace=HOME,
        ref="r1",
    )
    reads.knowledge_results = [served.model_dump(mode="json")]
    noted = (await handler.handle_search(search)).model_dump(mode="json")["coverage"]
    assert noted["connect_to_read"] == [wiki.model_dump()]
    assert (noted["rechecked"], noted["recheck_unavailable"]) == (2, ["r1"])
    assert not noted["complete"] and "Connect and present your account" in noted["summary"]
    assert "_coverage_notes" not in json.dumps(noted)


def _hit(uri: str, *tags: str) -> Any:
    from server.knowledge.api.models_knowledge import _SearchHit

    return _SearchHit(
        source_uri=uri,
        content=uri,
        chunk_idx=0,
        tags=list(tags),
        distance=0.4,
        similarity=0.6,
        score=0.6,
        namespace=HOME,
    )


def _noted_output(hits: list[Any], ref: str) -> Any:
    """A knowledge search output serving `hits`, whose one failed recheck is `ref`."""
    from server.knowledge.api.models_knowledge import KnowledgeSearchOutput

    output = KnowledgeSearchOutput(results=hits, embedding_model="m")
    output._coverage_notes.add(CoverageNotes(rechecked=1, recheck_unavailable=[ref]))
    return output


@pytest.mark.parametrize(
    ("drops_a_hit", "widening_fails", "served"),
    [(True, False, "wider"), (True, True, "first"), (False, False, "first")],
    ids=["widened", "widening_failed", "nothing_dropped"],
)
async def test_the_knowledge_section_takes_the_notes_of_the_search_it_serves(
    drops_a_hit: bool, widening_fails: bool, served: str
) -> None:
    """Fails when the section keeps the first search's notes after a wider search served
    its hits, takes the wider search's when its hits were not served, or carries the
    notes in the section it serves."""
    rule = _hit("rule", "source-kind:assistant_turn", "agent:another-bot")
    first = _noted_output([rule, _hit("a")] if drops_a_hit else [_hit("a")], "first")
    wider = _noted_output([rule, _hit("a"), _hit("b")], "wider")
    asked: list[int] = []

    async def widen(k: int) -> Any:
        asked.append(k)
        if widening_fails:
            raise BackendUnavailableError("the wider search failed")
        return wider

    section, _, notes, *_ = await fanout._filtered_knowledge(
        first, widen, knowledge_plan("support-bot"), 2
    )
    assert bool(asked) is drops_a_hit
    assert notes.recheck_unavailable == [served]
    assert "_coverage_notes" not in section


async def test_a_page_in_date_order_leaves_out_a_rule_without_a_wider_read() -> None:
    """Fails when a search ordered by date widens past a rule it drops, whose wider read
    serves documents past the first read's cursor that the next page lists again, or
    when the page loses that cursor."""
    rule = _hit("rule", "source-kind:assistant_turn", "agent:another-bot")
    first = _noted_output([_hit("a"), rule, _hit("b")], "first")
    first.next_cursor = "after-b"

    async def widen(k: int) -> Any:
        raise AssertionError("a page in date order asked for a wider read")

    plan = dataclasses.replace(knowledge_plan("support-bot"), order="recent")
    section, *_ = await fanout._filtered_knowledge(first, widen, plan, 3)
    assert [h["source_uri"] for h in section["results"]] == ["a", "b"]
    assert section["next_cursor"] == "after-b"


@pytest.mark.parametrize("widened", [True, False])
async def test_the_knowledge_section_names_a_cold_read_of_either_search(widened: bool) -> None:
    """Fails when the section drops the cold vector read of the wider search whose hits
    it serves, or the first search's tier when nothing widened."""
    rule = _hit("rule", "source-kind:assistant_turn", "agent:another-bot")
    first = _noted_output([rule, _hit("a")] if widened else [_hit("a")], "first")
    first._tier = "warm"
    wider = _noted_output([rule, _hit("a"), _hit("b")], "wider")
    wider._tier = "cold"

    async def widen(k: int) -> Any:
        return wider

    knowledge = await fanout._filtered_knowledge(first, widen, knowledge_plan("support-bot"), 2)
    assert knowledge.tier == ("cold" if widened else "warm")


@pytest.mark.parametrize(
    ("option", "applied", "archived"),
    [
        pytest.param(
            "down_rank",
            [Applied(field="lifecycle", requested="down_rank", served=0.5, setting=_FACTOR)],
            0,
            id="down_rank",
        ),
        pytest.param("exclude_archived", [], 2, id="exclude_archived"),
        pytest.param(
            "exclude_archived",
            [
                Applied(
                    field="lifecycle",
                    requested="exclude_archived",
                    served="include",
                    reason="lifecycle_unread",
                )
            ],
            0,
            id="lifecycle_unread",
        ),
    ],
)
async def test_the_knowledge_section_hands_its_lifecycle_to_the_answer(
    reads: _Reads,
    monkeypatch: pytest.MonkeyPatch,
    option: str,
    applied: list[Applied],
    archived: int,
) -> None:
    """Fails when `search.query` does not pass its `lifecycle` to the knowledge search,
    drops the `applied` entries or the archived hits left out of the search whose hits it
    serves, or leaves `applied` in the knowledge section."""
    from server.knowledge.api.models_knowledge import KnowledgeSearchOutput
    from server.knowledge.app.source_access import ReadPlan
    from server.memory.app.loom_search import handler
    from server.observability import capture_consent
    from server.settings import settings

    sent: list[str] = []
    searched = KnowledgeSearchOutput(results=[_hit("a")], embedding_model="m", applied=applied)
    searched._archived_trimmed = archived

    async def knowledge_scope(
        input: Any, repo_namespace: str, _scope: Any = None
    ) -> tuple[str, ReadPlan]:
        sent.append(input.lifecycle)
        return "knowledge", ReadPlan(input.org)

    async def unwidened(k: int) -> Any:
        raise AssertionError("no hit asks for a wider search")

    async def published(*_args: Any) -> Any:
        return await fanout._filtered_knowledge(searched, unwidened, knowledge_plan(), 1)

    async def nothing(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(settings, "knowledge_gaps_enabled", False)
    monkeypatch.setattr("server.memory.app.loom_search.plan._prepare_knowledge", knowledge_scope)
    monkeypatch.setattr("server.memory.app.loom_search.plan.repo_namespace_in_scope", nothing)
    monkeypatch.setattr("server.memory.app.loom_search.plan.prepare_tracker_search", nothing)
    monkeypatch.setattr(capture_consent, "narrow_to", nothing)
    monkeypatch.setattr(fanout, "_published_knowledge", published)
    out = await handler.handle_search(
        SearchInput(org=ORG, namespace=HOME, query="deploy day", coverage="full", lifecycle=option)
    )
    assert sent == [option]
    assert out.applied == applied
    assert "applied" not in out.knowledge
    assert out.coverage is not None
    assert out.coverage.trimmed.get("archived", 0) == archived


async def test_the_knowledge_section_serves_the_notes_of_the_repository_search_too() -> None:
    """Fails when the coverage of a knowledge section merged from the base search and the
    scoped repository's search keeps only the base search's notes."""
    from types import SimpleNamespace

    from server.knowledge.api.models_knowledge import KnowledgeSearchInput
    from server.knowledge.app import knowledge_search, repo_docs
    from server.knowledge.app.source_access import ReadPlan

    wiki = SourceNote(name="Team wiki", namespace=HOME)
    tracker = SourceNote(name="Tracker", namespace="repo", link="https://loom.example.com/c")
    base = _noted_output([_hit("a")], "base")
    base._coverage_notes.add(CoverageNotes(sources=[("source_withheld", wiki)]))
    repo = _noted_output([_hit("repo-doc")], "repo")
    repo._coverage_notes.add(CoverageNotes(sources=[("connect_to_read", tracker)]))

    def request(namespace: str) -> Any:
        input = KnowledgeSearchInput(org=ORG, namespace=namespace, query="deploy day")
        return knowledge_search.SearchRequest(input, (namespace,), ())

    unmarked: Any = SimpleNamespace(marked=False)
    merged = repo_docs.RepoSearch(
        repo_docs.RepoSearchRequest(
            request(HOME), request("repo"), "repo", asyncio.get_running_loop().time() + 60
        ),
        *(knowledge_search.CheckedSearch(out, None, unmarked, [], 0) for out in (base, repo)),
    )
    result = await fanout._knowledge_result(
        merged, ReadPlan(ORG), knowledge_plan("support-bot"), []
    )
    cov = finish_coverage(
        fanout._coverage([result], {"knowledge": result.value}, {}), empty=False, view="full"
    )
    assert (cov.source_withheld, cov.connect_to_read) == ([wiki], [tracker])
    assert (cov.rechecked, cov.recheck_unavailable) == (1, ["base", "repo"])


async def test_the_repository_search_applies_the_lifecycle_and_counts_what_it_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when the scoped repository's search is not sent the request's `lifecycle`,
    or when the knowledge section merged from it drops the archived hits it left out or
    the options it served otherwise."""
    from types import SimpleNamespace

    from server.knowledge.api.models_knowledge import KnowledgeSearchInput, KnowledgeSearchOutput
    from server.knowledge.app import knowledge_search, repo_docs
    from server.knowledge.app.source_access import ReadPlan

    sent: list[tuple[str, str]] = []

    async def resolve(input: KnowledgeSearchInput, *, scope: Any = None) -> Any:
        sent.append((input.namespace, input.lifecycle))
        return knowledge_search.SearchRequest(input, (input.namespace,), ())

    monkeypatch.setattr(knowledge_search, "resolve_search", resolve)
    asked = KnowledgeSearchInput(
        org=ORG, namespace=HOME, query="deploy day", lifecycle="exclude_archived"
    )
    request = await repo_docs.resolve_repo_search(asked, repo_namespace="repo")
    assert sent == [(HOME, "exclude_archived"), ("repo", "exclude_archived")]

    own = Applied(field="lifecycle", requested="down_rank", served=0.1, setting="x")
    setting = Applied(field="lifecycle", requested="down_rank", served=0.5, setting=_FACTOR)
    base = KnowledgeSearchOutput(results=[_hit("a")], embedding_model="m", applied=[own])
    repo = KnowledgeSearchOutput(
        results=[_hit("repo-doc")], embedding_model="m", applied=[own, setting]
    )
    base._archived_trimmed, repo._archived_trimmed = 1, 2
    unmarked: Any = SimpleNamespace(marked=False)
    merged = repo_docs.RepoSearch(
        request,
        *(knowledge_search.CheckedSearch(out, None, unmarked, [], 0) for out in (base, repo)),
    )
    result = await fanout._knowledge_result(
        merged, ReadPlan(ORG), knowledge_plan("support-bot"), []
    )
    assert result.trimmed["archived"] == 3
    assert result.applied == [own, setting]
    assert (base._archived_trimmed, base.applied) == (1, [own])  # the base output unchanged


async def test_unread_source_states_leave_the_documents_leg_partial(
    reads: _Reads, monkeypatch: pytest.MonkeyPatch
) -> None:
    from server.knowledge.app import coverage_sources

    async def unread(*_args: Any, **_kwargs: Any) -> coverage_sources.SourcesUnread:
        return coverage_sources.SourcesUnread(ConnectionError("store down"))

    monkeypatch.setattr(coverage_sources, "coverage_sources", unread)
    plan = await search_plan(org=ORG, namespace=HOME, query="deploy day", namespace_scope="this")
    _, cov = await fanout.search_sections(plan, NO_DEADLINE)
    assert _legs(cov)["knowledge"] == ("partial", "sources_unread")
    assert cov.sources == []


async def test_a_leading_home_fact_holds_back_hits_on_their_legs(
    reads: _Reads, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when the hits a home fact held back are not counted on the legs that held
    them, the answer's trims do not sum them, or holding them back makes the answer
    incomplete."""

    def lead(payload: dict[str, Any], *_args: Any, **_kwargs: Any) -> Lead:
        payload[HELD_BACK] = {
            "knowledge": {"home_fact_leads": 2},
            "conversations": {"home_fact_leads": 1},
        }
        return Lead()

    monkeypatch.setattr(fanout, "answer_first", lead)
    plan = await search_plan(org=ORG, namespace=HOME, query="deploy day", namespace_scope="this")
    payload, cov = await fanout.search_sections(plan, NO_DEADLINE)
    assert HELD_BACK not in payload
    held = {leg.leg: leg.held_back for leg in cov.legs if leg.held_back is not None}
    assert {name: (h.count, h.reason) for name, h in held.items()} == {
        "knowledge": (2, "home_fact_leads"),
        "conversations": (1, "home_fact_leads"),
    }
    finished = finish_coverage(cov, empty=False, view="summary")
    assert finished.trimmed == {"answer_first": 3}
    assert finished.complete


async def test_the_answer_carries_coverage_and_no_top_level_lists(
    reads: _Reads, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when `search.query` answers the top-level `withheld` or `namespaces_skipped`
    the coverage legs replace, or an answer without the coverage block."""
    from server.memory.app.loom_search import handler
    from server.observability import capture_consent
    from server.settings import settings

    async def nothing(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(settings, "knowledge_gaps_enabled", False)
    monkeypatch.setattr("server.memory.app.loom_search.plan.repo_namespace_in_scope", nothing)
    monkeypatch.setattr("server.memory.app.loom_search.plan.prepare_tracker_search", nothing)
    monkeypatch.setattr(capture_consent, "narrow_to", nothing)
    out = await handler.handle_search(
        SearchInput(org=ORG, namespace=HOME, query="deploy day", coverage="full")
    )
    dumped = out.model_dump(mode="json")
    assert "withheld" not in dumped and "namespaces_skipped" not in dumped
    legs = {leg["leg"]: leg for leg in dumped["coverage"]["legs"]}
    assert list(legs) == ["memory", "knowledge", "profile", "conversations", "catalog"]
    assert legs["memory"]["namespaces"] == ["team-x", "team-y"]
    assert dumped["coverage"]["summary"].startswith("Searched")


def test_a_past_time_search_whose_sections_answer_none_then_is_refused() -> None:
    """Fails when a search at another time serves a request whose `sections` hold none
    that answers then instead of refusing it: memory at either time, documents at a
    record time only, since they hold no validity time."""
    from datetime import UTC, datetime

    from server.core.errors import PastTimeUnsupportedError
    from server.memory.app.loom_search.plan import instants_asked

    at = datetime(2026, 1, 5, tzinfo=UTC)
    with pytest.raises(PastTimeUnsupportedError, match="sections"):
        instants_asked(
            SearchInput(org=ORG, namespace=HOME, query="q", as_of=at, sections=["knowledge"]),
            "relevance",
        )
    with pytest.raises(PastTimeUnsupportedError, match="sections"):
        instants_asked(
            SearchInput(org=ORG, namespace=HOME, query="q", known_as_of=at, sections=["profile"]),
            "relevance",
        )
    for when, selected in (
        ({"known_as_of": at}, ["knowledge"]),
        ({"as_of": at}, ["memory", "knowledge"]),
    ):
        asked = SearchInput(org=ORG, namespace=HOME, query="q", sections=selected, **when)
        assert instants_asked(asked, "relevance") is not None


@pytest.mark.parametrize(
    "document_filter",
    [
        {"session_ids": ["s1"]},
        {"source_classes": ["asserted"]},
        {"formats": ["sql"]},
        {"block_types": ["paragraph"]},
    ],
    ids=["session_ids", "source_classes", "formats", "block_types"],
)
def test_a_document_filter_is_refused_at_a_validity_time_alone(
    document_filter: dict[str, list[str]],
) -> None:
    """Fails when a document filter is served beside `as_of`, where memory is skipped for
    it and documents, which hold no validity time, are not read: the answer would read
    nothing and say it was complete. At a record time the knowledge section reads
    documents and applies it."""
    from datetime import UTC, datetime

    from server.core.errors import PastTimeUnsupportedError
    from server.memory.app.loom_search.plan import instants_asked

    at = datetime(2026, 1, 5, tzinfo=UTC)
    [name] = document_filter
    with pytest.raises(PastTimeUnsupportedError, match=name):
        instants_asked(
            SearchInput(org=ORG, namespace=HOME, query="q", as_of=at, **document_filter),
            "relevance",
        )
    asked = SearchInput(org=ORG, namespace=HOME, query="q", known_as_of=at, **document_filter)
    assert instants_asked(asked, "relevance") is not None


async def test_conversation_search_and_skill_list_name_unread_namespaces_in_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when `conversation.search` or `skill.list` answers `namespaces_skipped`
    instead of a coverage block whose one leg names the namespaces left unread."""
    from server.auth import fanout as auth_fanout
    from server.identity.api.models_skills import SkillListInput
    from server.identity.app import skills
    from server.knowledge.api.models_conversations import ConversationSearchInput
    from server.knowledge.app import conversations, session_search
    from tests.unit import skill_store

    async def namespaces(org: str, namespace: str, scope: str) -> Any:
        return auth_fanout.Split([namespace], ["team-x"])

    async def no_turns(_query: Any) -> session_search.SessionPage:
        return session_search.SessionPage(hits=[])

    skill_store.install(monkeypatch)
    monkeypatch.setattr(conversations, "namespaces_to_search", namespaces)
    monkeypatch.setattr(skills, "namespaces_to_search", namespaces)
    monkeypatch.setattr(session_search, "search", no_turns)
    found = await conversations.handle_conversation_search(
        ConversationSearchInput(
            org=ORG, namespace=HOME, agent="a", query="deploy", namespace_scope="all_mine"
        ),
        deletable=False,
    )
    listed = await skills.handle_skill_list(
        SkillListInput(org=ORG, namespace=HOME, kind="team", namespace_scope="all_mine")
    )
    for leg, out in (("conversations", found), ("skills", listed)):
        dumped = out.model_dump(mode="json")
        assert "namespaces_skipped" not in dumped
        [one] = dumped["coverage"]["legs"]
        assert (one["leg"], one["state"], one["reason"], one["namespaces"]) == (
            leg,
            "partial",
            "fanout_limit",
            ["team-x"],
        )


async def test_the_search_finishes_the_conversation_leg_it_joins_with_every_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when the conversation search loom_search runs cuts the names its fan-out
    left unread to fit a summary view, which the conversations leg would then carry
    into a `full` coverage block."""
    from server.auth import fanout as auth_fanout
    from server.knowledge.api.models_conversations import ConversationSearchInput
    from server.knowledge.app import conversations, session_search

    unread = [f"team-namespace-with-a-long-name-{n:03d}" for n in range(60)]

    async def namespaces(org: str, namespace: str, scope: str) -> Any:
        return auth_fanout.Split([namespace], unread)

    async def no_turns(_query: Any) -> session_search.SessionPage:
        return session_search.SessionPage(hits=[])

    monkeypatch.setattr(conversations, "namespaces_to_search", namespaces)
    monkeypatch.setattr(session_search, "search", no_turns)
    input = ConversationSearchInput(
        org=ORG, namespace=HOME, agent="a", query="deploy", namespace_scope="all_mine"
    )
    summary = await conversations.handle_conversation_search(input, deletable=False)
    assert summary.coverage is not None and summary.coverage.legs[0].namespaces_more
    found = await fanout._conversation_leg(input)
    assert found.coverage is not None
    [leg] = found.coverage.legs
    assert (leg.namespaces, leg.namespaces_more) == (unread, None)
