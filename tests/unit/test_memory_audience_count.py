"""How a memory search under an audience counts the memories of the caller's namespaces
the audience cut (`audience_count`): the fact leg of their main vector search is read
beside the home legs in the home search's mode, under a query tag and with notes of its
own and none of the search's counters, each memory ranked at or above the main pool's
`top_k`-th hit is counted once under `audience`, none enters the pool, and a read that
fails, fails open in part, runs past the wait once the pool is ranked or finds the pool
short of a slot for each statement it sends at once leaves the page served and marks the
tally, as cut namespaces past the cap do, and as a row of one user in a namespace the
search reads does, which no count covers. Only a search's first pass over its fan-out
counts. The op's memory leg reads searched when the search counted its fan-out whole, and
partly searched for the audience otherwise.

A defect these fail on: a cut memory served or pooled, one ranked below the page counted,
a cut read scored in another mode than the pool, a memory counted once per matching
chunk, a short pool that counts less than it read, the cut namespaces' reads reported as
the search's own work or named in its `degraded`, a read that failed open counted as
whole or named in `degraded` by a private class, a slow read the page waits for without
end, a pool check that reserves one slot for a namespace that sends two statements, a
re-read pass that reads them again, a failed or unsent count that fails the page or
leaves the leg reading as counted, cut namespaces past the cap or a memory of one user
dropped without a mark, a deleted memory of one user or one the search would not serve
marking it, or a parked page or a scope that counted nothing reading as counted."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from server.auth.fanout import AudienceCut, Fanout
from server.core.ch import current_query_tag, query_tag
from server.knowledge.app import coverage_tally, vector_index_read
from server.memory.api.models_search import MemorySearchInput, MemorySearchOutput
from server.memory.app import retrieval
from server.memory.app.search import audience_count, handler, vector_legs
from server.memory.app.search.context import SearchContext
from server.memory.app.search.scope import _SearchRun, _settle_namespaces
from server.memory.domain.query_planner import MemorySearchPlan
from server.memory.domain.search_types import SearchHit, SearchQuery
from server.memory.store import embeddings
from server.observability import degradations
from tests.unit.clickhouse_local import CLICKHOUSE, EMBEDDINGS, run


def _hit(key: str, score: float) -> SearchHit:
    return SearchHit(
        memory_key=key,
        memory_type="semantic",
        content_excerpt=key,
        distance=1.0 - score,
        rank_score=score,
    )


def _ctx(*, top_k: int = 2, planes: tuple[str, ...] = ("fact", "chunk")) -> SearchContext:
    return SearchContext(
        input=MemorySearchInput(org="acme", namespace="k", agent="a", query="renewal", top_k=top_k),
        search_budget=None,  # type: ignore[arg-type]
        embedder=SimpleNamespace(model_name="m"),  # type: ignore[arg-type]
        llm_free=True,
        obs_date=None,
        parsed_intent=None,
        resolved_dates=[],
        chronological_intent="",
        recency_intent=False,
        preference_attribute="",
        llm_query_entities=[],
        sub_queries=[],
        query_shape="simple",
        stated_value_update=False,
        parser_derived_intent=None,
        temporal_diff_spec=None,
        query_vec=[0.1] * 4,
        search_plan=MemorySearchPlan(
            search_mode="rrf",
            hyde=False,
            include_top_n_unmatched=0,
            rerank="",
            planes=list(planes),
        ),
        namespaces=["k"],
        effective_entity_filter=[],
        query_anchor_iso="",
        pool_top_k=10,
        endpoint="",
        prompt_template="",
        actual_work={"vector_queries": 0},
    )


HITS = {
    "k": [_hit("k1", 0.9), _hit("k2", 0.7), _hit("k3", 0.2)],
    "s": [_hit("s1", 0.95), _hit("s2", 0.7), _hit("s3", 0.5)],
    "j": [_hit("j1", 0.8)],
}


@pytest.fixture(autouse=True)
def user_rows(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """A request under an audience, whose namespaces hold no row of one user; the
    namespaces each presence read asked about."""
    asked: list[list[str]] = []

    async def holds_user_rows(
        org: str, namespaces: list[str], statuses: Any, *, ch: Any = None
    ) -> bool:
        asked.append(list(namespaces))
        return False

    monkeypatch.setattr(audience_count.reach, "narrowed", lambda: True)
    monkeypatch.setattr(audience_count.embeddings, "holds_user_rows", holds_user_rows)
    return asked


@pytest.fixture
def legs(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    """Each namespace's main vector search, as `retrieval.vector_search` is asked for it,
    with the planes it reads."""
    asked: dict[str, list[str]] = {}

    async def vector_search(q: SearchQuery) -> list[SearchHit]:
        asked[q.namespace] = list(q.execution_planes)
        return list(HITS[q.namespace])

    monkeypatch.setattr(retrieval, "vector_search", vector_search)
    return asked


async def _counted(ctx: SearchContext, cut: AudienceCut) -> coverage_tally.Tally:
    with coverage_tally.collect() as tally:
        audience_count.launch(ctx, ["k"], cut)
        await vector_legs._run_vector_legs(ctx, None)
        await audience_count.count(ctx)
    return tally


async def test_the_cut_memories_ahead_of_the_page_are_counted_and_never_pooled(
    legs: dict[str, list[str]], user_rows: list[list[str]]
) -> None:
    ctx = _ctx(top_k=2)
    tally = await _counted(ctx, AudienceCut(("s", "j")))
    assert legs == {"k": ["fact", "chunk"], "s": ["fact"], "j": ["fact"]}, "the fact leg alone"
    assert [h.memory_key for h in ctx.all_hits] == ["k1", "k2", "k3"]
    # The second hit of the pool scores 0.7: s1, s2 and j1 rank at or above it, s3 below.
    assert tally.withheld == {"audience": {("s", "s1"), ("s", "s2"), ("j", "j1")}}
    assert ctx.actual_work["vector_queries"] == 1, "the cut namespaces' reads are not the search's"
    assert user_rows == [["k", "s", "j"]], "the served and the cut namespaces"
    assert not tally.audience_uncounted


async def test_a_memory_of_one_user_marks_the_tally_and_keeps_the_count(
    monkeypatch: pytest.MonkeyPatch, legs: dict[str, list[str]]
) -> None:
    """A read for an audience serves the rows of no user and no count covers them: a
    namespace the search reads that holds one marks the tally, with no note, since
    nothing failed. The count of the cut namespaces stands; nothing cut, the namespaces
    the search serves are still asked."""

    async def holds_user_rows(
        org: str, namespaces: list[str], statuses: Any, *, ch: Any = None
    ) -> bool:
        return True

    monkeypatch.setattr(audience_count.embeddings, "holds_user_rows", holds_user_rows)
    degradations.begin()
    tally = await _counted(_ctx(top_k=2), AudienceCut(("s",)))
    assert tally.audience_uncounted and tally.counts() == {"audience": 2}
    assert degradations.current() == []
    tally = await _counted(_ctx(top_k=2), AudienceCut())
    assert tally.audience_uncounted and tally.counts() == {}


async def test_the_presence_read_asks_for_the_statuses_the_search_serves(
    monkeypatch: pytest.MonkeyPatch, legs: dict[str, list[str]]
) -> None:
    """A row of one user only the search's own flags would serve costs the audience
    nothing: the presence read asks for the statuses those flags serve."""
    asked: list[tuple[str, ...]] = []

    async def holds_user_rows(
        org: str, namespaces: list[str], statuses: Any, *, ch: Any = None
    ) -> bool:
        asked.append(tuple(statuses))
        return False

    monkeypatch.setattr(audience_count.embeddings, "holds_user_rows", holds_user_rows)
    ctx = _ctx()
    await _counted(ctx, AudienceCut(("s",)))
    proposed = replace(ctx, input=ctx.input.model_copy(update={"include_proposed": True}))
    await _counted(proposed, AudienceCut(("s",)))
    assert asked == [("active", "conflicted"), ("active", "conflicted", "proposed")]


async def test_the_cut_reads_run_under_a_query_tag_of_their_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tags: dict[str, str] = {}

    async def vector_search(q: SearchQuery) -> list[SearchHit]:
        tags[q.namespace] = current_query_tag()
        return list(HITS[q.namespace])

    monkeypatch.setattr(retrieval, "vector_search", vector_search)
    # the request's tag stays first, so the request's work counts the statements
    with query_tag("memory.search req-1"):
        await _counted(_ctx(), AudienceCut(("s",)))
    assert (tags["k"], tags["s"]) == ("memory.search req-1", "memory.search req-1 audience_count")


async def test_the_cut_reads_score_as_the_pool_does_under_rrf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default plan fuses by reciprocal rank, each namespace's leg scoring its own
    memories by their ranks there. A cut read scored as `semantic` would keep the cosine,
    far above any such score, and count every memory it read; scored by its ranks, the
    third memory of the cut namespace falls below the pool's second."""
    from server.memory.app.retrieval.fusion import _rerank_fact_pool
    from server.memory.app.retrieval.search import _apply_plane_mask

    async def vector_search(q: SearchQuery) -> list[SearchHit]:
        q = _apply_plane_mask(q)
        return _rerank_fact_pool(list(HITS[q.namespace]), q)

    monkeypatch.setattr(retrieval, "vector_search", vector_search)
    ctx = _ctx(top_k=2, planes=("fact", "chunk", "lexical"))
    tally = await _counted(ctx, AudienceCut(("s",)))
    assert [h.memory_key for h in ctx.all_hits] == ["k1", "k2", "k3"]
    assert ctx.all_hits[1].rank_score < 0.1, "the pool is scored by reciprocal rank"
    assert tally.withheld == {"audience": {("s", "s1"), ("s", "s2")}}


@pytest.mark.parametrize(
    ("mode", "planes"),
    [
        ("rrf", ["fact", "chunk", "lexical"]),
        ("hybrid", ["record", "fact", "chunk", "lexical", "unmatched"]),
        ("graph", ["fact", "graph", "chunk"]),
        ("temporal", ["record", "fact", "temporal", "chunk"]),
        ("rrf", ["fact", "chunk"]),
        ("rrf", []),
    ],
)
def test_the_cut_reads_keep_the_home_mode_and_read_no_chunk_or_record(
    mode: str, planes: list[str]
) -> None:
    from server.memory.app.retrieval.search import _apply_plane_mask

    def scored(mask: list[str]) -> Any:
        q = SearchQuery("acme", "s", "shared", "a", "m", [0.1], 5, search_mode=mode)
        return _apply_plane_mask(replace(q, execution_planes=mask)).search_mode

    side = audience_count._side_planes(planes)
    assert scored(side) == scored(planes)
    assert side[0] == "fact" and not {"chunk", "record", "unmatched"} & set(side)


async def test_a_pool_shorter_than_the_page_counts_every_cut_memory(
    legs: dict[str, list[str]],
) -> None:
    tally = await _counted(_ctx(top_k=5), AudienceCut(("s",)))
    assert tally.counts() == {"audience": 3}


async def test_cut_namespaces_past_the_cap_mark_the_tally(legs: dict[str, list[str]]) -> None:
    tally = await _counted(_ctx(top_k=2), AudienceCut(("s",), uncounted=True))
    assert "s" in legs and tally.counts() == {"audience": 2} and tally.audience_uncounted


async def test_nothing_is_read_without_an_audience_a_tally_a_fan_out_or_a_first_pass(
    monkeypatch: pytest.MonkeyPatch, legs: dict[str, list[str]], user_rows: list[list[str]]
) -> None:
    ctx = _ctx()
    assert audience_count.launch(ctx, ["k"], AudienceCut(("s",))) is None
    with coverage_tally.collect() as tally:
        assert audience_count.launch(ctx, ["k"], None) is None
        for later in ({"_pass_depth": 1}, {"_merged_into_parent": True}):
            again = _ctx()
            again.input = again.input.model_copy(update=later)
            assert audience_count.launch(again, ["k"], AudienceCut(("s",), uncounted=True)) is None
        monkeypatch.setattr(audience_count.reach, "narrowed", lambda: False)
        assert audience_count.launch(ctx, ["k"], AudienceCut()) is None
        await audience_count.count(ctx)
    assert legs == {} and user_rows == [] and ctx.audience_count is None
    assert tally.counts() == {} and not tally.audience_uncounted


async def test_a_full_pool_sends_nothing_and_marks_the_tally(
    monkeypatch: pytest.MonkeyPatch, legs: dict[str, list[str]]
) -> None:
    monkeypatch.setattr(audience_count, "pool_has_room", lambda slots: False)
    degradations.begin()
    ctx = _ctx()
    tally = await _counted(ctx, AudienceCut(("s",)))
    assert "s" not in legs and [h.memory_key for h in ctx.all_hits] == ["k1", "k2", "k3"]
    assert tally.audience_uncounted and tally.counts() == {}
    assert any(n.startswith("memory.search: audience_uncounted") for n in degradations.current())


@pytest.mark.parametrize(
    ("mode", "planes", "slots"),
    [
        ("rrf", ("fact", "chunk", "lexical"), 3),
        ("hybrid", ("fact", "chunk", "lexical"), 5),
        ("bm25_hybrid", (), 5),
        ("hybrid", ("fact", "chunk"), 3),
    ],
)
async def test_the_pool_check_reserves_a_slot_for_each_statement_sent_at_once(
    monkeypatch: pytest.MonkeyPatch,
    legs: dict[str, list[str]],
    mode: str,
    planes: tuple[str, ...],
    slots: int,
) -> None:
    """A mode that fuses no lexical rank into the fact statement sends the lexical recall
    statement beside it when the side mask keeps `lexical`: two slots a namespace, and one
    for the presence read of the rows of one user."""
    asked: list[int] = []
    monkeypatch.setattr(audience_count, "pool_has_room", lambda n: asked.append(n) or True)
    ctx = _ctx(planes=planes)
    ctx.input = ctx.input.model_copy(update={"search_mode": mode})
    with coverage_tally.collect():
        audience_count.launch(ctx, ["k"], AudienceCut(("s", "j")))
        await audience_count.count(ctx)
    assert asked == [slots]


async def test_a_read_still_running_after_the_wait_is_stopped_and_marks_the_tally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pool waits `COUNT_WAIT_S` at most once it is ranked: the read still running
    then is cancelled, which stops its statements, and the page is served."""
    stopped = asyncio.Event()

    async def vector_search(q: SearchQuery) -> list[SearchHit]:
        if q.namespace == "s":
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                stopped.set()
                raise
        return list(HITS[q.namespace])

    monkeypatch.setattr(retrieval, "vector_search", vector_search)
    monkeypatch.setattr(coverage_tally, "COUNT_WAIT_S", 0.01)
    degradations.begin()
    ctx = _ctx()
    tally = await _counted(ctx, AudienceCut(("s",)))
    assert stopped.is_set() and [h.memory_key for h in ctx.all_hits] == ["k1", "k2", "k3"]
    assert tally.audience_uncounted and tally.counts() == {}
    assert degradations.current() == ["memory.search: audience_uncounted (TimeoutError)"]


async def test_a_failed_count_leaves_the_page_served_and_marks_the_tally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def vector_search(q: SearchQuery) -> list[SearchHit]:
        if q.namespace == "s":
            raise ConnectionError("store down")
        return list(HITS[q.namespace])

    monkeypatch.setattr(retrieval, "vector_search", vector_search)
    degradations.begin()
    ctx = _ctx()
    tally = await _counted(ctx, AudienceCut(("s",)))
    assert [h.memory_key for h in ctx.all_hits] == ["k1", "k2", "k3"]
    assert tally.audience_uncounted and tally.counts() == {}
    assert any(n.startswith("memory.search: audience_uncounted") for n in degradations.current())


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (
            Exception("Code: 10. DB::Exception: Not found column vec in block, size = 0"),
            "Exception",
        ),
        ("memory.search: reinforcement_unread", "part of the read failed open"),
    ],
)
async def test_a_read_that_fails_open_is_not_counted_and_keeps_its_notes(
    monkeypatch: pytest.MonkeyPatch, failure: Exception | str, reason: str
) -> None:
    """The fresh-part error the home legs fail open on fails the count, and a part of
    the read that failed open marks it too: neither counts a namespace as holding
    nothing, and no note of the side read reaches the answer but the mark's, which names
    a part that failed open by what it did."""

    async def vector_search(q: SearchQuery) -> list[SearchHit]:
        if q.namespace == "s":
            if isinstance(failure, Exception):
                raise failure
            degradations.partial(*failure.split(": "), "replica down")
        return list(HITS[q.namespace])

    monkeypatch.setattr(retrieval, "vector_search", vector_search)
    degradations.begin()
    ctx = _ctx()
    tally = await _counted(ctx, AudienceCut(("s",)))
    assert [h.memory_key for h in ctx.all_hits] == ["k1", "k2", "k3"]
    assert tally.audience_uncounted and tally.counts() == {}
    assert degradations.current() == [f"memory.search: audience_uncounted ({reason})"]


async def test_the_search_notes_the_cut_namespaces_of_its_fan_out() -> None:
    async def resolved() -> Fanout:
        return Fanout(
            org="acme", namespaces=("k", "p"), cap=8, audience_cut=AudienceCut(("j", "s"))
        )

    run = _SearchRun(
        rerank_override="",
        rerank_cfg_task=None,
        calibration_task=asyncio.ensure_future(asyncio.sleep(0)),
        fanout_task=asyncio.ensure_future(resolved()),
    )
    async with run:
        await _settle_namespaces(_ctx().input, run, {})
    assert run.namespaces == ["k", "p"] and run.audience_cut == AudienceCut(("j", "s"))
    alone = _SearchRun(
        rerank_override="",
        rerank_cfg_task=None,
        calibration_task=asyncio.ensure_future(asyncio.sleep(0)),
        fanout_task=None,
    )
    async with alone:
        await _settle_namespaces(_ctx().input, alone, {})
    assert alone.audience_cut is None, "a search of no fan-out counts nothing"


@pytest.mark.parametrize(
    ("scope", "settled", "uncounted", "cut", "state"),
    [
        ("all_mine", True, False, True, "searched"),
        ("all_mine", True, True, True, "partial"),
        ("all_mine", True, True, False, "partial"),
        ("all_mine", False, False, True, "partial"),
        ("this", True, False, True, "partial"),
        ("this", True, False, False, "searched"),
    ],
)
def test_the_memory_leg_reads_searched_only_when_its_fan_out_was_counted(
    monkeypatch: pytest.MonkeyPatch,
    scope: str,
    settled: bool,
    uncounted: bool,
    cut: bool,
    state: str,
) -> None:
    """A search over the fan-out counted what the audience cost it, and reads partly
    searched when part of that went uncounted, whether or not the request lost a
    namespace; a parked page (no settled input) or a scope that counts nothing reads so
    when the request lost one."""
    from server.memory.app.search.request import _settle_scope

    monkeypatch.setattr(handler.reach, "audience_cut", lambda: cut)
    monkeypatch.setattr(handler.reach, "narrowed", lambda: True)
    asked = MemorySearchInput(org="acme", namespace="k", query="q", namespace_scope=scope)
    out = MemorySearchOutput(results=[], embedding_model="m")
    if settled:
        out._settled_input = _settle_scope(asked)
    tally = coverage_tally.Tally(audience_uncounted=uncounted)
    tally.withheld["audience"] = {("s", "s1"), ("s", "s2")}
    cov = handler._coverage(asked, out, tally, vector_index_read.Report())
    [leg] = cov.legs
    assert leg.state == state
    assert cov.withheld == {"audience": 2} and cov.complete is False
    assert "2" not in cov.summary and "audience" not in cov.summary


def test_memory_search_reports_the_cut_of_the_label_scope_its_hits_are_labelled_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when memory.search labels its hits outside the count its coverage reads: a
    label scope whose sets name a namespace the audience cut costs rows no read counts, so
    the memory leg of a first page over the fan-out reads partly searched for the
    audience."""
    from server.auth import audience_label, reach
    from server.core import label_scope
    from server.memory.api.models_search import _MemorySearchHit
    from server.memory.app.search.request import _settle_scope

    asked = MemorySearchInput(org="acme", namespace="team", query="q", namespace_scope="all_mine")
    hit = _MemorySearchHit(
        memory_key="k1", memory_type="semantic", content_excerpt="k1", distance=0.1, similarity=0.9
    )
    hit._row_identity = ("writer", "-", "-")

    async def search(input: MemorySearchInput) -> MemorySearchOutput:
        out = MemorySearchOutput(results=[hit], embedding_model="m")
        out._settled_input = _settle_scope(asked)
        return out

    async def scope(org: str, targets: Any) -> label_scope.LabelScope:
        # As `request_scope` notes a scope whose label sets name a namespace the audience cut.
        reach.note_uncounted()
        return label_scope.LabelScope(targets=tuple(sorted(targets)))

    async def labels(org: str, namespaces: Any) -> dict[str, str]:
        return dict.fromkeys(namespaces, "internal")

    async def not_ended(*args: Any, **kwargs: Any) -> bool:
        return False

    monkeypatch.setattr(handler, "_memory_search", search)
    monkeypatch.setattr(handler.scan_ceiling, "refuse_search", lambda *_a: None)
    monkeypatch.setattr(handler.serve_line, "mark_ended", not_ended)
    monkeypatch.setattr(label_scope, "scope", scope)
    monkeypatch.setattr(audience_label, "audience_labels", labels)
    served = asyncio.run(handler.handle_memory_search_op(asked))
    assert hit.audience_label == "internal"
    assert served.coverage is not None
    [leg] = served.coverage.legs
    assert (leg.state, leg.reason) == ("partial", "audience")


@pytest.mark.parametrize(
    ("noted", "lost"), [("search", True), ("labels", True), ("another_leg", False)]
)
def test_a_loom_search_memory_leg_reads_partial_only_for_what_its_own_reads_cost(
    monkeypatch: pytest.MonkeyPatch, noted: str, lost: bool
) -> None:
    """Fails when the labelled rows the audience cut mark every leg of the request: the
    memory section counts its own reads, so a cut its search's label scope noted, or the
    scope its hits are labelled from, makes it partial and leaves the count around it
    unmarked, and one another leg's read noted while it ran does not."""
    from server.auth import audience_label, reach
    from server.core import label_scope
    from server.memory.api.models_search import _MemorySearchHit
    from server.memory.app.loom_search import fanout

    hit = _MemorySearchHit(
        memory_key="k1", memory_type="semantic", content_excerpt="k1", distance=0.1, similarity=0.9
    )
    hit._row_identity = ("writer", "-", "-")

    async def memory(input: MemorySearchInput, *, repo_namespace: str) -> MemorySearchOutput:
        if noted == "search":
            reach.note_uncounted()
        return MemorySearchOutput(results=[hit], embedding_model="m")

    async def kept(*args: Any) -> None:
        return None

    async def scope(org: str, targets: Any) -> label_scope.LabelScope:
        # As `request_scope` notes a scope whose label sets name a namespace the audience cut.
        if noted == "labels":
            reach.note_uncounted()
        return label_scope.LabelScope(targets=tuple(sorted(targets)))

    async def labels(org: str, namespaces: Any) -> dict[str, str]:
        return dict.fromkeys(namespaces, "internal")

    monkeypatch.setattr(fanout, "memory_with_repo_decisions", memory)
    monkeypatch.setattr(fanout, "drop_off_line_search_hits", kept)
    monkeypatch.setattr(fanout, "_memory_input", lambda plan: None)
    monkeypatch.setattr(label_scope, "scope", scope)
    monkeypatch.setattr(audience_label, "audience_labels", labels)
    plan = SimpleNamespace(
        org="acme",
        namespace="team",
        named=None,
        namespaces=("team", "s"),
        namespace_scope="all_mine",
        instants=None,
        repo_namespace="",
        namespaces_skipped=[],
        input=SimpleNamespace(page="", include_scoped=False),
    )

    async def answer() -> tuple[coverage_tally.Tally, Any]:
        with coverage_tally.collect() as outer:
            if noted == "another_leg":
                reach.note_uncounted()
            return outer, await fanout._MemorySection().run(plan)  # type: ignore[arg-type]

    outer, result = asyncio.run(answer())
    assert hit.audience_label == "internal"
    assert result.audience_lost is lost
    assert outer.audience_uncounted is not lost


# The store's read itself: every test of the search reads it through a fake.
_holds_user_rows = embeddings.holds_user_rows
SERVED = ("active", "conflicted")


class _Recorder:
    """A ClickHouse client that keeps the statements it is sent and answers `row`."""

    def __init__(self, row: dict[str, Any] | None = None) -> None:
        self.row = row
        self.sent: list[tuple[str, dict[str, Any]]] = []

    async def query_one(self, sql: str, params: dict[str, Any]) -> dict[str, Any] | None:
        self.sent.append((sql, params))
        return self.row


async def test_the_presence_read_asks_once_and_overstates_at_most() -> None:
    """One statement over the namespaces, without `FINAL`, stopping at the first row and
    reading live rows in the statuses asked; nothing is sent for no namespace."""
    ch = _Recorder()
    assert await _holds_user_rows("acme", [], SERVED, ch=ch) is False and ch.sent == []
    assert await _holds_user_rows("acme", ["s", "k", "s"], SERVED, ch=ch) is False
    [(sql, params)] = ch.sent
    assert "FINAL" not in sql and sql.endswith("LIMIT 1") and "user_id != '-'" in sql
    assert "tombstoned_at IS NULL AND status IN {statuses:Array(String)}" in sql
    assert params == {"org": "acme", "nss": ["k", "s"], "statuses": list(SERVED)}
    assert await _holds_user_rows("acme", ["k"], SERVED, ch=_Recorder({"held": 1})) is True


@pytest.mark.skipif(CLICKHOUSE is None, reason="needs the clickhouse binary")
async def test_only_a_live_served_row_of_one_user_in_the_namespaces_asked_answers() -> None:
    ch = _Recorder()
    await _holds_user_rows("o", ["n", "m"], SERVED, ch=ch)
    [(sql, params)] = ch.sent

    def setup(*rows: tuple[str, str, str, str, str]) -> list[str]:
        return [
            *EMBEDDINGS,
            *(
                "INSERT INTO loom.memory_embeddings (org, namespace, user_id, memory_key, "
                "status, tombstoned_at, embedding, memory_key_embedding) "
                f"SELECT '{o}', '{n}', '{u}', 'k', '{status}', {tombstoned}, "
                "arrayWithConstant(3072, 0.5), arrayWithConstant(3072, 0.5)"
                for o, n, u, status, tombstoned in rows
            ),
        ]

    # Rows of no user in the namespaces, rows of one user elsewhere, and rows of one user
    # in them that the search would not serve: tombstoned, or in another status.
    elsewhere = [
        ("o", "n", "-", "active", "NULL"),
        ("o", "m", "-", "active", "NULL"),
        ("o", "other", "u1", "active", "NULL"),
        ("x", "n", "u1", "active", "NULL"),
        ("o", "n", "u1", "active", "now()"),
        ("o", "m", "u1", "superseded", "NULL"),
    ]
    assert run(setup(*elsewhere), sql, params) == []
    served = ("o", "m", "u1", "conflicted", "NULL")
    assert run(setup(*elsewhere, served), sql, params) == [{"held": 1}]
