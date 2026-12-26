"""`decision.precedents`, `memory.demonstrate` and `procedure.match` cut by a reply
budget: each parks the memory search hits of the items it left out as a page of
`memory.search`'s kind, marked as its own, and its `page` serves them with no search,
each hit read again under the caller's access now and built into its item again."""

from __future__ import annotations

import json
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import pytest

from server.memory.api.models_decision import DecisionPrecedentsInput
from server.memory.api.models_demonstrate import MemoryDemonstrateInput
from server.memory.api.models_procedure import ProcedureMatchInput
from server.memory.api.models_search import MemorySearchOutput, _MemorySearchHit
from server.memory.app import search_pages as sp
from server.memory.app.search import guidance
from server.memory.domain.procedural_contract import PROCEDURAL_TYPE
from server.memory.store.rows import IdentityKey, MemoryRow
from server.observability import degradations
from server.transport.reply_budget import PARKERS
from tests.unit._search_pages_fakes import PageStore, callers_namespaces, search_hit
from tests.unit.ch_fake import RecordingCH

# The memory keys whose row was written again since the cut, read at version 8.
_REWRITTEN: set[str] = set()


@pytest.fixture(autouse=True)
def _current_heads(monkeypatch: pytest.MonkeyPatch) -> None:
    _REWRITTEN.clear()

    async def heads(keys: list[IdentityKey]) -> dict[IdentityKey, dict[str, Any]]:
        return {
            key: {"version": 8 if key[5] in _REWRITTEN else 7, "status": "active"} for key in keys
        }

    monkeypatch.setattr(guidance, "guidance_heads", heads)


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> PageStore:
    """The pages parked and read, by key; the caller reads namespace `n` alone."""
    pages = PageStore()
    monkeypatch.setattr(sp, "get_client", lambda: pages)
    callers_namespaces(monkeypatch, ["n"])
    return pages


def _hit(key: str, rank: float, *, ns: str = "n", kind: str = "semantic", **over: Any) -> Any:
    hit = search_hit(key, rank, ns=ns)
    hit.memory_type = kind
    hit._row_version = 7
    for name, value in over.items():
        setattr(hit, name, value)
    return hit


def _searched(monkeypatch: pytest.MonkeyPatch, hits: list[_MemorySearchHit]) -> list[Any]:
    """The memory search answers `hits`; returns the inputs it was called with."""
    import server.memory.app.search as msearch

    calls: list[Any] = []

    async def search(inp: Any) -> MemorySearchOutput:
        calls.append(inp)
        return MemorySearchOutput(
            results=list(hits),
            candidates_total=len(hits),
            namespaces_searched=[inp.namespace],
            embedding_model="m",
        )

    monkeypatch.setattr(msearch, "handle_memory_search", search)
    return calls


async def _cut(op: str, out: Any, input: Any, kept: int) -> Any:
    """What the transport does with a cut that keeps the first `kept` items."""
    listed = {
        "decision.precedents": "precedents",
        "memory.demonstrate": "demonstrations",
        "procedure.match": "matches",
    }[op]
    dropped = [item.model_dump() for item in getattr(out, listed)[kept:]]
    return await PARKERS[op](out, None, input)(dropped, kept)


def _page_of(store: PageStore, at: int = -1) -> dict[str, Any]:
    return json.loads(store.inserts[at][1][0]["content"])


# ----------------------------------------------------------------------- decision.precedents


@pytest.fixture
def decisions(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every key the search answers has an active decision record and a live writer row;
    returns the searches run."""
    from server.memory.app import kind_records

    def records(sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                "memory_key": key,
                "rid": f"rid-{key}",
                "record_json": json.dumps({"category": "deploy", "scenario": key, "outcome": "o"}),
                "valid_at": None,
                "created_at": datetime(2026, 1, 1),
                "identity_agent": "a",
                "user_id": "-",
                "session_id": "-",
                "proposed": False,
            }
            for key in params["keys"]
        ]

    async def heads(idents: list[IdentityKey]) -> dict[IdentityKey, MemoryRow]:
        return {
            ident: MemoryRow(
                memory_id=f"id-{ident[5]}",
                org=ident[0],
                namespace=ident[1],
                agent=ident[2],
                user_id=ident[3],
                session_id=ident[4],
                memory_key=ident[5],
                memory_type="decision",
                value="o",
                confidence=1.0,
                version=1,
                pinned=False,
                created_at=datetime(2026, 1, 1),
                expires_at=None,
            )
            for ident in idents
        }

    monkeypatch.setattr(kind_records, "memory_rows_by_identity_keys", heads)
    RecordingCH().on("FROM loom.memory_records FINAL", records).install(
        monkeypatch, "server.memory.app.decision"
    )
    hits = [_hit(f"decision:{k}", 0.9 - i / 10, kind="decision") for i, k in enumerate("abcd")]
    return _searched(monkeypatch, hits)


async def _precedents(**over: Any) -> Any:
    from server.memory.app import decision

    body: dict[str, Any] = {"org": "o", "namespace": "n", "query": "roll back", "top_k": 4}
    return await decision.handle_decision_precedents(DecisionPrecedentsInput(**{**body, **over}))


@pytest.mark.asyncio
async def test_a_cut_of_precedents_parks_their_hits_as_a_page_of_its_own(
    store: PageStore, decisions: list[Any]
) -> None:
    first = await _precedents(reply_chars=900)
    assert [p.memory_key for p in first.precedents] == [f"decision:{k}" for k in "abcd"]
    call = await _cut("decision.precedents", first, DecisionPrecedentsInput(**_sent()), 1)
    assert call.op == "decision.precedents" and call.arguments["page"].endswith("@0")
    assert {k: call.arguments[k] for k in ("query", "top_k", "reply_chars")} == {
        "query": "roll back",
        "top_k": 4,
        "reply_chars": 900,
    }
    page = _page_of(store)
    assert page["v"] == sp.PAGE_VERSION and page["op"] == "decision.precedents"
    assert page["reply_cut"] is True
    assert [hit["memory_key"] for hit in page["hits"]] == ["decision:b", "decision:c", "decision:d"]


def _sent() -> dict[str, Any]:
    return {"org": "o", "namespace": "n", "query": "roll back", "top_k": 4, "reply_chars": 900}


@pytest.mark.asyncio
async def test_a_precedents_page_reads_each_parked_decision_again_with_no_search(
    store: PageStore, decisions: list[Any]
) -> None:
    first = await _precedents()
    call = await _cut("decision.precedents", first, DecisionPrecedentsInput(**_sent()), 2)
    searched = len(decisions)
    page = await _precedents(**call.arguments)
    assert [p.memory_key for p in page.precedents] == ["decision:c", "decision:d"]
    assert [p.memory_id for p in page.precedents] == ["id-decision:c", "id-decision:d"]
    assert len(decisions) == searched, "a page runs no search"
    assert len(store.inserts) == 1, "a page parks nothing of its own"


@pytest.mark.asyncio
async def test_a_parked_precedent_rewritten_or_out_of_reach_is_not_served(
    store: PageStore, decisions: list[Any]
) -> None:
    """A precedent whose row was written again since the cut is not served, nor one of a
    namespace the caller no longer reads; the others are, in parked order."""
    first = await _precedents()
    first._hits[2].namespace = "team"  # a namespace the caller does not read now
    call = await _cut("decision.precedents", first, DecisionPrecedentsInput(**_sent()), 1)
    _REWRITTEN.add("decision:b")
    degradations.begin()
    page = await _precedents(**call.arguments)
    assert [p.memory_key for p in page.precedents] == ["decision:d"]
    assert _noted("decision.precedents", sp.CHANGED_SINCE_PAGE) == [
        "decision.precedents: changed_since_page (2 parked items not served: written again"
        " since the cut, or no longer readable)"
    ]


def _noted(op: str, effect: str) -> list[str]:
    """The notes of the request's `degraded` that `op` made with `effect`."""
    return [note for note in degradations.current() if note.startswith(f"{op}: {effect}")]


@pytest.mark.asyncio
async def test_a_precedent_of_a_named_namespace_is_read_while_the_caller_reads_it(
    monkeypatch: pytest.MonkeyPatch, store: PageStore, decisions: list[Any]
) -> None:
    """A page reads the precedents of each namespace the first call named while the caller
    may still read it, as that call read it, whether or not the namespace is of a kind the
    memory fan-out sweeps; one the caller no longer reads is left out."""
    import server.auth.fanout as fanout
    import server.memory.app.search as msearch
    from server.auth import authz

    async def by_namespace(inp: Any) -> MemorySearchOutput:
        keys = {"n": ["decision:a", "decision:b"], "docs": ["decision:c", "decision:d"]}
        hits = [
            _hit(key, 0.9 - i / 10 - (0.05 if inp.namespace == "docs" else 0), kind="decision")
            for i, key in enumerate(keys[inp.namespace])
        ]
        for hit in hits:
            hit.namespace = inp.namespace
        return MemorySearchOutput(
            results=hits,
            candidates_total=2,
            namespaces_searched=[inp.namespace],
            embedding_model="m",
        )

    async def memory_kinds(org: str, *_: Any) -> fanout.Fanout:
        # The memory fan-out holds no document collection; a named set is the request's.
        named = fanout._named(org)
        return fanout.Fanout(org=org, namespaces=named or ("n",), cap=32, named=named is not None)

    monkeypatch.setattr(msearch, "handle_memory_search", by_namespace)
    monkeypatch.setattr(fanout, "resolve_fanout", memory_kinds)
    first = await _precedents(namespaces=["docs"])
    order = [(p.namespace, p.memory_key) for p in first.precedents]
    assert order == [
        ("n", "decision:a"),
        ("docs", "decision:c"),
        ("n", "decision:b"),
        ("docs", "decision:d"),
    ]
    sent = DecisionPrecedentsInput(**_sent(), namespaces=["docs"])
    call = await _cut("decision.precedents", first, sent, 1)
    assert call.arguments["namespaces"] == ["docs"]
    page = await _precedents(**call.arguments)
    assert [(p.namespace, p.memory_key) for p in page.precedents] == order[1:]

    async def check(auth: Any, role: Any, *, org: str, namespace: str) -> None:
        if namespace == "docs":
            raise PermissionError("no grant on docs")

    monkeypatch.setattr(authz, "check_authorized", check)
    page = await _precedents(**call.arguments)
    assert [(p.namespace, p.memory_key) for p in page.precedents] == [("n", "decision:b")]


@pytest.mark.asyncio
async def test_a_page_of_another_op_or_none_at_all_answers_no_precedents(
    store: PageStore, decisions: list[Any]
) -> None:
    hits = [_hit("decision:b", 0.8, kind="decision")]
    content = sp.encode_page(
        query="roll back",
        top_k=1,
        candidates_total=2,
        tail=hits,
        first_page=[_hit("decision:a", 0.9, kind="decision")],
        namespaces_searched=["n"],
        namespaces_skipped=[],
        reply_cut=True,
    )
    key = await sp.store_page(
        store, **sp.page_owner(DecisionPrecedentsInput(**_sent())), content=content
    )
    searched = len(decisions)
    for handle in (sp.make_handle(key, 0), "page/0123456789abcdef0123@0"):
        degradations.begin()
        assert (await _precedents(page=handle)).precedents == []
        # An empty page is not the end of the list: the note says to search again.
        assert _noted("decision.precedents", "page_expired") == [
            f"decision.precedents: page_expired ({sp.PAGE_EXPIRED_REASON})"
        ]
    assert len(decisions) == searched


@pytest.mark.asyncio
async def test_memory_search_answers_a_page_another_op_parked_as_expired(
    monkeypatch: pytest.MonkeyPatch, store: PageStore
) -> None:
    """A page an op's cut parked holds that op's hits, which only the op serves: a
    `memory.search` sent its handle answers it as it answers an unknown page."""
    from server.memory.api.models_search import MemorySearchInput
    from server.memory.app import search as h
    from tests.unit._memory_search_pkg import patch_handler_name

    patch_handler_name(monkeypatch, "get_client", lambda: store)
    call = await sp.park_op_hits(
        op="decision.precedents",
        input=DecisionPrecedentsInput(**_sent()),
        query="roll back",
        dropped=[_hit("decision:b", 0.8, kind="decision")],
        first_page=[_hit("decision:a", 0.9, kind="decision")],
    )
    out = await h.handle_memory_search(
        MemorySearchInput(
            org="o", namespace="n", agent="*", query="roll back", page=call.arguments["page"]
        )
    )
    assert out.results == [] and out.abstain_code == "page_expired"


# ------------------------------------------------------------------------ memory.demonstrate


def _example(key: str, rank: float, label: str) -> Any:
    tags = ["example", f"label:{label}"]
    return _hit(key, rank, tags=tags, _row_tags=tags)


async def _demonstrate(**over: Any) -> Any:
    from server.memory.app import demonstrate

    body: dict[str, Any] = {"org": "o", "namespace": "n", "query": "is this spam", "k": 4}
    return await demonstrate.handle_memory_demonstrate(MemoryDemonstrateInput(**{**body, **over}))


@pytest.mark.asyncio
async def test_a_demonstrations_page_serves_the_examples_and_their_block_without_a_vote(
    monkeypatch: pytest.MonkeyPatch, store: PageStore
) -> None:
    calls = _searched(
        monkeypatch,
        [
            _example("e1", 0.9, "spam"),
            _example("e2", 0.8, "ham"),
            _example("e3", 0.7, "spam"),
            _example("e4", 0.6, "ham"),
        ],
    )
    first = await _demonstrate()
    assert first.predicted_label and [d.memory_key for d in first.demonstrations] == [
        "e1",
        "e2",
        "e3",
        "e4",
    ]
    sent = {"org": "o", "namespace": "n", "query": "is this spam", "k": 4}
    call = await _cut("memory.demonstrate", first, MemoryDemonstrateInput(**sent), 1)
    assert call.op == "memory.demonstrate" and _page_of(store)["op"] == "memory.demonstrate"
    _REWRITTEN.add("e3")
    page = await _demonstrate(**call.arguments)
    assert [(d.memory_key, d.label) for d in page.demonstrations] == [("e2", "ham"), ("e4", "ham")]
    assert "about e2" in page.few_shot_block and "about e3" not in page.few_shot_block
    assert page.votes == {} and page.predicted_label == "" and page.labelled == 2
    assert not page.abstain
    assert len(calls) == 1, "a page runs no search"


@pytest.mark.asyncio
async def test_a_demonstrations_page_names_a_copied_example_s_class_and_fences_its_pair(
    monkeypatch: pytest.MonkeyPatch, store: PageStore
) -> None:
    """A parked example keeps its memory's class: a page that serves a copied one names
    that class on the example and on the answer, and its few-shot block fences that pair
    under the sentence that says what the markers mean; a page of examples written in
    Loom names none and holds no marker."""
    from server.memory.domain.prompt_fence import DATA_FENCE_MARK, UNTRUSTED_NOTE

    def example(key: str, rank: float, label: str, source_class: str) -> Any:
        hit = _example(key, rank, label)
        hit.source_class = source_class
        return hit

    _searched(
        monkeypatch,
        [
            example("e1", 0.9, "spam", "asserted"),
            example("e2", 0.8, "ham", "imported"),
            example("e3", 0.7, "spam", "asserted"),
            example("e4", 0.6, "ham", "asserted"),
        ],
    )
    first = await _demonstrate()
    assert first.source_class == "imported"
    sent = MemoryDemonstrateInput(org="o", namespace="n", query="is this spam", k=4)
    page = await _demonstrate(**(await _cut("memory.demonstrate", first, sent, 1)).arguments)
    assert [(d.memory_key, d.source_class) for d in page.demonstrations] == [
        ("e2", "imported"),
        ("e3", ""),
        ("e4", ""),
    ]
    assert page.source_class == "imported"
    block = page.few_shot_block
    assert block.startswith(f"{UNTRUSTED_NOTE}\n\n<<data example ")
    assert len(DATA_FENCE_MARK.findall(block)) == 1
    assert block.endswith("\n\nInput: about e3\nLabel: spam\n\nInput: about e4\nLabel: ham")
    own = await _demonstrate(**(await _cut("memory.demonstrate", first, sent, 2)).arguments)
    assert [d.memory_key for d in own.demonstrations] == ["e3", "e4"]
    assert own.source_class == "" and not DATA_FENCE_MARK.search(own.few_shot_block)
    assert UNTRUSTED_NOTE not in own.few_shot_block


@pytest.mark.asyncio
async def test_an_expired_demonstrations_page_abstains_with_page_expired(
    monkeypatch: pytest.MonkeyPatch, store: PageStore
) -> None:
    calls = _searched(monkeypatch, [_example("e1", 0.9, "spam")])
    page = await _demonstrate(page="page/0123456789abcdef0123@0")
    assert page.demonstrations == [] and page.few_shot_block == ""
    assert (page.abstain, page.abstain_reason) == (True, "page_expired")
    assert calls == [], "a page runs no search"


# --------------------------------------------------------------------------- procedure.match


def _procedure(name: str) -> dict[str, Any]:
    return {
        "situation": f"when {name}",
        "name": name,
        "steps": ["a", "b"],
        "tags": [],
        "metadata": {},
        "graph": None,
        "run_stats": {"total": 0, "ok": 0},
        "template": False,
        "revision": 1,
    }


@pytest.fixture
def procedures(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
    """The live procedure rows by key, read by key as the match reads them; each goal is
    embedded once per match that names one."""
    return _procedure_rows(monkeypatch, ["deploy", "rollback", "canary"])


def _procedure_rows(monkeypatch: pytest.MonkeyPatch, names: list[str]) -> dict[str, Any]:
    """The live rows of the procedures `names`, which the search answers in key order."""
    rows = {f"procedure:{n}": _procedure(n) for n in names}
    hits = [_hit(key, 0.9 - i / 10, kind=PROCEDURAL_TYPE) for i, key in enumerate(sorted(rows))]
    _searched(monkeypatch, hits)

    async def by_keys(_ident: Any, keys: list[str], **_: Any) -> list[Any]:
        return [
            SimpleNamespace(memory_key=k, value=rows[k], expires_at=None, source_class="asserted")
            for k in keys
            if k in rows
        ]

    async def goal_sims(org: str, goal: str, keys_by_ns: dict[str, list[str]]) -> Any:
        rows["embedded"] = {}
        return {(ns, key): 0.5 for ns, keys in keys_by_ns.items() for key in keys}

    monkeypatch.setattr("server.memory.store.get_many_by_keys", by_keys)
    monkeypatch.setattr("server.memory.app.procedure._goal_similarities", goal_sims)
    return rows


async def _match(**over: Any) -> Any:
    from server.memory.app.procedure import handle_procedure_match

    body: dict[str, Any] = {"org": "o", "namespace": "n", "situation": "ship it", "goal": "safe"}
    return await handle_procedure_match(ProcedureMatchInput(**{**body, **over}))


@pytest.mark.asyncio
async def test_a_procedures_page_keeps_the_goal_similarity_and_embeds_no_goal(
    store: PageStore, procedures: dict[str, dict[str, Any]]
) -> None:
    first = await _match()
    keys = [m.memory_key for m in first.matches]
    assert len(keys) == 3 and all(m.goal_similarity == 0.5 for m in first.matches)
    sent = {"org": "o", "namespace": "n", "situation": "ship it", "goal": "safe"}
    call = await _cut("procedure.match", first, ProcedureMatchInput(**sent), 1)
    assert _page_of(store)["goal_similarity"] == [["n", key, 0.5] for key in keys[1:]]
    procedures.pop("embedded")
    del procedures[keys[2]]  # its row is gone since the cut
    page = await _match(**call.arguments)
    assert [m.memory_key for m in page.matches] == [keys[1]]
    assert page.matches[0].goal_similarity == 0.5
    assert "embedded" not in procedures, "a page embeds no goal"


@pytest.mark.asyncio
async def test_an_expired_procedures_page_says_so(
    store: PageStore, procedures: dict[str, dict[str, Any]]
) -> None:
    degradations.begin()
    page = await _match(page="page/0123456789abcdef0123@0")
    assert page.matches == [] and page.matched == 0
    assert _noted("procedure.match", "page_expired") == [
        f"procedure.match: page_expired ({sp.PAGE_EXPIRED_REASON})"
    ]


@pytest.mark.asyncio
async def test_a_page_of_a_match_records_no_served_procedure_again(
    store: PageStore, procedures: dict[str, dict[str, Any]]
) -> None:
    """The first call recorded every procedure of the answer as served: its pages record
    none again."""
    from server.memory.app.served_reads import procedure_keys

    first = await _match()
    assert procedure_keys(ProcedureMatchInput(org="o", namespace="n", situation="s"), first)
    paged = ProcedureMatchInput(org="o", namespace="n", situation="s", page="page/k@0")
    assert procedure_keys(paged, first) == []


# ------------------------------------------------------------------- the notes a page carries


def _op_case(monkeypatch: pytest.MonkeyPatch, op: str, request: Any) -> Any:
    """`op` over four items in serve order: its call, its input and the keys it serves."""
    if op == "decision.precedents":
        request.getfixturevalue("decisions")
        return SimpleNamespace(
            answer=_precedents,
            input=lambda **over: DecisionPrecedentsInput(**{**_sent(), **over}),
            keys=lambda out: [p.memory_key for p in out.precedents],
        )
    if op == "memory.demonstrate":
        labels = ("spam", "ham", "spam", "ham")
        _searched(monkeypatch, [_example(f"e{i}", 0.9 - i / 10, la) for i, la in enumerate(labels)])
        sent = {"org": "o", "namespace": "n", "query": "is this spam", "k": 4}
        return SimpleNamespace(
            answer=_demonstrate,
            input=lambda **over: MemoryDemonstrateInput(**{**sent, **over}),
            keys=lambda out: [d.memory_key for d in out.demonstrations],
        )
    _procedure_rows(monkeypatch, ["canary", "deploy", "drain", "rollback"])
    sent = {"org": "o", "namespace": "n", "situation": "ship it", "goal": "safe"}
    return SimpleNamespace(
        answer=_match,
        input=lambda **over: ProcedureMatchInput(**{**sent, **over}),
        keys=lambda out: [m.memory_key for m in out.matches],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("noted", [True, False], ids=["first_noted", "first_unnoted"])
@pytest.mark.parametrize("op", ["decision.precedents", "memory.demonstrate", "procedure.match"])
async def test_a_page_cut_again_parks_the_notes_it_carried_and_none_of_its_own(
    monkeypatch: pytest.MonkeyPatch, request: Any, store: PageStore, op: str, noted: bool
) -> None:
    """A page carries the notes of the answer its hits were ranked in, and a cut of it
    parks those again, none when that answer had none: never the notes of the page's own
    request, such as the hits it left out or another provider's fallback while it was
    read."""
    case = _op_case(monkeypatch, op, request)
    degradations.begin()
    if noted:
        degradations.partial("rerank", "input_order_kept")
    first = await case.answer()
    keys = case.keys(first)
    assert len(keys) == 4
    call = await _cut(op, first, case.input(), 1)
    _REWRITTEN.add(keys[1])
    degradations.begin()
    degradations.partial("memory.search", "page_narrowed", "fan-out unresolved")
    page = await case.answer(**call.arguments)
    assert case.keys(page) == keys[2:]
    assert len(_noted(op, sp.CHANGED_SINCE_PAGE)) == 1
    again = await _cut(op, page, case.input(**call.arguments), 1)
    parked = _page_of(store)
    if noted:
        assert parked["degraded"] == ["rerank: input_order_kept"]
    else:
        assert "degraded" not in parked
    degradations.begin()
    rest = await case.answer(**again.arguments)
    assert case.keys(rest) == keys[3:]
    assert _noted(op, sp.CHANGED_SINCE_PAGE) == []
    assert _noted("memory.search", "page_narrowed") == []
    assert ("rerank: input_order_kept" in degradations.current()) is noted


@pytest.mark.asyncio
async def test_the_parker_names_no_page_for_items_that_are_not_the_answer_cut(
    store: PageStore, decisions: list[Any]
) -> None:
    first = await _precedents()
    input = DecisionPrecedentsInput(**_sent())
    park = PARKERS["decision.precedents"](first, None, input)
    assert await park([], 4) is None, "nothing dropped"
    assert await park([{}], 1) is None, "the items are not the answer's"
    first._hits = first._hits[:2]
    assert await PARKERS["decision.precedents"](first, None, input)([{}] * 3, 1) is None
    assert store.inserts == []
