"""An implementation preview can replace a documented forwarding function."""

from __future__ import annotations

from textwrap import indent
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from server.code.app.search import pipeline, preview
from server.code.domain.extract.lang_python import parse_python
from server.code.domain.extract.py_decorated_chunks import python_chunks
from server.code.domain.index.question_kind import question_kind
from server.code.domain.units import CodeUnit

_QUERY = "how does queued message delivery work"
_DOC = (
    "Deliver a message to the selected queue and return a receipt for tracking its progress.\n"
    "Delivery waits for space before accepting a new message."
)
_FORWARD = """with Sender(channel) as sender:
    with sender.send(message) as receipt:
        yield receipt"""


def _function(path, source):
    parsed = parse_python("src/" + path + ".py", source.encode())
    single = next(c for c in python_chunks(parsed, max_chars=6000) if c.kind == "function")
    return CodeUnit(
        unit_id=path,
        path=single.path,
        symbol=single.scope,
        kind=single.kind,
        start_line=single.start_line,
        end_line=single.end_line,
        body=single.content,
        via="both",
        score=0.02,
    )


@pytest.fixture
def page(monkeypatch):
    send = f'''def send(self, message):
    """
{indent(_DOC, "    ")}
    """
    return self.channel.push(message)
'''
    wrapper = f'''@contextmanager
def send(channel, message):
    """
{indent(_DOC, "    ")}
    """
{indent(_FORWARD, "    ")}
'''
    units = [
        _function("sender", "class Sender:\n" + indent(send, "    ")),
        _function("public", wrapper),
        _function("queue", "def enqueue(message):\n    return write(message)\n"),
        _function("payload", "class Message:\n    def encode(self):\n        return self.data\n"),
    ]
    reads = []

    async def gather(repo, org, ns, state, *, query, **kwargs):
        state.work["question_kind"] = question_kind(query)

    async def verify(repo, org, ns, spans, extents, budget, reader):
        reads.append([r.path for r in spans])
        return False

    monkeypatch.setattr(preview, "_verify", verify)
    monkeypatch.setattr(
        preview, "repo_for_namespace", lambda *_: SimpleNamespace(path_prefixes=("src/",))
    )
    monkeypatch.setattr(pipeline, "_gather_legs", gather)
    monkeypatch.setattr(pipeline, "_fuse", lambda *_: (units, "rrf"))
    monkeypatch.setattr(pipeline, "_calibrate", lambda *_, **__: True)
    monkeypatch.setattr(pipeline, "_rank_units", AsyncMock(return_value=units))

    async def run(*, query=_QUERY, bodies="preview", **kwargs):
        result = await pipeline.search(None, "org", "ns", query=query, bodies=bodies, **kwargs)
        if bodies == "preview":
            assert reads.pop() == [u.path for u in result.units]
            assert not reads and len(result.units) <= 3
        return result

    return units, run


async def test_preview_keeps_the_method_and_shows_the_queried_owner(page):
    units, run = page
    result = await run(top_k=4)
    assert [u.unit_id for u in result.units] == ["sender", "queue", "payload"]
    assert [u.score for u in result.units] == [units[i].score for i in (0, 2, 3)]
    assert result.retrieval_work["preview_delegates"] == 1


@pytest.mark.parametrize(
    "case",
    [
        "name",
        "docs",
        "receiver",
        "target",
        "package",
        "short",
        "missing",
        "wrapped",
        "comment",
        "owner",
        "via",
        "outside",
        "test",
        "large",
    ],
)
async def test_preview_keeps_unproven_wrappers_and_rejects_unsafe_replacements(page, case):
    units, run = page
    wrapper, candidate = units[1], units[3]
    if case == "name":
        wrapper.symbol = "src.public::deliver"
    elif case == "docs":
        wrapper.body = wrapper.body.replace("progress", "status")
    elif case == "receiver":
        wrapper.body = wrapper.body.replace("sender.send", "other.send")
    elif case == "target":
        wrapper.body = wrapper.body.replace("Sender(channel)", "Source(channel)")
    elif case == "package":
        units[0].symbol = "other.sender::Sender::send"
    elif case == "short":
        for unit in units[:2]:
            for line in _DOC.splitlines():
                unit.body = unit.body.replace(line, "A brief description")
    elif case == "missing":
        candidate.body = ""
    elif case == "wrapped":
        wrapper.body = wrapper.body.replace("yield receipt", "yield transform(receipt)")
    elif case == "comment":
        wrapper.body = wrapper.body.replace("with sender.send", "# with sender.send")
    elif case == "owner":
        candidate.symbol = "src.payload::Header::encode"
    elif case == "via":
        candidate.via = "vector"
    elif case == "outside":
        candidate.path = "private/payload.py"
    elif case == "test":
        candidate.path = "src/tests/test_payload.py"
    else:
        wrapper.body = " " * 10_000 + wrapper.body
    result = await run()
    assert [u.unit_id for u in result.units] == ["sender", "public", "queue"]


@pytest.mark.parametrize(
    "args",
    [
        {"query": "where is the public API for queued message delivery"},
        {"query": "where is the send method for queued message delivery"},
        {"query": "verify queued message delivery"},
        {"query": "how does Sender.send() deliver a message"},
        {"query": "where are the tests for queued message delivery"},
        {"top_k": 3},
        {"path_prefix": "src/"},
        {"legs": "vector"},
        {"bodies": "none"},
        {"bodies": "paths"},
        {"query": "where is queued message delivery documented"},
        {"user_recent_dirs": ["src"]},
        {"exclude_unit_ids": ["other"]},
        {"bodies": "auto"},
    ],
)
async def test_preview_preserves_other_search_intents_and_the_page_boundary(page, args):
    _, run = page
    result = await run(**args)
    assert [u.unit_id for u in result.units[:3]] == ["sender", "public", "queue"]


async def test_preview_keeps_the_original_three_when_the_new_card_cannot_fit(page):
    units, run = page
    budget = (await run(top_k=3)).tokens_returned
    units[3].path = "src/" + "x" * 150 + ".py"
    result = await run(top_k=4, token_budget=budget)
    assert [u.unit_id for u in result.units] == ["sender", "public", "queue"]
    assert result.tokens_returned == budget


async def test_direct_return_can_free_the_last_slot_for_a_different_owner(page):
    units, run = page
    doc = "Open the requested record from the archive, using its stored key to look up the current version."
    units[0] = _function(
        "storage",
        f'''class Archive:
    def fetch(self, key):
        """{doc}"""
        return self.backend.lookup(key)
''',
    )
    units[1], units[2] = (
        units[2],
        _function(
            "access",
            f'''def fetch(path, key):
    """{doc}"""
    with Archive(path) as storage:
        return storage.fetch(key)
''',
        ),
    )
    units[3] = _function(
        "records", "class Record:\n    def decode(self):\n        return self.value\n"
    )
    result = await run(query="how does record decoding work", top_k=4)
    assert [u.unit_id for u in result.units] == ["storage", "queue", "records"]
    assert not result.preview_terms


@pytest.mark.parametrize("protected", ["reranked", "history", "votes", "definitions", "partial"])
async def test_preview_respects_protected_rankings(page, monkeypatch, protected):
    units, run = page

    async def rank(repo, org, ns, state, *args, **kwargs):
        if protected == "reranked":
            state.reranked = frozenset({"public"})
        elif protected == "history":
            state.history_units = [units[1]]
        elif protected == "votes":
            state.history_rows = [{"chunk_id": "public"}]
            state.history_stats = {"skipped": "", "prs": 1, "files": 1}
            state.use_history = True
        elif protected == "definitions":
            state.definition_rows = [{"chunk_id": "public"}]
        else:
            state.result.legs_timed_out = ["vector"]
        return units

    monkeypatch.setattr(pipeline, "_rank_units", rank)
    result = await run()
    if protected == "votes":
        assert result.route == "hybrid+history"
    assert [u.unit_id for u in result.units] == ["sender", "public", "queue"]
