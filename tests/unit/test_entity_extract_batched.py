"""The entity extractor sends the values of one namespace, user and session in one model
call, up to `entity_extract_call_rows` at a time, and sends a value in a call of its own
only when the batched answer leaves it out or gives it in another shape, or the provider
rejects the call for what it carries (400, 413, 422); any other failure fails the call's
rows, which are retried. CH-free: the reads, the write and the model are fakes."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from server.llm import customer
from server.memory import store as memory_repo
from server.memory.workers import entity_extractor as ee
from server.settings import settings
from tests.unit.supervisor_fake import Passes
from tests.unit.test_entity_scan_windowed import _patch, _Repo


def _row(
    i: int, namespace: str = "ns", user_id: str = "u", session_id: str = "-"
) -> dict[str, Any]:
    return {
        "org": "dev",
        "namespace": namespace,
        "agent": "a",
        "user_id": user_id,
        "session_id": session_id,
        "memory_key": f"k{i}",
        "memory_type": "semantic",
        "value": f"Alice runs service-{i} on the staging cluster.",
        "version": 1,
        "content_sha256": "",
        "redacted_at": None,
        "label_set_id": 0,
        "reach_removed": [],
    }


def _value(i: int) -> str:
    return str(_row(i)["value"])


class _Model:
    """A model that names `service-<i>` for each value; `answer` rewrites a batched reply,
    `alone` the reply to a value sent on its own."""

    def __init__(self, answer: Any = None, alone: Any = None) -> None:
        self.answer = answer or (lambda reply: json.dumps(reply))
        self.alone = alone or (lambda text: text)
        self.calls: list[list[str]] = []

    async def complete(self, system: str, user: str, **kw: Any) -> Any:
        if ee._BATCH_PROMPT in system:
            values = json.loads(user)
            self.calls.append(list(values.values()))
            reply = {i: [v.split()[2]] for i, v in values.items()}
            text = self.answer(reply)
        else:
            assert ee._EXTRACT_PROMPT in system
            self.calls.append([user])
            text = self.alone(json.dumps([user.split()[2]]))
        return type("Out", (), {"text": text})()


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {"rows": [], "applied": []}

    async def find(**kw: Any) -> list[dict[str, Any]]:
        return state["rows"][: kw["batch_size"]]

    async def apply(items: Any, **kw: Any) -> dict[str, int]:
        state["applied"].extend(dict(it) for it in items)
        return {"memory": len(items)}

    async def under_cap(pairs: Any) -> dict[Any, bool]:
        return dict.fromkeys(pairs, False)

    monkeypatch.setattr(memory_repo, "find_unentitied_memories", find)
    monkeypatch.setattr(memory_repo, "apply_entities_batch", apply)
    monkeypatch.setattr(ee, "namespaces_over_cap", under_cap)
    monkeypatch.setattr(ee, "emit_split_cost_events", lambda *a, **kw: None)
    monkeypatch.setattr(ee, "_heal_due", lambda: False)
    monkeypatch.setattr(ee, "_parse_fail_streaks", {})
    return state


def _postgres(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Postgres mode: the authority serves every row at the version read."""
    from server.core import pg
    from server.memory.store import pg_memory

    async def heads(keys: Any) -> dict[Any, Any]:
        return {k: {"version": 1, "redacted_at": None} for k in keys}

    monkeypatch.setattr(pg, "enabled", lambda: True)
    monkeypatch.setattr(pg_memory, "heads_by_keys", heads)


def _model(monkeypatch: pytest.MonkeyPatch, model: _Model) -> _Model:
    monkeypatch.setattr("server.llm.client.get_llm_client", lambda: model)
    return model


def _written(state: dict[str, Any]) -> dict[str, list[str]]:
    return {it["memory_key"]: it["entities"] for it in state["applied"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("postgres", [False, True])
async def test_45_values_make_3_calls(
    monkeypatch: pytest.MonkeyPatch, wired: dict[str, Any], postgres: bool
) -> None:
    if postgres:
        _postgres(monkeypatch)
    wired["rows"] = [_row(i) for i in range(45)]
    monkeypatch.setattr(settings, "entity_extract_pass_rows", 45)
    model = _model(monkeypatch, _Model())
    result = await ee.run_pass()
    assert [len(c) for c in model.calls] == [20, 20, 5]
    assert _written(wired) == {f"k{i}": [f"service-{i}"] for i in range(45)}
    assert result.fallback_calls == 0 and not result.failures


@pytest.mark.asyncio
async def test_a_pass_at_the_default_config_makes_full_calls(
    monkeypatch: pytest.MonkeyPatch, wired: dict[str, Any]
) -> None:
    wired["rows"] = [_row(i) for i in range(60)]
    model = _model(monkeypatch, _Model())
    await ee.run_pass(ee.EntityExtractorConfig())
    assert [len(c) for c in model.calls] == [20, 20]


@pytest.mark.asyncio
@pytest.mark.parametrize("postgres", [False, True])
async def test_a_backlog_pass_at_the_default_config_makes_full_calls(
    monkeypatch: pytest.MonkeyPatch, wired: dict[str, Any], postgres: bool
) -> None:
    """The queue deals a slice of three namespaces in runs of 20 keys: the first pass
    makes two full calls, not 40 values spread over three namespaces."""
    if postgres:
        _postgres(monkeypatch)
    slice_keys = [_row(i, f"ns{i // 30}") for i in range(90)]
    _patch(monkeypatch, _Repo(fresh=[], slices=[slice_keys]))

    async def rows(keys: list[dict[str, Any]], **kw: Any) -> list[dict[str, Any]]:
        return keys

    monkeypatch.setattr(memory_repo, "read_unentitied_rows", rows)
    model = _model(monkeypatch, _Model())
    await Passes("entity_extractor").run(lambda: ee.run_pass(ee.EntityExtractorConfig()))
    assert [len(c) for c in model.calls] == [20, 20]
    assert sorted(_written(wired)) == sorted(f"k{i}" for i in [*range(20), *range(30, 50)])


@pytest.mark.asyncio
@pytest.mark.parametrize("postgres", [False, True])
async def test_two_users_or_two_sessions_never_share_a_call(
    monkeypatch: pytest.MonkeyPatch, wired: dict[str, Any], postgres: bool
) -> None:
    """An answer is stored on its row and served to readers scoped to its user or session,
    so one call never carries a value those readers may not see."""
    if postgres:
        _postgres(monkeypatch)
    wired["rows"] = [
        _row(0, user_id="alice", session_id="s1"),
        _row(1, user_id="bob", session_id="s2"),
        _row(2, user_id="alice", session_id="s1"),
        _row(3, user_id="alice", session_id="s2"),
        _row(4, user_id="bob", session_id="s2"),
    ]
    model = _model(monkeypatch, _Model())
    await ee.run_pass()
    assert model.calls == [[_value(0), _value(2)], [_value(1), _value(4)], [_value(3)]]
    assert _written(wired) == {f"k{i}": [f"service-{i}"] for i in range(5)}


@pytest.mark.asyncio
async def test_an_answer_missing_two_ids_makes_2_more_calls(
    monkeypatch: pytest.MonkeyPatch, wired: dict[str, Any]
) -> None:
    wired["rows"] = [_row(i) for i in range(5)]

    def without_two(reply: dict[str, Any]) -> str:
        del reply["2"], reply["4"]
        return json.dumps(reply)

    model = _model(monkeypatch, _Model(without_two))
    result = await ee.run_pass()
    assert model.calls[1:] == [[_value(1)], [_value(3)]]
    assert _written(wired) == {f"k{i}": [f"service-{i}"] for i in range(5)}
    assert result.fallback_calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "malformed",
    [
        lambda reply: "Sure, here they are: " + json.dumps(reply)[:-3],  # cut short
        lambda reply: json.dumps(list(reply.values())),  # an array, not keyed by id
        lambda reply: json.dumps(dict.fromkeys(reply, "service")),  # a name, not a list
    ],
)
async def test_a_malformed_answer_falls_back_per_value(
    monkeypatch: pytest.MonkeyPatch, wired: dict[str, Any], malformed: Any
) -> None:
    wired["rows"] = [_row(i) for i in range(3)]
    model = _model(monkeypatch, _Model(malformed))
    result = await ee.run_pass()
    assert [len(c) for c in model.calls] == [3, 1, 1, 1]
    assert _written(wired) == {f"k{i}": [f"service-{i}"] for i in range(3)}
    assert result.fallback_calls == 3 and result.parse_failures == 0


@pytest.mark.asyncio
async def test_only_a_values_own_unparseable_reply_counts_toward_its_streak(
    monkeypatch: pytest.MonkeyPatch, wired: dict[str, Any]
) -> None:
    """The batched answer leaves out the second value and gives the third as a name; the
    calls of their own come back unparseable too. Each row's streak moves once."""
    wired["rows"] = [_row(i) for i in range(3)]

    def two_bad(reply: dict[str, Any]) -> str:
        return json.dumps({"1": reply["1"], "3": "service"})

    model = _model(monkeypatch, _Model(two_bad, alone=lambda text: "no idea"))
    result = await ee.run_pass()
    assert [len(c) for c in model.calls] == [3, 1, 1]
    assert result.parse_failures == 2 and result.fallback_calls == 2
    assert ee._parse_fail_streaks == {ee.identity_key(_row(1)): 1, ee.identity_key(_row(2)): 1}
    assert _written(wired) == {"k0": ["service-0"]}


@pytest.mark.asyncio
async def test_a_call_carries_one_namespaces_values(
    monkeypatch: pytest.MonkeyPatch, wired: dict[str, Any]
) -> None:
    wired["rows"] = [_row(0, "a"), _row(1, "b"), _row(2, "a"), _row(3, "b")]
    model = _model(monkeypatch, _Model())
    await ee.run_pass()
    assert model.calls == [[_value(0), _value(2)], [_value(1), _value(3)]]


def _status(code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://llm.example/v1/chat/completions")
    return httpx.HTTPStatusError("refused", request=request, response=httpx.Response(code))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        _status(503),
        httpx.ConnectTimeout("timed out"),
        _status(401),
        _status(403),
        _status(404),
        RuntimeError("no API key"),
    ],
    ids=["503", "timeout", "401", "403", "404", "no-key"],
)
async def test_a_call_that_fails_for_another_reason_is_not_sent_again_value_by_value(
    monkeypatch: pytest.MonkeyPatch, wired: dict[str, Any], failure: Exception
) -> None:
    """An outage or a misconfigured provider fails every value alike: the rows are retried
    on a later pass, not sent again one by one."""
    wired["rows"] = [_row(i) for i in range(3)]
    model = _Model()

    async def down(system: str, user: str, **kw: Any) -> Any:
        model.calls.append([user])
        raise failure

    monkeypatch.setattr(model, "complete", down)
    _model(monkeypatch, model)
    result = await ee.run_pass()
    assert len(model.calls) == 1 and len(result.failures) == 3
    assert wired["applied"] == [] and result.fallback_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [400, 413, 422])
async def test_a_rejected_call_fails_only_the_value_the_provider_rejects(
    monkeypatch: pytest.MonkeyPatch, wired: dict[str, Any], code: int
) -> None:
    wired["rows"] = [_row(i) for i in range(3)]
    model = _Model()
    answer = model.complete
    sent: list[str] = []

    async def filtered(system: str, user: str, **kw: Any) -> Any:
        sent.append(user)
        if "service-1 " in user:
            raise _status(code)
        return await answer(system, user, **kw)

    monkeypatch.setattr(model, "complete", filtered)
    _model(monkeypatch, model)
    result = await ee.run_pass()
    assert len(json.loads(sent[0])) == 3
    assert sent[1:] == [_value(i) for i in range(3)]
    assert _written(wired) == {"k0": ["service-0"], "k2": ["service-2"]}
    assert result.fallback_calls == 3 and len(result.failures) == 1
    assert result.failures[0].startswith("dev/ns/k1: HTTPStatusError")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        customer.ModelCallsDisabled("model calls are switched off for org 'dev'"),
        customer.SwitchUnread("the model-call switch could not be read"),
    ],
    ids=lambda e: type(e).__name__,
)
async def test_a_held_batched_call_leaves_its_rows_with_no_call_of_their_own(
    monkeypatch: pytest.MonkeyPatch, wired: dict[str, Any], error: Exception
) -> None:
    wired["rows"] = [_row(i) for i in range(3)]
    model = _Model()

    async def held(system: str, user: str, **kw: Any) -> Any:
        model.calls.append([user])
        raise error

    monkeypatch.setattr(model, "complete", held)
    _model(monkeypatch, model)
    result = await ee.run_pass()
    assert len(model.calls) == 1 and result.skipped_switched_off == 3
    assert result.failures == [] and result.fallback_calls == 0 and wired["applied"] == []


def test_the_batched_answer_reads_each_value_as_the_single_call_does() -> None:
    reply = '```json\n{"1": ["Alice", "alice", "Kafka"], "2": [], "3": ["x", 3]}\n```'
    assert ee._parse_batch(reply, 4) == [
        ee.Named(["alice", "kafka"], {}),
        ee.Named([], {}),
        None,
        None,
    ]
    assert ee._parse_batch("no object here", 2) == [None, None]
