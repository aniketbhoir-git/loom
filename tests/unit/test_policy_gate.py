"""Ordinary history policies: modes, backend-error read/write posture,
exemptions, the ledger row and the 403 shape."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel

from server.identity.app import history_policy as P
from server.identity.app import policy_gate as G
from server.identity.store import policy as policy_repo
from server.operations.base import Operation, Role


class _In(BaseModel):
    org: str = "acme"
    namespace: str = "team"


async def _noop(i: BaseModel) -> BaseModel:  # pragma: no cover
    return i


WRITE_OP = Operation(
    name="memory.set",
    input_model=_In,
    output_model=_In,
    handler=_noop,
    idempotent=False,
    required_role=Role.WRITER,
)
READ_OP = Operation(
    name="memory.get",
    input_model=_In,
    output_model=_In,
    handler=_noop,
    idempotent=True,
    required_role=Role.VIEWER,
)
POLICY_OP = Operation(
    name="policy.set",
    input_model=_In,
    output_model=_In,
    handler=_noop,
    idempotent=True,
    required_role=Role.ADMIN,
)

IDENTITY = {"org": "acme", "namespace": "team", "agent": "bot", "user_id": "u", "session_id": "s"}


class FakeCH:
    def __init__(self, n: int | None = 0, fail: bool = False):
        self.n, self.fail, self.calls = n, fail, 0

    async def query_all(self, sql: str, params: dict[str, Any] | None = None):
        self.calls += 1
        if self.fail:
            raise RuntimeError("clickhouse unreachable")
        return [{"protected_history": 0, "n": self.n}]


@pytest.fixture
def rules(monkeypatch):
    """One `require formerly memory.get within 1h` rule on memory.*; ledger captured."""
    rows: list[dict[str, Any]] = []

    async def fake_list(org: str, ns: str, *, include_disabled: bool = True, ch: Any = None):
        return [
            {
                "policy_id": "read-before-write",
                "effect": "require",
                "actions": ["memory.set"],
                "condition": '{"op":"formerly","within":"1h","operation":["memory.get"]}',
                "description": "",
                "enabled": True,
            }
        ]

    async def fake_insert(row: dict[str, Any], *, ch: Any = None) -> None:
        rows.append(row)

    monkeypatch.setattr(policy_repo, "list_rules", fake_list)
    monkeypatch.setattr(policy_repo, "insert_decision", fake_insert)
    P.invalidate()
    yield rows
    P.invalidate()


def _mode(monkeypatch, mode: str) -> None:
    from server.settings import settings

    monkeypatch.setattr(settings, "policy_mode", mode)


@pytest.mark.asyncio
async def test_off_touches_nothing(monkeypatch, rules):
    _mode(monkeypatch, "off")
    ch = FakeCH(n=0)
    assert await G.gate(WRITE_OP, IDENTITY, {}, ch=ch) is None
    assert ch.calls == 0 and rules == []


@pytest.mark.asyncio
async def test_shadow_records_the_would_be_denial_and_never_blocks(monkeypatch, rules):
    _mode(monkeypatch, "shadow")
    d = await G.gate(WRITE_OP, IDENTITY, {"memory_key": "k"}, request_id="req-1", ch=FakeCH(n=0))
    assert d is not None and d.decision == "deny"
    await _drain()
    assert len(rules) == 1
    row = rows = rules[0]
    assert row["mode"] == "shadow" and row["decision"] == "deny" and row["enforced"] is False
    assert row["determining_rules"] == ["read-before-write"] and row["request_id"] == "req-1"
    assert row["operation"] == "memory.set" and row["agent"] == "bot"
    assert rows["errors"] == []


@pytest.mark.asyncio
async def test_enforce_raises_a_structured_403(monkeypatch, rules):
    _mode(monkeypatch, "enforce")
    with pytest.raises(G.PolicyForbiddenError) as ei:
        await G.gate(WRITE_OP, IDENTITY, {"memory_key": "k"}, ch=FakeCH(n=0))
    detail = ei.value.to_detail()
    assert ei.value.status_code == 403 and detail["code"] == "POLICY_FORBIDDEN"
    assert detail["decision"] == "deny" and detail["determining_rules"] == ["read-before-write"]
    assert detail["errors"] == []  # denied BY POLICY, not by a broken check
    assert detail["rules"][0]["leaves"][0]["value"] == 0
    await _drain()
    assert rules[0]["enforced"] is True


@pytest.mark.asyncio
async def test_enforce_allows_when_the_history_holds(monkeypatch, rules):
    _mode(monkeypatch, "enforce")
    d = await G.gate(WRITE_OP, IDENTITY, {"memory_key": "k"}, ch=FakeCH(n=2))
    assert d is not None and d.decision == "allow"
    await _drain()
    assert rules[0]["decision"] == "allow" and rules[0]["enforced"] is False


@pytest.mark.asyncio
async def test_enforce_fails_closed_for_writes_when_history_cannot_be_read(monkeypatch, rules):
    _mode(monkeypatch, "enforce")
    with pytest.raises(G.PolicyForbiddenError) as ei:
        await G.gate(WRITE_OP, IDENTITY, {}, ch=FakeCH(fail=True))
    detail = ei.value.to_detail()
    assert detail["determining_rules"] == []  # nobody denied it —
    assert detail["errors"] == ["formerly: RuntimeError"]  # — the check broke,
    assert "unreachable" not in str(detail)  # and the store's own text stays in the log
    assert "fail closed" in ei.value.message


@pytest.mark.asyncio
async def test_a_gate_that_cannot_read_its_rules_names_the_error_kind_only(monkeypatch, rules):
    async def broken(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("SELECT * FROM loom.policies WHERE secret = 1")

    monkeypatch.setattr(policy_repo, "list_rules", broken)
    P.invalidate()
    _mode(monkeypatch, "enforce")
    try:
        with pytest.raises(G.PolicyForbiddenError) as ei:
            await G.gate(WRITE_OP, IDENTITY, {}, ch=FakeCH(n=2))
    finally:
        await G.drain()
        P.invalidate()
    detail = ei.value.to_detail()
    assert detail["errors"] == ["policy gate: RuntimeError"]
    assert "secret" not in str(detail)


@pytest.mark.asyncio
async def test_enforce_fails_open_for_reads_but_reports_unless_asked_as_a_write(monkeypatch):
    from server.identity.store import policy as repo

    async def fake_list(org: str, ns: str, *, include_disabled: bool = True, ch: Any = None):
        return [
            {
                "policy_id": "r",
                "effect": "require",
                "actions": ["memory.get"],
                "condition": '{"op":"formerly","within":"1h","operation":["memory.search"]}',
                "description": "",
                "enabled": True,
            }
        ]

    recorded: list[dict[str, Any]] = []

    async def fake_insert(row: dict[str, Any], *, ch: Any = None) -> None:
        recorded.append(row)

    monkeypatch.setattr(repo, "list_rules", fake_list)
    monkeypatch.setattr(repo, "insert_decision", fake_insert)
    P.invalidate()
    _mode(monkeypatch, "enforce")
    d = await G.gate(READ_OP, IDENTITY, {}, ch=FakeCH(fail=True))
    assert d is not None and d.decision == "allow" and d.errors
    # A write a handler makes on the call's behalf is judged as one, whatever the op's role.
    with pytest.raises(G.PolicyForbiddenError) as ei:
        await G.gate(READ_OP, IDENTITY, {}, ch=FakeCH(fail=True), as_write=True)
    assert "writes fail closed" in ei.value.message
    await _drain()
    assert [row["enforced"] for row in recorded] == [False, True]
    assert all(row["errors"] for row in recorded)
    P.invalidate()


@pytest.mark.asyncio
async def test_policy_ops_and_incomplete_identity_are_exempt(monkeypatch, rules):
    _mode(monkeypatch, "enforce")
    ch = FakeCH(n=0)
    assert await G.gate(POLICY_OP, IDENTITY, {}, ch=ch) is None
    assert await G.gate(WRITE_OP, {"org": "-", "namespace": "-"}, {}, ch=ch) is None
    assert await G.gate(WRITE_OP, {"org": "acme", "namespace": "-"}, {}, ch=ch) is None
    assert ch.calls == 0


@pytest.mark.asyncio
async def test_no_applicable_rule_means_no_query_and_no_ledger_row(monkeypatch, rules):
    _mode(monkeypatch, "enforce")
    ch = FakeCH(n=0)
    assert await G.gate(READ_OP, IDENTITY, {}, ch=ch) is None  # rule is on memory.set only
    assert ch.calls == 0
    await _drain()
    assert rules == []


@pytest.mark.asyncio
async def test_a_pending_ledger_write_survives_garbage_collection(monkeypatch, rules):
    """The loop keeps only weak references to tasks: an insert suspended on
    I/O that nothing else references is collected unless the gate holds it."""
    import asyncio
    import gc
    import weakref

    async def slow_insert(row: dict[str, Any], *, ch: Any = None) -> None:
        # a future no one outside the task references, like a socket wait
        await asyncio.get_running_loop().create_future()

    monkeypatch.setattr(policy_repo, "insert_decision", slow_insert)
    _mode(monkeypatch, "shadow")
    before = asyncio.all_tasks()
    await G.gate(WRITE_OP, IDENTITY, {"memory_key": "k"}, ch=FakeCH(n=0))
    [task] = asyncio.all_tasks() - before
    await asyncio.sleep(0)  # the write starts and suspends
    ref = weakref.ref(task)
    del task, before
    gc.collect()
    alive = ref()
    assert alive is not None and not alive.done()
    alive.cancel()
    await asyncio.gather(alive, return_exceptions=True)
    await asyncio.sleep(0)  # the done-callback runs
    assert alive not in G._LEDGER_TASKS


class _Trace:
    """A trace that keeps the agent, user and session each leaf's statement is bound to,
    and the list of recorded labels a breadth leaf reads the marked calls under."""

    def __init__(self) -> None:
        self.bound: list[dict[str, Any]] = []

    async def query_all(self, sql: str, params: dict[str, Any] | None = None):
        kept = {*_PINS.values(), "p_recorded"}
        self.bound.append({k: v for k, v in (params or {}).items() if k in kept})
        return [{"protected_history": 0, "n": 0}]


_PINS = {"agent": "p_agent", "user": "p_user", "session": "p_session"}
_FIELDS = {"agent": "agent", "user": "user_id", "session": "session_id"}


@pytest.mark.asyncio
@pytest.mark.parametrize("sent", ["", None, "bot"], ids=["empty", "absent", "named"])
@pytest.mark.parametrize("key", list(_PINS))
async def test_a_dry_run_reads_the_agent_user_and_session_the_gate_reads(
    monkeypatch, rules, key, sent
):
    """`policy.check` binds a leaf over the event trace to the label it is sent as the gate
    binds it for a call recorded under that label: an empty one as it is, and `-` for one
    that is absent."""
    from types import SimpleNamespace

    from server.core import ch as ch_core
    from server.identity.api.models_policy import PolicyCheckInput
    from server.identity.app.history_policy_ops import handle_policy_check
    from server.observability import events

    leaf = {"op": "formerly", "within": "1h", "operation": ["memory.get"], "key": key}

    async def keyed(org: str, ns: str, *, include_disabled: bool = True, ch: Any = None):
        return [
            {
                "policy_id": "read-before-write",
                "effect": "require",
                "actions": ["memory.set"],
                "condition": json.dumps(leaf),
                "description": "",
                "enabled": True,
            }
        ]

    async def flush_now() -> None:
        return None

    monkeypatch.setattr(policy_repo, "list_rules", keyed)
    _mode(monkeypatch, "shadow")
    labels = {} if sent is None else {_FIELDS[key]: sent}
    judged, dry = _Trace(), _Trace()
    await G.gate(WRITE_OP, {"org": "acme", "namespace": "team", **labels}, {}, ch=judged)
    await _drain()

    monkeypatch.setattr(ch_core, "get_client", lambda: dry)
    monkeypatch.setattr(events, "get_emitter", lambda: SimpleNamespace(flush_now=flush_now))
    await handle_policy_check(
        PolicyCheckInput(org="acme", namespace="team", operation="memory.set", **labels)
    )
    expected = "-" if sent is None else sent
    assert [b[_PINS[key]] for b in judged.bound] == [expected]
    assert [b[_PINS[key]] for b in dry.bound] == [expected]
    assert dry.bound == judged.bound


@pytest.mark.asyncio
@pytest.mark.parametrize("sent", ["", "bot"], ids=["empty", "named"])
@pytest.mark.parametrize("key", list(_PINS))
async def test_a_dry_run_binds_a_breadth_leaf_to_the_label_the_transports_gate_binds(
    monkeypatch, rules, key, sent
):
    """A `breadth_within` leaf keyed by agent, user or session counts the exposure rows,
    which hold an empty user or session as `-`: `policy.check` sent an empty label binds
    the leaf to `-`, as the transports' gate does for a search that sends it empty, and
    reads the marked calls recorded under the empty label and under `-`. Sent a named
    label, both bind the leaf to it and read the marked calls recorded under it alone."""
    from types import SimpleNamespace

    from server.core import ch as ch_core
    from server.identity.api.models_policy import PolicyCheckInput
    from server.identity.app.history_policy_ops import handle_policy_check
    from server.observability import events
    from server.operations.registry import OPERATIONS_BY_NAME
    from server.transport import gates

    leaf = {"op": "breadth_within", "within": "1h", "cmp": "gte", "value": 1, "key": key}

    async def keyed(org: str, ns: str, *, include_disabled: bool = True, ch: Any = None):
        return [
            {
                "policy_id": "few-keys-shown",
                "effect": "forbid",
                "actions": ["memory.search"],
                "condition": json.dumps(leaf),
                "description": "",
                "enabled": True,
            }
        ]

    async def flush_now() -> None:
        return None

    monkeypatch.setattr(policy_repo, "list_rules", keyed)
    _mode(monkeypatch, "shadow")
    trace = _Trace()
    monkeypatch.setattr(ch_core, "get_client", lambda: trace)
    monkeypatch.setattr(events, "get_emitter", lambda: SimpleNamespace(flush_now=flush_now))
    search = OPERATIONS_BY_NAME["memory.search"]
    labels = {_FIELDS[key]: sent}
    target = gates.Target(
        org="acme", namespace="team", named_namespace="team", register_namespace="team"
    )
    await gates.policy(
        search,
        target,
        search.input_model.model_construct(**labels),
        {"org": "acme", "namespace": "team", **labels},
        request_id="r",
    )
    await _drain()
    await handle_policy_check(
        PolicyCheckInput(org="acme", namespace="team", operation="memory.search", **labels)
    )
    judged, dry = trace.bound
    recorded = ["", "-"] if sent == "" else [sent]
    assert judged == {_PINS[key]: sent or "-", "p_recorded": recorded}
    assert dry == judged


@pytest.mark.asyncio
@pytest.mark.parametrize("sent", [{}, {"session_id": "s1"}], ids=["names none", "names one"])
async def test_a_session_rule_counts_the_declared_session(monkeypatch, rules, sent):
    """Fails when a leaf keyed by session counts, for a call that names no session, under
    another label than the conversation its client declared, which the call's ledger row
    is filed under; or when the declared one replaces the session a call names."""
    from types import SimpleNamespace

    from server.core import ch as ch_core
    from server.observability import events, invocation
    from server.operations.registry import OPERATIONS_BY_NAME
    from server.transport import gates
    from server.transport._common import ledger_identity

    leaf = {
        "op": "count_within",
        "within": "1h",
        "operation": ["memory.search"],
        "cmp": "gte",
        "value": 1,
        "key": "session",
    }

    async def keyed(org: str, ns: str, *, include_disabled: bool = True, ch: Any = None):
        return [
            {
                "policy_id": "few-searches",
                "effect": "forbid",
                "actions": ["memory.search"],
                "condition": json.dumps(leaf),
                "description": "",
                "enabled": True,
            }
        ]

    async def flush_now() -> None:
        return None

    monkeypatch.setattr(policy_repo, "list_rules", keyed)
    _mode(monkeypatch, "shadow")
    trace = _Trace()
    monkeypatch.setattr(ch_core, "get_client", lambda: trace)
    monkeypatch.setattr(events, "get_emitter", lambda: SimpleNamespace(flush_now=flush_now))
    search = OPERATIONS_BY_NAME["memory.search"]
    target = gates.Target(
        org="acme", namespace="team", named_namespace="team", register_namespace="team"
    )
    body = {"org": "acme", "namespace": "team", **sent}
    with invocation.bind({"conversation_id": "conv-7"}):
        payload = search.input_model.model_construct(**sent)
        await gates.policy(search, target, payload, body, request_id="r")
        filed = ledger_identity("memory.search", body)["session_id"]
    await _drain()
    assert [b["p_session"] for b in trace.bound] == [filed] == [sent.get("session_id", "conv-7")]


def test_write_shaped_is_role_based():
    assert G.is_write_shaped(WRITE_OP) and G.is_write_shaped(POLICY_OP)
    assert not G.is_write_shaped(READ_OP)


async def _drain() -> None:
    """Let the fire-and-forget ledger task run."""
    import asyncio

    await asyncio.sleep(0)
    await asyncio.sleep(0)


@pytest.mark.parametrize("mode", ["off", "shadow", "enforce"])
def test_health_says_the_policy_mode(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """The dashboard lists Policies only while the deployment checks rules: it reads the
    mode from `GET /v1/health`, which every signed-in page already asks for."""
    from server.settings import settings
    from tests.unit._health_client import health_client

    monkeypatch.setattr(settings, "policy_mode", mode)
    assert health_client(monkeypatch).get("/v1/health").json()["policy_mode"] == mode
