"""A call addressed by a row's id writes one `namespace.restricted_access` audit row for
the restricted namespace that holds the row, once its handler's check has admitted the
caller there: the row a call by key naming that namespace writes, under the op's own name.
An op that names a namespace the role gate does not check writes it for the namespace its
handler's check admitted the caller on, and `blacklist.sweep` with a namespace's pattern
for the pattern's namespace where the call names another. One call leaves one row for
each of these namespaces, never two for one.

Probe ops with the real ops' input models run behind the real router and MCP dispatch
(`tests.unit.nesting_transports`) with the real role gate and `gates.admitted`, and their
handlers call the real `namespace_for_id`, `authz.row_in_scope` and
`repo_scope.readable_repository`; `memory.get_by_id`, `memory.verify`,
`memory.apply_everywhere`, `audit.list`, `extraction_policy.get` and `blacklist.sweep` run
there with their own handlers over stand-in stores, `namespace.register` with its own as
far as its admin check, and the three code reads with their own handlers as far as the
read check. The token names `n`, `sealed` and `home` of org `o`; `n`, `sealed` and `vault`
are restricted. The classification snapshot is empty before every call and filled by the
call's own check from a stand-in client."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
from collections.abc import AsyncIterator, Sequence
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import BaseModel

import server.auth.bearer as bearer_mod
import server.code.app.member_writes as member_writes
import server.core.ch as ch
import server.identity.app.namespace_classification as nc
import server.memory.store as memory_repo
from server.auth import authz
from server.auth.jwt import AuthInfo
from server.code.app import draft_doc, repo_scope
from server.core import request_work
from server.core.errors import ValidationError, register_exception_handler
from server.identity.app import namespace as namespace_app
from server.identity.app import policy_gate
from server.identity.app.restricted_access import EVENT_TYPE
from server.identity.domain import policy_rules
from server.identity.domain.read_scope import row_in_read_scope
from server.insights.app import mentor
from server.insights.store import audit as audit_repo
from server.memory.api.models_crud import MemoryApplyEverywhereInput, MemoryVerifyInput
from server.memory.app import apply_everywhere, extraction_policy
from server.memory.app import blacklist as blacklist_app
from server.memory.app.blacklist_sweep import SweepResult
from server.memory.app.id_namespace import namespace_for_id
from server.memory.domain.trust import actor_for
from server.memory.store import past_time as past_time_store
from server.memory.store.rows import MemoryRow
from server.operations import registry
from server.operations.base import Operation, Role
from server.operations.registry import OPERATIONS_BY_NAME
from server.settings import settings
from server.transport import gates
from server.transport import mcp as mcp_mod
from tests.unit.nesting_transports import Transports, probe, tool, wire
from tests.unit.test_ledger_row_handler_namespace import (
    _MID,
    _UNHELD,
    _a_key_dropped_at_a_past_time,
    _a_key_first_written_after_the_time_asked,
    _a_key_outside_the_read_scope_at_a_past_time,
    _a_row_past_its_retention,
    _another_users_row,
    _held_row,
)

# `wire` serves with the role gate and `gates.admitted` stubbed; these cases put both back.
_AUTHORIZE_OP = member_writes.authorize_op
_ADMITTED = gates.admitted

MemoryUpdateByIdInput = OPERATIONS_BY_NAME["memory.update_by_id"].input_model
MemoryRedactInput = OPERATIONS_BY_NAME["memory.redact"].input_model
_GET_BY_ID = OPERATIONS_BY_NAME["memory.get_by_id"]
# Without the op's own audit row, which is written to a store.
_VERIFY = dataclasses.replace(OPERATIONS_BY_NAME["memory.verify"], audit=False)
_APPLY = OPERATIONS_BY_NAME["memory.apply_everywhere"]
_AUDIT_LIST = OPERATIONS_BY_NAME["audit.list"]
_DRAFT_DOC = dataclasses.replace(OPERATIONS_BY_NAME["code.draft_doc"], audit=False)
_GET_RULES = OPERATIONS_BY_NAME["extraction_policy.get"]
_REGISTER = dataclasses.replace(OPERATIONS_BY_NAME["namespace.register"], audit=False)
_SWEEP = dataclasses.replace(OPERATIONS_BY_NAME["blacklist.sweep"], audit=False)

# `_MID` is held by `n`, which is restricted; no namespace holds `_UNHELD`.
_PLAIN = "44444444-4444-4444-4444-444444444444"  # held by `home`, which is not restricted
_VAULTED = "55555555-5555-5555-5555-555555555555"  # held by `vault`, which the token does not name
_HOLDERS = {_MID: ["n"], _PLAIN: ["home"], _VAULTED: ["vault"]}
_RESTRICTED = ("n", "sealed", "vault")

_BY_KEY = {"org": "o", "namespace": "n"}
_UPDATE = {"org": "o", "memory_id": _MID, "value": "v"}
_REDACT = {"org": "o", "memory_id": _MID, "version": 3, "reason": "r"}
_BY_ID = {"org": "o", "memory_id": _MID}
_REPOSITORY = {"org": "o", "repo": "acme/app"}
_FILE = {**_REPOSITORY, "path": "a.py"}
_CODE_READS = {
    "code.why": {**_FILE, "start_line": 1, "end_line": 2},
    "code.catch_up": _FILE,
    "code.draft_targets": _FILE,
}


class _Named(BaseModel):
    org: str = ""
    namespace: str
    agent: str = "-"


class _Out(BaseModel):
    found: bool = True


class _Classification:
    """A ClickHouse client that answers the classification read alone: `_RESTRICTED` are
    the restricted namespaces of every org. Any other read fails, as with no client."""

    _client = object()

    async def query_all(
        self, sql: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        if "FROM loom.namespaces" not in sql:
            raise RuntimeError("the stand-in holds the namespace classification alone")
        return [{"namespace": ns, "restricted": True, "closed": False} for ns in _RESTRICTED]


def _token(*, person: bool = False, role: Role = Role.VIEWER) -> AuthInfo:
    return AuthInfo(
        subject="alice",
        org="o",
        namespaces=("n", "sealed", "home"),
        roles=(role,),
        is_service_account=not person,
        token_id="tok-alice",
    )


@dataclasses.dataclass
class _Env:
    wired: Transports
    audit: list[dict[str, Any]]  # each restricted-access row: org, namespace, actor and subject
    held: MemoryRow  # the head `memory.get_by_id` reads under `_MID`
    by_key: Operation  # the gate checks the caller's role on the namespace the call names
    by_id: Operation  # `namespace_for_id` finds the namespace that holds the id
    in_scope: Operation  # `row_in_scope` admits the caller on the namespace that holds the id
    skips: Operation  # as `by_id`, on an op that skips the gate's namespace check
    fails: Operation  # raises after `namespace_for_id`
    applies: Operation  # as `by_id`, and the gate checks the namespace the body names
    code: dict[str, Operation]  # the three code reads: the check alone, or the own handler


def _sign_in(env: _Env, monkeypatch: pytest.MonkeyPatch, token: AuthInfo) -> None:
    """Every later call carries `token`."""
    env.wired.auth = token
    monkeypatch.setattr(bearer_mod, "authenticate_token", AsyncMock(return_value=token))
    monkeypatch.setattr(mcp_mod, "_verify_bearer", AsyncMock(return_value=token))


def _stores(monkeypatch: pytest.MonkeyPatch, head: Any) -> None:
    """The stand-in stores: which namespace holds an id, the head `memory.get_by_id`
    reads inside the caller's read scope, a key no row is under, an empty audit page,
    no extraction rules, a directory that holds the restricted `n`, and a repository
    whose trunk is `n`. The step of a register that follows its admin check ends the
    call 422."""

    async def _holders(_org: str, memory_id: str, **_: Any) -> list[str]:
        return _HOLDERS.get(memory_id, [])

    async def _nothing(*_a: Any, **_k: Any) -> None:
        return None

    async def _no_rows(*_a: Any, **_k: Any) -> list[Any]:
        return []

    async def _directory_row(_org: str, namespace: str, **_: Any) -> dict[str, Any] | None:
        held = {"namespace": "n", "classification": "restricted", "tags": [], "owner_email": ""}
        return held if namespace == "n" else None

    @contextlib.asynccontextmanager
    async def _claimed(*_a: Any, **_k: Any) -> AsyncIterator[None]:
        yield

    async def _ends_the_call(*_a: Any, **_k: Any) -> None:
        raise ValidationError("the stand-in ends the call here")

    monkeypatch.setattr(extraction_policy.repo, "get", _nothing)
    monkeypatch.setattr(namespace_app, "get_client", lambda: SimpleNamespace())
    monkeypatch.setattr(namespace_app, "account_change", _claimed)
    monkeypatch.setattr(namespace_app.namespaces_repo, "fetch_row", _directory_row)
    monkeypatch.setattr(namespace_app, "_refuse_foreign_inboxes", _ends_the_call)
    monkeypatch.setattr(memory_repo, "namespaces_of_id", _holders)
    monkeypatch.setattr(memory_repo, "get_by_id", head)
    monkeypatch.setattr(memory_repo, "get_by_key", _nothing)
    monkeypatch.setattr(past_time_store, "namespaces_of_id", _no_rows)
    monkeypatch.setattr(apply_everywhere, "live_rows_for_key", _no_rows)
    monkeypatch.setattr(apply_everywhere, "get_client", lambda: object())
    monkeypatch.setattr(audit_repo, "list_page", _no_rows)
    trunk = repo_scope.Repository("r1", "acme/app", "n")
    monkeypatch.setattr(repo_scope, "namespace_repo_tag", lambda _org, _namespace: "")
    monkeypatch.setattr(repo_scope, "resolve_repository", lambda _org, _ref: trunk)
    monkeypatch.setattr(repo_scope, "repo_for_namespace", lambda _org, _namespace: object())


def _access_checks(monkeypatch: pytest.MonkeyPatch, audit: list[dict[str, Any]]) -> None:
    """The role gate and `gates.admitted` as in service. The classification is read from
    `_Classification`, the caller holds a direct grant wherever one is read, no claim is
    capped and no code namespace is readable by its org; each restricted-access row is
    kept in `audit` and waited for."""

    async def _direct_grant(_org: str, _namespace: str, _subject: str) -> Role:
        return Role.ADMIN

    async def _no(*_a: Any, **_k: Any) -> bool:
        return False

    async def _none(*_a: Any, **_k: Any) -> None:
        return None

    async def _emit(event_type: str, **kw: Any) -> str:
        if event_type == EVENT_TYPE:
            audit.append(
                {"org": kw["org"], "namespace": kw["namespace"], "actor": kw["actor"]}
                | kw["subject"]
            )
        return "hash"

    monkeypatch.setattr(member_writes, "authorize_op", _AUTHORIZE_OP)
    monkeypatch.setattr(gates, "admitted", _ADMITTED)
    monkeypatch.setattr("server.identity.app.namespace_autoregister.maybe_autoregister", _none)
    monkeypatch.setattr(nc, "_cache", {})
    monkeypatch.setattr(nc, "_closed", {})
    monkeypatch.setattr(ch, "get_client", lambda: _Classification())
    monkeypatch.setattr(authz, "grant_role_for", _direct_grant)
    monkeypatch.setattr(authz, "is_org_readable_code_namespace", _no)
    monkeypatch.setattr(authz, "claim_cap", _none)
    monkeypatch.setattr("server.observability.audit.emit", _emit)
    monkeypatch.setattr(settings, "restricted_audit_inline", True)
    monkeypatch.setattr(mentor, "call_hint", lambda *_a, **_k: None)


def _serve(
    monkeypatch: pytest.MonkeyPatch,
    *,
    own_code_reads: bool = False,
    rows: list[Any] | None = None,
    also: Sequence[Operation] = (),
) -> _Env:
    """The transports around the probe ops and the ops run with their own handlers. The
    three code reads run the read check alone, or with `own_code_reads` their own
    handlers. With `rows`, each ledger row a call leaves is appended to it; `also` are
    served beside them."""
    audit: list[dict[str, Any]] = []

    async def _found(inp: Any) -> _Out:
        found = await namespace_for_id(inp.org, inp.memory_id, Role.VIEWER, strong=True)
        return _Out(found=found is not None)

    async def _reached(inp: Any) -> _Out:
        (holder,) = _HOLDERS[inp.memory_id]
        return _Out(found=await authz.row_in_scope(inp.org, holder, Role.VIEWER, files_row=True))

    async def _fail(inp: Any) -> _Out:
        await _found(inp)
        raise RuntimeError("the handler failed")

    async def _served(_inp: Any) -> _Out:
        return _Out()

    async def _repository_read(inp: Any) -> _Out:
        # The check of `code.why` and `code.catch_up`, which reads the trunk of the
        # repository the call names.
        _org, readable = await repo_scope.requested_repository(inp)
        return _Out(found=readable is not None)

    async def _trunk_read(inp: Any) -> _Out:
        # The check of `code.draft_targets`.
        readable = await repo_scope.readable_repository(
            inp.org, repo=inp.repo, namespace="", files_row=True
        )
        return _Out(found=readable is not None)

    async def _head(memory_id: str, *, scope: Any, **_: Any) -> MemoryRow | None:
        row = served.held
        inside = memory_id == _MID and row_in_read_scope(scope, row.user_id, row.session_id)
        return row if inside else None

    def by_row(name: str, model: type[BaseModel], handler: Any, **flags: Any) -> Operation:
        return dataclasses.replace(probe(name, model, _Out, handler), row_scoped=True, **flags)

    ops = {
        "by_key": probe("test.get", _Named, _Out, _served),
        "by_id": by_row("test.update_by_id", MemoryUpdateByIdInput, _found),
        "in_scope": by_row("test.redact", MemoryRedactInput, _reached),
        "skips": by_row("test.verify", MemoryVerifyInput, _found, skip_namespace_authz=True),
        "fails": by_row("test.update_by_id_fails", MemoryUpdateByIdInput, _fail),
        "applies": by_row("test.apply_everywhere", MemoryApplyEverywhereInput, _found),
    }
    code = {
        name: OPERATIONS_BY_NAME[name]
        if own_code_reads
        else dataclasses.replace(
            OPERATIONS_BY_NAME[name],
            handler=_trunk_read if name == "code.draft_targets" else _repository_read,
            output_model=_Out,
        )
        for name in _CODE_READS
    }
    _stores(monkeypatch, _head)
    served_ops = [
        *ops.values(),
        *code.values(),
        _GET_BY_ID,
        _VERIFY,
        _APPLY,
        _AUDIT_LIST,
        _DRAFT_DOC,
        _GET_RULES,
        _REGISTER,
        _SWEEP,
        *also,
    ]
    wired = wire(monkeypatch, served_ops, rows)
    _access_checks(monkeypatch, audit)
    register_exception_handler(wired.app)
    for op in ops.values():
        monkeypatch.setitem(registry.OPERATIONS_BY_NAME, op.name, op)
    served = _Env(wired=wired, audit=audit, held=_held_row(), code=code, **ops)
    _sign_in(served, monkeypatch, _token())
    return served


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> _Env:
    return _serve(monkeypatch)


@pytest.fixture
def own_code_reads(monkeypatch: pytest.MonkeyPatch) -> _Env:
    """As `env`, with `code.why`, `code.catch_up` and `code.draft_targets` served by their
    own handlers. The stand-in client answers none of their reads after the read check."""
    return _serve(monkeypatch, own_code_reads=True)


def _send(env: _Env, op: Operation, body: dict[str, Any], transport: str, key: str = "") -> Any:
    """`body` sent to `op` over `transport`, with no classification snapshot kept from an
    earlier call, and served: its answer."""
    nc._cache.clear()
    if transport == "http":
        response = env.wired.post(op, body, key)
        assert response.status_code == 200, response.text
        return response.json()
    answer = env.wired.call(op, body, key)
    assert answer["isError"] is False, answer
    return answer


def _left(
    env: _Env, op: Operation, body: dict[str, Any], transport: str, key: str = ""
) -> list[dict[str, Any]]:
    """The restricted-access rows the served call left."""
    before = len(env.audit)
    _send(env, op, body, transport, key)
    return env.audit[before:]


def _by_key_row(env: _Env, transport: str) -> dict[str, Any]:
    """The one row a call by key naming `n`, which the gate checks, leaves."""
    (row,) = _left(env, env.by_key, _BY_KEY, transport)
    assert (row["org"], row["namespace"], row["op"]) == ("o", "n", env.by_key.name)
    assert (row["transport"], row["token_id"]) == (transport, "tok-alice")
    return row


def _is_the_row_of(env: _Env, rows: list[dict[str, Any]], op: Operation, transport: str) -> None:
    """`rows` is one row: the row of a call by key naming `n`, under the name of `op`."""
    (row,) = rows
    assert row == {**_by_key_row(env, transport), "op": op.name}


_PROBES = [("by_id", _UPDATE), ("in_scope", _REDACT), ("skips", _BY_ID)]


def _calls_by_id(env: _Env) -> list[tuple[Operation, dict[str, Any]]]:
    """Each kind of call addressed by the id `n` holds: a lookup of the id's namespace, a
    check on the row's namespace, the lookup on an op that skips the gate's namespace
    check, and `memory.get_by_id` itself."""
    return [*((getattr(env, name), body) for name, body in _PROBES), (_GET_BY_ID, _BY_ID)]


@pytest.mark.parametrize("transport", ["http", "mcp"])
@pytest.mark.parametrize("person", [False, True])
def test_a_call_by_id_leaves_the_row_a_call_by_key_leaves(
    env: _Env, monkeypatch: pytest.MonkeyPatch, person: bool, transport: str
) -> None:
    """Fails when a call addressed by a row's id, whose handler's check admitted the caller
    on the restricted namespace that holds the row, leaves another number of
    `namespace.restricted_access` rows than one, or a row whose org, namespace, actor,
    token id, roles or transport differ from those of the row a call by key naming that
    namespace leaves, or whose op is not the op's own name; with a service account's
    token and with a person's."""
    _sign_in(env, monkeypatch, _token(person=person))
    expected = _by_key_row(env, transport)
    assert expected["actor"] == actor_for("alice", is_service_account=not person)
    assert expected["roles"] == ["viewer"]
    for op, body in _calls_by_id(env):
        rows = _left(env, op, body, transport)
        assert rows == [{**expected, "op": op.name}], op.name


@pytest.mark.parametrize("transport", ["http", "mcp"])
def test_a_call_by_id_that_fails_after_its_check_leaves_the_row(env: _Env, transport: str) -> None:
    """Fails when a call by id whose handler raised after its check admitted the caller on
    the restricted namespace that holds the row leaves no row for that namespace, or
    another row than a call by key naming it leaves: the call answers 500 over HTTP and a
    JSON-RPC error over MCP."""
    nc._cache.clear()
    if transport == "http":
        assert env.wired.post(env.fails, _UPDATE).status_code == 500
    else:
        assert "error" in env.wired.frames(env.fails, _UPDATE, batch=False).json()
    rows, env.audit[:] = list(env.audit), []
    _is_the_row_of(env, rows, env.fails, transport)


def _a_rule_that_denies_in(
    monkeypatch: pytest.MonkeyPatch, org: str, namespace: str
) -> list[tuple[str, str]]:
    """The deployment enforces history rules, and a rule of (`org`, `namespace`) denies
    every call judged there: each (op, namespace) the policy gate was asked for."""
    asked: list[tuple[str, str]] = []
    denied = policy_rules.PolicyDecision(
        decision="deny", determining_rules=["r"], errors=[], verdicts=[], enforcing_rules=["r"]
    )

    async def _gate(
        op: Operation, identity: dict[str, Any], _raw: Any, *, request_id: str, **_: Any
    ) -> None:
        asked.append((op.name, identity["namespace"]))
        if (identity["org"], identity["namespace"]) == (org, namespace):
            raise policy_gate.PolicyForbiddenError(f"{op.name} denied by policy r", denied)

    monkeypatch.setattr(settings, "policy_mode", "enforce")
    monkeypatch.setattr(policy_gate, "gate", _gate)
    return asked


def _left_refused(
    env: _Env, op: Operation, body: dict[str, Any], transport: str
) -> list[dict[str, Any]]:
    """The restricted-access rows a call left that a history rule refused."""
    nc._cache.clear()
    before = len(env.audit)
    if transport == "http":
        response = env.wired.post(op, body)
        refused = (response.status_code, response.json()["detail"]["code"])
    else:
        answer = env.wired.call(op, body)
        refused = (403 if answer["isError"] else 200, answer["structuredContent"]["code"])
    assert refused == (403, "POLICY_FORBIDDEN")
    return env.audit[before:]


@pytest.mark.parametrize("transport", ["http", "mcp"])
def test_a_call_by_id_a_history_rule_refuses_after_its_check_leaves_the_row(
    env: _Env, monkeypatch: pytest.MonkeyPatch, transport: str
) -> None:
    """Fails when `memory.get_by_id` of an id the restricted namespace holds, refused by a
    history rule of that namespace once its handler's check has admitted the caller there,
    leaves another number of rows for the namespace than one, or another row than a call
    by key naming it leaves under the op's own name; when a call by key the same rule
    refuses, at the transports' gate, leaves another row than a served one; or when the
    call by id is refused before its handler asks for the namespace that holds the row."""
    expected = _by_key_row(env, transport)
    asked = _a_rule_that_denies_in(monkeypatch, "o", "n")
    assert _left_refused(env, env.by_key, _BY_KEY, transport) == [expected]
    by_id = _left_refused(env, _GET_BY_ID, _BY_ID, transport)
    assert by_id == [{**expected, "op": _GET_BY_ID.name}]
    assert asked == [(env.by_key.name, "n"), (_GET_BY_ID.name, "-"), (_GET_BY_ID.name, "n")]


@pytest.mark.parametrize("transport", ["http", "mcp"])
def test_a_call_by_id_leaves_one_row_for_the_namespace_that_holds_the_row(
    env: _Env, transport: str
) -> None:
    """Fails when a call by id on an op whose gate checks the namespace the body names
    leaves, for a body naming another namespace that is not restricted, no row of the
    restricted namespace that holds the row; or, for a body naming the row's own
    namespace, a second row beside the one the gate wrote; or, for a body naming none,
    another number of rows than one."""
    for named in ({"namespace": "home"}, {"namespace": "n"}, {}):
        rows = _left(env, env.applies, {**_BY_ID, **named}, transport)
        _is_the_row_of(env, rows, env.applies, transport)


@pytest.mark.parametrize("transport", ["http", "mcp"])
def test_a_call_by_id_naming_another_restricted_namespace_leaves_a_row_for_each(
    env: _Env, transport: str
) -> None:
    """Fails when a call by id on an op whose gate checks the namespace the body names
    leaves, for a body naming another restricted namespace the caller is admitted on,
    other rows than two under the op's own name: the gate's row for the named namespace
    first, then the row of the namespace that holds the row."""
    rows = _left(env, env.applies, {**_BY_ID, "namespace": "sealed"}, transport)
    holder = {**_by_key_row(env, transport), "op": env.applies.name}
    assert rows == [{**holder, "namespace": "sealed"}, holder]


def test_a_sweep_that_names_another_namespace_leaves_one_row_for_its_patterns_namespace(
    env: _Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when `blacklist.sweep` with a pattern of the restricted namespace, sent
    naming another namespace the caller writes, which is not restricted, leaves another
    number of rows for the pattern's namespace than one, or another row than a call by
    key naming that namespace leaves under the op's own name: when the sweep is served,
    and when a history rule of the pattern's namespace refuses it once its handler has
    admitted the caller there. Fails also when a sweep that names the pattern's own
    namespace leaves a second row beside the one the gate wrote. The op is served over
    HTTP alone."""
    swept: list[str] = []

    async def _pattern(pattern_id: str, **_: Any) -> dict[str, Any] | None:
        held = {"org": "o", "namespace": "n", "scope": "namespace"}
        return {**held, "pattern": "text", "pattern_type": "substring"} if pattern_id else None

    async def _sweep(*, namespace: str, pattern_id: str, **_: Any) -> SweepResult:
        swept.append(namespace)
        return SweepResult(pattern_id, 1, 1, False)

    monkeypatch.setattr(blacklist_app.blacklist_repo, "find_active_pattern", _pattern)
    monkeypatch.setattr("server.memory.app.blacklist_sweep.sweep_pattern", _sweep)
    _sign_in(env, monkeypatch, _token(role=Role.WRITER))
    expected = {**_by_key_row(env, "http"), "op": _SWEEP.name}
    assert expected["roles"] == ["writer"]
    elsewhere = {"org": "o", "namespace": "home", "pattern_id": "p1"}
    assert _left(env, _SWEEP, elsewhere, "http") == [expected]
    assert _left(env, _SWEEP, {**elsewhere, "namespace": "n"}, "http") == [expected]
    assert swept == ["n", "n"]
    asked = _a_rule_that_denies_in(monkeypatch, "o", "n")
    assert _left_refused(env, _SWEEP, elsewhere, "http") == [expected]
    assert asked == [(_SWEEP.name, "home"), (_SWEEP.name, "n")]
    assert swept == ["n", "n"]


def test_each_entry_of_a_batch_leaves_its_own_row(env: _Env) -> None:
    """Fails when, in one JSON-RPC batch over MCP of a call by id into the restricted
    namespace, a call by id the handler admits on no namespace and the first call again,
    the two admitted entries leave another number of rows than one each, or the entry
    between them leaves one."""
    frames = [
        {
            "jsonrpc": "2.0",
            "id": number,
            "method": "tools/call",
            "params": {"name": tool(env.by_id), "arguments": {**_UPDATE, "memory_id": memory_id}},
        }
        for number, memory_id in enumerate((_MID, _VAULTED, _MID), 1)
    ]

    async def _post() -> httpx.Response:
        transport = httpx.ASGITransport(app=env.wired.app)
        async with httpx.AsyncClient(transport=transport) as client:
            return await client.post(
                "http://test/mcp",
                content=json.dumps(frames),
                headers={"Content-Type": "application/json"},
            )

    nc._cache.clear()
    answers = asyncio.run(_post()).json()
    found = [json.loads(a["result"]["content"][0]["text"])["found"] for a in answers]
    assert found == [True, False, True]
    rows, env.audit[:] = list(env.audit), []
    expected = {**_by_key_row(env, "mcp"), "op": env.by_id.name}
    assert rows == [expected, expected]


@pytest.mark.parametrize("transport", ["http", "mcp"])
def test_a_keyed_call_by_id_and_its_replay_leave_one_row_each(env: _Env, transport: str) -> None:
    """Fails when a call by id sent with an idempotency key leaves another row than the
    same call with no key, or when the same key and body sent again, which is answered
    from the stored result once its caller is admitted on the namespace that result
    records, leaves another row than the first call left."""
    key = f"key-{transport}"
    first = _left(env, env.by_id, _UPDATE, transport, key)
    assert _left(env, env.by_id, _UPDATE, transport, key) == first
    _is_the_row_of(env, first, env.by_id, transport)


@pytest.mark.parametrize("transport", ["http", "mcp"])
@pytest.mark.parametrize(
    "not_there",
    [
        _another_users_row,
        _a_row_past_its_retention,
        _a_key_dropped_at_a_past_time,
        _a_key_outside_the_read_scope_at_a_past_time,
    ],
)
def test_a_read_by_id_answered_as_for_an_id_no_namespace_holds_leaves_no_row(
    env: _Env, monkeypatch: pytest.MonkeyPatch, not_there: Any, transport: str
) -> None:
    """Fails when `memory.get_by_id` of an id the restricted namespace holds, answered as
    for a missing row (the row is outside the token's read scope or past its retention, or
    at another time its key is dropped or outside that scope), leaves a row, or another
    answer than the same call of an id no namespace holds: the namespace's audit view
    would say the id is held there, which the answer withholds."""
    fields = not_there(env, monkeypatch)
    before = len(env.audit)
    answer = _send(env, _GET_BY_ID, {**_BY_ID, **fields}, transport)
    assert answer == _send(env, _GET_BY_ID, {**_BY_ID, "memory_id": _UNHELD, **fields}, transport)
    assert env.audit[before:] == []
    # The recorder holds the row of a call that leaves one.
    _sign_in(env, monkeypatch, _token())
    _is_the_row_of(env, _left(env, env.by_id, _UPDATE, transport), env.by_id, transport)


@pytest.mark.parametrize("transport", ["http", "mcp"])
def test_a_read_by_id_at_a_past_time_whose_answer_names_the_namespace_leaves_the_row(
    env: _Env, monkeypatch: pytest.MonkeyPatch, transport: str
) -> None:
    """Fails when `memory.get_by_id` at another time, of an id whose key the read judged in
    the restricted namespace and did not drop, leaves no row for that namespace: the
    answer carries the coverage of the namespace it read."""
    fields = _a_key_first_written_after_the_time_asked(env, monkeypatch)
    rows = _left(env, _GET_BY_ID, {**_BY_ID, **fields}, transport)
    _is_the_row_of(env, rows, _GET_BY_ID, transport)


@pytest.mark.parametrize("transport", ["http", "mcp"])
def test_a_call_by_id_admitted_on_no_restricted_namespace_leaves_no_row(
    env: _Env, transport: str
) -> None:
    """Fails when a call by id leaves a row though its handler admitted the caller on no
    namespace (the caller holds no role on the restricted namespace that holds the id, or
    no namespace holds it), or admitted it on a namespace that is not restricted."""
    before = len(env.audit)
    for op, body in _calls_by_id(env):
        for memory_id in (_VAULTED, _UNHELD, _PLAIN):
            if (op, memory_id) == (env.in_scope, _UNHELD):
                continue  # its handler is handed the namespace that holds the id
            _send(env, op, {**body, "memory_id": memory_id}, transport)
    _send(env, env.by_key, {"org": "o", "namespace": "home"}, transport)
    assert env.audit[before:] == []
    # The recorder holds the row of a call that leaves one.
    _is_the_row_of(env, _left(env, env.by_id, _UPDATE, transport), env.by_id, transport)


def test_a_call_with_no_principal_leaves_no_row(env: _Env) -> None:
    """Fails when `gates.handled`, run with sign-in off around a handler whose check noted
    a restricted namespace, leaves a row or another answer than the handler's; the same
    call with a principal leaves the row."""

    async def _noting(_inp: Any) -> str:
        request_work.note_row_namespace("o", "n")
        return "the answer"

    op = dataclasses.replace(env.by_id, handler=_noting)

    async def handled(auth: AuthInfo | None) -> Any:
        request_work.begin()
        await nc.restricted_set("o")  # as the handler's own check reads it
        return await gates.handled(op, auth, None, object(), transport="http")

    assert asyncio.run(handled(None)) == "the answer"
    assert env.audit == []
    assert asyncio.run(handled(env.wired.auth)) == "the answer"
    assert [(row["org"], row["namespace"], row["op"]) for row in env.audit] == [("o", "n", op.name)]


_KEYED = {**_BY_KEY, "memory_key": "k"}
# `audit.list` is served over HTTP alone.
_NAMING = [
    (_AUDIT_LIST, _BY_KEY, "http"),
    (_VERIFY, _KEYED, "http"),
    (_VERIFY, _KEYED, "mcp"),
    (_APPLY, _KEYED, "http"),
    (_APPLY, _KEYED, "mcp"),
]


@pytest.mark.parametrize(
    ("op", "body", "transport"), _NAMING, ids=[f"{op.name}-{t}" for op, _, t in _NAMING]
)
def test_an_op_whose_handler_admits_the_caller_on_the_namespace_it_names_leaves_one_row(
    env: _Env, monkeypatch: pytest.MonkeyPatch, op: Operation, body: dict[str, Any], transport: str
) -> None:
    """Fails when a call naming the restricted namespace leaves another number of rows for
    it than one, or another row than a call by key leaves under the op's own name:
    `audit.list` and `memory.verify` by key, whose namespace only the handler checks, and
    `memory.apply_everywhere` by key, whose namespace the gate checks and the handler's
    check admits again. Each runs with its own handler."""
    _sign_in(env, monkeypatch, _token(role=Role.WRITER))
    rows = _left(env, op, body, transport)
    _is_the_row_of(env, rows, op, transport)


_REFUSED_IN_THE_HANDLER = [case for case in _NAMING if case[0] is not _APPLY]


@pytest.mark.parametrize(
    ("op", "body", "transport"),
    _REFUSED_IN_THE_HANDLER,
    ids=[f"{op.name}-{t}" for op, _, t in _REFUSED_IN_THE_HANDLER],
)
def test_an_op_whose_handler_admits_the_caller_leaves_the_row_when_a_history_rule_refuses_it(
    env: _Env, monkeypatch: pytest.MonkeyPatch, op: Operation, body: dict[str, Any], transport: str
) -> None:
    """Fails when `audit.list` or `memory.verify` by key naming the restricted namespace,
    refused by a history rule of that namespace, leaves another number of rows for it than
    one, or another row than a call by key leaves under the op's own name; or when the
    rules of the namespace are asked before the handler's check has admitted the caller
    there: the role gate checks the namespace of neither op."""
    _sign_in(env, monkeypatch, _token(role=Role.WRITER))
    expected = {**_by_key_row(env, transport), "op": op.name}
    asked = _a_rule_that_denies_in(monkeypatch, "o", "n")
    assert _left_refused(env, op, body, transport) == [expected]
    assert asked == [(op.name, "-"), (op.name, "n")]


@pytest.mark.parametrize("transport", ["http", "mcp"])
@pytest.mark.parametrize("named", ["sealed", ""])
def test_a_draft_leaves_the_row_of_the_restricted_namespace_it_writes_to(
    env: _Env, monkeypatch: pytest.MonkeyPatch, named: str, transport: str
) -> None:
    """Fails when `code.draft_doc`, run by its own handler, leaves another number of rows
    than one for the restricted namespace it writes to (the one it names, else the
    repository's trunk) once its writer check has admitted the caller there, another row
    than a call by key naming that namespace leaves under the op's own name, or a row for
    the trunk it only reads. The index holds no head here, so the call ends 409 after the
    check, and a call that fails after its check leaves the row."""

    async def _ready(*_a: Any, **_k: Any) -> bool:
        return True

    async def _nothing(*_a: Any, **_k: Any) -> dict[str, Any]:
        return {}

    async def _no_head(*_a: Any) -> str:
        return ""

    cfg = SimpleNamespace(git_remote="", repo="acme/app")
    monkeypatch.setattr(repo_scope, "repo_for_namespace", lambda _org, _namespace: cfg)
    monkeypatch.setattr(draft_doc.machines, "fleet_at", _ready)
    monkeypatch.setattr(repo_scope, "anchor_targets", _nothing)
    monkeypatch.setattr(draft_doc, "index_as_of", _nothing)
    monkeypatch.setattr("server.code.app.common.index_as_of", _nothing)
    monkeypatch.setattr(draft_doc, "CodeRepo", lambda: SimpleNamespace(get_state=_no_head))
    monkeypatch.setattr(draft_doc.document_rules, "review_actor", lambda: "human:alice")
    monkeypatch.setattr(draft_doc, "_model", lambda: None)
    _sign_in(env, monkeypatch, _token(role=Role.WRITER))
    expected = {**_by_key_row(env, transport), "op": _DRAFT_DOC.name, "namespace": named or "n"}
    body = {**_REPOSITORY, **({"namespace": named} if named else {})}
    nc._cache.clear()
    before = len(env.audit)
    if transport == "http":
        answer = env.wired.post(_DRAFT_DOC, body)
        ended = (answer.status_code, answer.json()["detail"]["reason"])
    else:
        answer = env.wired.call(_DRAFT_DOC, body)
        ended = (409 if answer["isError"] else 200, answer["structuredContent"]["reason"])
    assert ended == (409, "index_not_ready")
    assert env.audit[before:] == [expected]


@pytest.mark.parametrize("transport", ["http", "mcp"])
@pytest.mark.parametrize("name", sorted(_CODE_READS))
def test_a_code_read_leaves_the_row_of_the_restricted_trunk_it_reads(
    env: _Env, name: str, transport: str
) -> None:
    """Fails when the transports, serving the op declaration of `code.why`, `code.catch_up`
    or `code.draft_targets`, leave another number of rows than one for the restricted
    trunk `repo_scope.requested_repository` and
    `repo_scope.readable_repository(files_row=True)` admit the caller on, or another row
    than a call by key naming the trunk leaves under the op's own name. The handler here
    is that check alone. That each handler makes the check is held by
    `test_a_code_reads_own_handler_leaves_the_row_of_the_restricted_trunk` and, in
    `test_ledger_row_handler_namespace.py`, by
    `test_the_rows_namespace_is_noted_only_by_a_check_that_passed` and
    `test_every_op_that_names_a_namespace_the_gate_does_not_check_decides_where_its_row_is_filed`.
    """
    op = env.code[name]
    rows = _left(env, op, _CODE_READS[name], transport)
    _is_the_row_of(env, rows, op, transport)


@pytest.mark.parametrize("transport", ["http", "mcp"])
@pytest.mark.parametrize("name", sorted(_CODE_READS))
def test_a_code_reads_own_handler_leaves_the_row_of_the_restricted_trunk(
    own_code_reads: _Env, name: str, transport: str
) -> None:
    """Fails when the handler of `code.why`, `code.catch_up` or `code.draft_targets`,
    naming a repository whose trunk is a restricted namespace, leaves another number of
    rows for the trunk than one once its read check has admitted the caller there, or
    another row than a call by key naming the trunk leaves under the op's own name. The
    handler runs as far as that check: its reads after it have no store here, so the
    answer is not asserted, and a call that fails after its check leaves the row."""
    env, op = own_code_reads, own_code_reads.code[name]
    assert op.handler is OPERATIONS_BY_NAME[name].handler
    nc._cache.clear()
    if transport == "http":
        env.wired.post(op, _CODE_READS[name])
    else:
        env.wired.frames(op, _CODE_READS[name], batch=False)
    rows, env.audit[:] = list(env.audit), []
    _is_the_row_of(env, rows, op, transport)


_RULES_OF_N = {"org": "o", "scope": "namespace", "namespace": "n"}


@pytest.mark.parametrize("transport", ["http", "mcp"])
def test_a_namespace_admins_read_of_its_extraction_rules_leaves_one_row(
    env: _Env, monkeypatch: pytest.MonkeyPatch, transport: str
) -> None:
    """Fails when `extraction_policy.get` of the restricted namespace's rules, by an admin
    of that namespace, leaves another number of rows for it than one, or another row than
    a call by key naming it leaves under the op's own name: the handler's check files the
    call in that namespace, so the transport writes the row and the handler writes none
    beside it. Fails also when the same read by the org's admin, whom no check admits on
    the namespace, leaves another number of rows than the one its handler writes."""
    _sign_in(env, monkeypatch, _token(role=Role.ADMIN))
    rows = _left(env, _GET_RULES, _RULES_OF_N, transport)
    _is_the_row_of(env, rows, _GET_RULES, transport)
    _sign_in(env, monkeypatch, _token(role=Role.ORG_ADMIN))
    rows = _left(env, _GET_RULES, _RULES_OF_N, transport)
    assert [(row["namespace"], row["op"], row["transport"]) for row in rows] == [
        ("n", _GET_RULES.name, "op")
    ]


@pytest.mark.parametrize("transport", ["http", "mcp"])
def test_an_admins_update_of_a_restricted_namespace_leaves_the_row(
    env: _Env, monkeypatch: pytest.MonkeyPatch, transport: str
) -> None:
    """Fails when `namespace.register` of the restricted namespace, which is registered,
    by its admin, leaves another number of rows for it than one once the handler's admin
    check has admitted the caller there, or another row than a call by key naming it
    leaves under the op's own name. The call ends 422 after the check here, and a call
    that fails after its check leaves the row."""
    _sign_in(env, monkeypatch, _token(role=Role.ADMIN))
    expected = {**_by_key_row(env, transport), "op": _REGISTER.name}
    body = {"org": "o", "namespace": "n", "owner_email": ""}
    nc._cache.clear()
    before = len(env.audit)
    if transport == "http":
        answer = env.wired.post(_REGISTER, body)
        ended = (answer.status_code, answer.json()["detail"]["code"])
    else:
        answer = env.wired.call(_REGISTER, body)
        ended = (422 if answer["isError"] else 200, answer["structuredContent"]["code"])
    assert ended == (422, "VALIDATION_FAILED")
    assert env.audit[before:] == [expected]
