"""Which writes are held, and what a held write answers (server/memory/app/held_writes.py).

The hold's storage, replay, bounds, erasure and redaction run against Postgres in
tests/integration/test_pg_held_writes.py; these pin the choice of what is held, the
answer's shape and the reads' authorization, without a database.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

import server.memory.app.write as write_mod
from server.core import idempotency, pg
from server.core.errors import EmbedderUnreachableError
from server.embedding.documents import outage_unreachable
from server.memory.api.models_crud import (
    HeldVersion,
    MemoryGetOutput,
    MemoryHeldStatusInput,
    MemorySetInput,
    MemorySetOutput,
)
from server.memory.app import held_writes
from server.memory.store import pg_held
from server.memory.store.pg_memory import AdmissionContendedError, AdmissionDeadlineError
from server.settings import settings


def _input(**extra: Any) -> MemorySetInput:
    return MemorySetInput(
        org="o", namespace="n", agent="a", memory_key="k", value="the dog is Biscuit", **extra
    )


@pytest.fixture
def counted(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    from server.observability import metrics as m

    monkeypatch.setattr(
        m, "record_memory_write", lambda *, namespace, outcome: calls.append(outcome)
    )
    return calls


@pytest.fixture
def holds(monkeypatch: pytest.MonkeyPatch) -> list[tuple[pg_held.HeldWrite, dict[str, Any]]]:
    """The Postgres authority on, `pg_held.hold` recording what it was asked to store."""
    stored: list[tuple[pg_held.HeldWrite, dict[str, Any]]] = []

    async def _hold(write: pg_held.HeldWrite, answer: dict[str, Any]) -> pg_held.Held:
        stored.append((write, dict(answer)))
        return pg_held.Held(
            held_id="11111111-1111-1111-1111-111111111111", held_at=datetime.now(UTC)
        )

    monkeypatch.setattr(pg, "enabled", lambda: True)
    monkeypatch.setattr(settings, "pg_held_writes_per_namespace", 10)
    monkeypatch.setattr(settings, "pg_held_writes_per_org", 100)
    monkeypatch.setattr(pg_held, "hold", _hold)
    return stored


def _failing(error: Exception) -> Any:
    async def _raise(_input: MemorySetInput, **_: Any) -> MemorySetOutput:
        raise error

    return _raise


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (AdmissionDeadlineError("busy"), "deadline"),
        (EmbedderUnreachableError("down"), "embedder_unreachable"),
    ],
)
async def test_the_op_holds_a_write_that_failed_on_its_deadline_or_its_embedder(
    monkeypatch: pytest.MonkeyPatch,
    holds: list[Any],
    counted: list[str],
    error: Exception,
    reason: str,
) -> None:
    monkeypatch.setattr(write_mod, "_handle_memory_set", _failing(error))
    out = await write_mod.handle_memory_set_op(_input())
    assert (out.admission, out.held_id, out.version) == (
        "held",
        "11111111-1111-1111-1111-111111111111",
        0,
    )
    [(write, answer)] = holds
    assert write.key == ("o", "n", "a", "-", "-", "k")
    assert (write.operation, write.reason) == ("memory.set", reason)
    assert write.request["value"] == "the dog is Biscuit"
    assert write.content_sha256 == out.content_sha256 != ""
    # The answer stored for a replay is the one given, its id included by the store.
    assert answer["admission"] == "held" and answer["memory_key"] == "k"
    assert counted == ["held"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("declared", "trace", "stamped"),
    [(None, "", "asserted"), ("external", "", "external"), (None, "conversation:c1", "extracted")],
)
async def test_a_held_write_keeps_the_provenance_its_commit_would_stamp(
    monkeypatch: pytest.MonkeyPatch,
    holds: list[tuple[pg_held.HeldWrite, dict[str, Any]]],
    declared: str | None,
    trace: str,
    stamped: str,
) -> None:
    """The class from the op, a declared downgrade and the server's own trace, as
    `provenance.set_source_class` gives the commit; the actor and the claims from the
    token."""
    from server.auth.context import current_auth_var
    from server.auth.jwt import AuthInfo
    from server.memory.app import provenance
    from server.operations.base import Role

    auth = AuthInfo(
        subject="writer-1",
        org="o",
        namespaces=("n",),
        roles=(Role.WRITER,),
        is_service_account=True,
    )
    input = _input(source_class=declared)
    input._trace = trace
    monkeypatch.setattr(write_mod, "_handle_memory_set", _failing(EmbedderUnreachableError()))
    token = current_auth_var.set(auth)
    try:
        await write_mod.handle_memory_set_op(input)
        actor = provenance.writer_actor()
    finally:
        current_auth_var.reset(token)
    [(write, _answer)] = holds
    assert write.source_class == provenance.set_source_class(input) == stamped
    assert write.actor == actor != ""
    assert write.principal["subject"] == "writer-1"


@pytest.mark.asyncio
async def test_an_in_process_caller_and_a_dry_run_are_never_held(
    monkeypatch: pytest.MonkeyPatch, holds: list[Any], counted: list[str]
) -> None:
    monkeypatch.setattr(write_mod, "_handle_memory_set", _failing(AdmissionDeadlineError("busy")))
    with pytest.raises(AdmissionDeadlineError):
        await write_mod.handle_memory_set(_input())  # an in-process caller needs its commit
    with pytest.raises(AdmissionDeadlineError):
        await write_mod.handle_memory_set_op(_input(dry_run=True))
    assert holds == []
    assert counted == ["error", "error"]


@pytest.mark.asyncio
async def test_without_the_postgres_authority_nothing_is_held(
    monkeypatch: pytest.MonkeyPatch, holds: list[Any]
) -> None:
    monkeypatch.setattr(pg, "enabled", lambda: False)
    monkeypatch.setattr(write_mod, "_handle_memory_set", _failing(EmbedderUnreachableError()))
    with pytest.raises(EmbedderUnreachableError):
        await write_mod.handle_memory_set_op(_input())
    assert holds == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("clickhouse"),
        # A head or a policy that moved, or rounds spent: another contention than the
        # deadline, which a later admission would meet again.
        AdmissionContendedError("kept changing"),
    ],
)
async def test_any_other_failure_answers_as_it_did(
    monkeypatch: pytest.MonkeyPatch, holds: list[Any], counted: list[str], error: Exception
) -> None:
    monkeypatch.setattr(write_mod, "_handle_memory_set", _failing(error))
    with pytest.raises(type(error)):
        await write_mod.handle_memory_set_op(_input())
    assert holds == [] and counted == ["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("unset", ["pg_held_writes_per_namespace", "pg_held_writes_per_org"])
async def test_with_a_bound_of_0_the_write_answers_its_own_error_and_nothing_is_held(
    monkeypatch: pytest.MonkeyPatch, holds: list[Any], counted: list[str], unset: str
) -> None:
    monkeypatch.setattr(settings, unset, 0)
    monkeypatch.setattr(write_mod, "_handle_memory_set", _failing(EmbedderUnreachableError()))
    with pytest.raises(EmbedderUnreachableError):
        await write_mod.handle_memory_set_op(_input())
    assert holds == [] and counted == ["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [EmbedderUnreachableError("down"), AdmissionDeadlineError("busy")]
)
async def test_a_write_the_store_does_not_hold_answers_its_own_error(
    monkeypatch: pytest.MonkeyPatch, holds: list[Any], counted: list[str], error: Exception
) -> None:
    """Past a bound, or over a head that moved, `pg_held.hold` stores nothing."""

    async def _full(_write: Any, _answer: Any) -> None:
        return None

    monkeypatch.setattr(pg_held, "hold", _full)
    monkeypatch.setattr(write_mod, "_handle_memory_set", _failing(error))
    with pytest.raises(type(error)) as raised:
        await write_mod.handle_memory_set_op(_input())
    assert raised.value is error
    assert counted == ["error"]


def _status(code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://embedder/v1/embeddings")
    return httpx.HTTPStatusError(
        "x", request=request, response=httpx.Response(code, request=request)
    )


@pytest.mark.parametrize(
    ("error", "unreachable"),
    [
        (httpx.ConnectError("refused"), True),
        (httpx.ReadTimeout("slow"), True),
        (TimeoutError(), True),
        (_status(503), True),
        (_status(429), True),
        (_status(400), False),
        (ValueError("too large"), False),
    ],
)
def test_only_an_outage_of_the_embedder_is_unreachable(error: Exception, unreachable: bool) -> None:
    with pytest.raises(EmbedderUnreachableError if unreachable else type(error)):
        with outage_unreachable():
            raise error


class _DownEmbedder:
    model_name = "down"
    dim = 4

    async def embed_many(self, _texts: list[str]) -> list[list[float]]:
        raise httpx.ConnectError("refused")


@pytest.mark.asyncio
@pytest.mark.parametrize("key_text", ["", "the key"])
async def test_an_update_whose_embedder_is_down_raises_unreachable(key_text: str) -> None:
    from server.memory.app import update

    with pytest.raises(EmbedderUnreachableError):
        await update._embed_value_and_key(_DownEmbedder(), "the value", key_text)


@pytest.mark.asyncio
@pytest.mark.parametrize("memory_key", ["k", "a key with words"])
async def test_a_set_whose_embedder_is_down_raises_unreachable(memory_key: str) -> None:
    from types import SimpleNamespace

    from server.memory.app import set_commit

    w = SimpleNamespace(input=_input().model_copy(update={"memory_key": memory_key}))
    w.serialized_value = "the dog is Biscuit"
    with pytest.raises(EmbedderUnreachableError):
        await set_commit._set_embed(w, _DownEmbedder())  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_only_the_update_by_id_op_holds_a_revision(
    monkeypatch: pytest.MonkeyPatch, holds: list[tuple[pg_held.HeldWrite, dict[str, Any]]]
) -> None:
    """The op holds; an in-process caller (the decision pass) gets the error."""
    from types import SimpleNamespace

    import server.memory.store as memory_repo
    from server.memory.api.models_crud import MemoryUpdateByIdInput
    from server.memory.api.ops_crud import memory_update_by_id
    from server.memory.app import id_namespace, update

    head = SimpleNamespace(
        namespace="n",
        agent="a",
        user_id="u",
        session_id="-",
        memory_key="k",
        actor="",
        source_class="asserted",
        version=7,
    )

    async def _namespace(*_a: Any, **_k: Any) -> str:
        return "n"

    async def _head(*_a: Any, **_k: Any) -> Any:
        return head

    async def _down(*_a: Any, **_k: Any) -> Any:
        raise EmbedderUnreachableError("down")

    monkeypatch.setattr(update, "get_client", lambda: None)
    monkeypatch.setattr(id_namespace, "namespace_for_id", _namespace)
    monkeypatch.setattr(memory_repo, "get_by_id", _head)
    monkeypatch.setattr(update, "_update_live_row", _down)
    input = MemoryUpdateByIdInput(org="o", memory_id="m", value="new")
    with pytest.raises(EmbedderUnreachableError):
        await update.handle_memory_update_by_id(input)
    assert holds == []
    out = await memory_update_by_id.handler(input)
    assert (out.admission, out.updated) == ("held", False)
    assert [w.over_version for w, _ in holds] == [7]


def test_the_set_op_is_the_holding_handler() -> None:
    from server.memory.api.ops_crud import memory_set

    assert memory_set.handler is write_mod.handle_memory_set_op


def test_a_get_answer_carries_held_version_only_while_a_write_is_held() -> None:
    assert "held_version" not in MemoryGetOutput(found=False).model_dump()
    held = HeldVersion(held_id="h", held_at=datetime(2026, 1, 1, tzinfo=UTC), content_sha256="s")
    dumped = MemoryGetOutput(found=False, held_version=held).model_dump()
    assert dumped["held_version"]["held_id"] == "h"


def test_a_claim_is_its_own_operation_s() -> None:
    idempotency._bound.set(("o", "key", 3))
    idempotency._bound_op.set("memory.update_by_id")
    try:
        assert idempotency.claim_of("memory.update_by_id") == ("o", "key", 3)
        assert idempotency.claim_of("memory.set") is None
    finally:
        idempotency.unbind()


_ROW = {
    "held_id": "h",
    "namespace": "n",
    "user_id": "u",
    "session_id": "-",
    "memory_key": "k",
    "operation": "memory.set",
    "content_sha256": "s",
    "reason": "deadline",
    "held_at": datetime(2026, 1, 1, tzinfo=UTC),
    "verdict": "held",
    "verdict_at": None,
    "revision": None,
    "detail": "",
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("in_namespace", "in_read_scope", "found"),
    [(True, True, True), (False, True, False), (True, False, False)],
)
async def test_held_status_answers_a_write_outside_the_callers_reach_as_none(
    monkeypatch: pytest.MonkeyPatch, in_namespace: bool, in_read_scope: bool, found: bool
) -> None:
    from server.auth import authz
    from server.identity.app import request_scope
    from server.identity.domain import read_scope

    async def _status(_org: str, _held_id: str) -> dict[str, Any]:
        return dict(_ROW)

    async def _reach(*_a: Any, **_k: Any) -> bool:
        return in_namespace

    monkeypatch.setattr(pg, "enabled", lambda: True)
    monkeypatch.setattr(pg_held, "status", _status)
    monkeypatch.setattr(authz, "row_in_scope", _reach)
    monkeypatch.setattr(request_scope, "request_scope", lambda: None)
    monkeypatch.setattr(read_scope, "row_in_read_scope", lambda *_a: in_read_scope)
    out = await held_writes.handle_memory_held_status(MemoryHeldStatusInput(org="o", held_id="h"))
    assert out.found is found
    if found:
        assert (out.status, out.memory_key, out.version) == ("held", "k", 0)
    else:
        assert out.model_dump() == {
            **out.model_dump(),
            "held_id": "",
            "status": "",
            "namespace": "",
        }


@pytest.mark.asyncio
async def test_a_held_revision_names_the_head_it_read(
    holds: list[tuple[pg_held.HeldWrite, dict[str, Any]]],
) -> None:
    from types import SimpleNamespace

    from server.memory.api.models_crud import MemoryUpdateByIdInput

    head = SimpleNamespace(
        namespace="n",
        agent="a",
        user_id="u",
        session_id="-",
        memory_key="k",
        actor="service:w",
        source_class="asserted",
        version=42,
    )
    out = await held_writes.hold_update_by_id(
        MemoryUpdateByIdInput(org="o", memory_id="m", value="new"), head, EmbedderUnreachableError()
    )
    [(write, _answer)] = holds
    assert (write.key, write.over_version, write.operation) == (
        ("o", "n", "a", "u", "-", "k"),
        42,
        "memory.update_by_id",
    )
    assert (out.admission, out.updated) == ("held", False)


def test_holding_is_off_by_default() -> None:
    from server.settings import Settings

    fields = Settings.model_fields
    assert fields["pg_held_writes_per_namespace"].default == 0
    assert fields["pg_held_writes_per_org"].default == 0
