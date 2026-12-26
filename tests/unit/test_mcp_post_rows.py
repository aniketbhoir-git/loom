"""An MCP call's post-handler rows (budget violation, audit,
idempotency) go out in one concurrent round, a failing one never fails
the call, and a call that kept a publication proof stores no answer."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

import server.observability.budgets as budgets
import server.transport._common as common
from server.core import idempotency, request_tail, request_work
from server.knowledge.app import source_publication
from server.transport import post_rows


def _op(**kw: Any) -> SimpleNamespace:
    fields = {
        "name": "memory.set",
        "audit_subject": None,
        "audit_namespace": None,
        "row_scoped": False,
        **kw,
    }
    return SimpleNamespace(budget_p99_ms=10, audit=True, idempotent=True, **fields)


def _call(**kw: Any) -> None:
    args = dict(
        request_id="r",
        org="o",
        namespace="n",
        agent="a",
        actor="human:x",
        input_obj=SimpleNamespace(model_dump=lambda mode: {"org": "o"}),
        elapsed_ms=500,
        response_body={"ok": True},
        idem=(idempotency.Scope(key="k", org="o", subject="x"), "h"),
        replay_headers={"X-Loom-Transport": "mcp"},
    )
    args.update(kw)
    op = args.pop("op", None) or _op()
    asyncio.run(post_rows.post_handler_rows(op, transport="mcp", **args))


@pytest.fixture()
def writes(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The fake row writes: the rows written, and the most that were in flight at once."""
    writes = SimpleNamespace(rows=[], in_flight=0, peak=0)

    def _row(name: str) -> Any:
        async def _write(**_: Any) -> None:
            writes.in_flight += 1
            writes.peak = max(writes.peak, writes.in_flight)
            await asyncio.sleep(0.01)
            writes.in_flight -= 1
            writes.rows.append(name)

        return _write

    monkeypatch.setattr(budgets, "effective_budget_ms", lambda op, b: b)
    monkeypatch.setattr(common, "emit_budget_violation", _row("budget"))
    monkeypatch.setattr(common, "emit_op_audit", _row("audit"))
    monkeypatch.setattr(idempotency, "store", _row("idem"))
    return writes


def test_the_three_rows_go_out_in_one_round(writes: SimpleNamespace) -> None:
    _call()
    assert sorted(writes.rows) == ["audit", "budget", "idem"]
    assert writes.peak == 3, "the three writes were in flight at once, not one by one"


def test_under_budget_and_without_a_key_only_the_audit_row(writes: SimpleNamespace) -> None:
    _call(elapsed_ms=1, idem=(None, None))
    assert writes.rows == ["audit"]


def test_the_stored_answer_of_a_call_by_id_records_the_namespace_its_handler_noted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when the idempotency row of a served call to an op addressed by a row's id
    records another namespace than the one its handler's check noted, or anything but "-"
    where no check noted one; or when the row of an op that names its namespace records
    a namespace."""
    recorded: list[str] = []

    async def _store(**kw: Any) -> None:
        recorded.append(kw["row_namespace"])

    async def _ok(**_: Any) -> None:
        return None

    async def _served(op: SimpleNamespace, noted: str | None) -> None:
        request_work.begin()
        if noted is not None:
            request_work.note_row_namespace("o", noted)
        await post_rows.post_handler_rows(
            op,
            transport="mcp",
            request_id="r",
            org="o",
            namespace="-",
            agent="a",
            actor="human:x",
            input_obj=SimpleNamespace(model_dump=lambda mode: {"org": "o"}),
            elapsed_ms=1,
            response_body={"ok": True},
            idem=(idempotency.Scope(key="k", org="o", subject="x"), "h"),
            replay_headers={},
        )

    monkeypatch.setattr(budgets, "effective_budget_ms", lambda op, b: b)
    monkeypatch.setattr(common, "emit_op_audit", _ok)
    monkeypatch.setattr(idempotency, "store", _store)
    asyncio.run(_served(_op(row_scoped=True), "team"))
    asyncio.run(_served(_op(row_scoped=True), None))
    asyncio.run(_served(_op(), "team"))
    assert recorded == ["team", "-", ""]


@pytest.mark.parametrize(
    ("name", "unknown", "stored"),
    [
        ("memory.search", False, True),
        ("memory.search", True, False),
        ("memory.set", True, True),
    ],
)
def test_a_read_that_served_an_item_of_an_unread_namespace_stores_no_answer(
    writes: SimpleNamespace, name: str, unknown: bool, stored: bool
) -> None:
    """Fails when the answer of a read whose served namespaces were not all read is
    stored: a resend's replay would record the namespaces it keeps as all its call read,
    under the resend's run, with no marker that the run's record is short. Or when a
    write's answer is not stored then: its resend would apply the write again."""

    async def _served() -> None:
        request_work.begin()
        with request_work.collect_served():
            request_work.note_served("team")
            if unknown:
                request_work.note_served_unknown()
        await post_rows.post_handler_rows(
            _op(name=name),
            transport="mcp",
            request_id="r",
            org="o",
            namespace="team",
            agent="a",
            actor="human:x",
            input_obj=SimpleNamespace(model_dump=lambda mode: {"org": "o"}),
            elapsed_ms=1,
            response_body={"ok": True},
            idem=(idempotency.Scope(key="k", org="o", subject="x"), "h"),
            replay_headers={},
        )

    asyncio.run(_served())
    assert ("idem" in writes.rows) is stored


def test_the_stored_answer_records_whether_its_call_touched_a_labelled_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when the idempotency row of a call that wrote, removed or was served a
    labelled row does not record it, so that its replay's ledger row would name the row
    (`request_work.touched_labelled`), or the row of a call that touched none does."""
    recorded: list[bool] = []

    async def _store(**kw: Any) -> None:
        recorded.append(kw["touched_labelled"])

    async def _ok(**_: Any) -> None:
        return None

    async def _served(touched: bool) -> None:
        request_work.begin()
        if touched:
            request_work.note_labelled_row()
        await post_rows.post_handler_rows(
            _op(),
            transport="mcp",
            request_id="r",
            org="o",
            namespace="n",
            agent="a",
            actor="human:x",
            input_obj=SimpleNamespace(model_dump=lambda mode: {"org": "o"}),
            elapsed_ms=1,
            response_body={"ok": True},
            idem=(idempotency.Scope(key="k", org="o", subject="x"), "h"),
            replay_headers={},
        )

    monkeypatch.setattr(budgets, "effective_budget_ms", lambda op, b: b)
    monkeypatch.setattr(common, "emit_op_audit", _ok)
    monkeypatch.setattr(idempotency, "store", _store)
    asyncio.run(_served(True))
    asyncio.run(_served(False))
    assert recorded == [True, False]


def test_a_failing_row_is_logged_not_raised(monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    async def _boom(**_: Any) -> None:
        raise RuntimeError("audit sink down")

    async def _ok(**_: Any) -> None:
        return None

    monkeypatch.setattr(budgets, "effective_budget_ms", lambda op, b: b)
    monkeypatch.setattr(common, "emit_budget_violation", _ok)
    monkeypatch.setattr(common, "emit_op_audit", _boom)
    monkeypatch.setattr(idempotency, "store", _ok)
    _call()
    assert "audit emit failed for memory.set" in caplog.text


def test_the_shared_gather_never_raises_for_either_transport(caplog) -> None:
    """A post-handler row that raises never fails a request whose handler
    succeeded, on HTTP or MCP."""

    async def _boom() -> None:
        raise RuntimeError("sink down")

    async def _ok() -> None:
        return None

    asyncio.run(
        post_rows.gather_best_effort(
            [("audit emit", _boom()), ("idempotency store", _ok())],
            op_name="memory.set",
        )
    )
    assert "http audit emit failed for memory.set" in caplog.text


def test_an_op_s_audit_subject_replaces_the_input_in_its_audit_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subjects: list[Any] = []

    async def _audit(**kw: Any) -> None:
        subjects.append(kw["subject"])

    monkeypatch.setattr(budgets, "effective_budget_ms", lambda op, b: b)
    monkeypatch.setattr(common, "emit_op_audit", _audit)
    op = _op(audit_subject=lambda body, response: {"chars": 3, "ok": response["ok"]})
    body = SimpleNamespace(model_dump=lambda mode: {"content": "secret"})
    asyncio.run(
        post_rows.post_handler_rows(
            op,
            transport="mcp",
            request_id="r",
            org="o",
            namespace="n",
            agent="a",
            actor="human:x",
            input_obj=body,
            elapsed_ms=1,
            response_body={"ok": True},
            idem=(None, None),
            replay_headers={},
        )
    )
    assert subjects == [{"chars": 3, "ok": True}]


def test_an_audit_subject_that_raises_never_fails_the_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subjects: list[Any] = []

    async def _audit(**kw: Any) -> None:
        subjects.append(kw["subject"])

    def _broken(body: Any, response: Any) -> dict[str, Any]:
        raise KeyError("written")

    monkeypatch.setattr(budgets, "effective_budget_ms", lambda op, b: b)
    monkeypatch.setattr(common, "emit_op_audit", _audit)
    asyncio.run(
        post_rows.post_handler_rows(
            _op(audit_subject=_broken),
            transport="mcp",
            request_id="r",
            org="o",
            namespace="n",
            agent="a",
            actor="human:x",
            input_obj=SimpleNamespace(model_dump=lambda mode: {}),
            elapsed_ms=1,
            response_body={},
            idem=(None, None),
            replay_headers={},
        )
    )
    assert subjects == [{}]


def _proof() -> SimpleNamespace:
    """A stand-in proof of one mirrored copy."""

    async def check() -> None:
        return None

    return SimpleNamespace(mirrored=True, check=check, fresh=lambda: True)


async def _on_the_tail(rows: Any) -> None:
    source_publication.retain(_proof())
    await rows()


async def _in_an_open_group(rows: Any) -> None:
    with request_tail.publication_group():
        source_publication.retain(_proof())
        await rows()


async def _committed_into_an_open_group(rows: Any) -> None:
    with request_tail.publication_group():
        with request_tail.publication_group() as handler:
            source_publication.retain(_proof())
            handler.commit()
        await rows()


async def _in_an_abandoned_group(rows: Any) -> None:
    with request_tail.publication_group():
        source_publication.retain(_proof())
    await rows()


async def _discarded(rows: Any) -> None:
    proof = _proof()
    source_publication.retain(proof)
    source_publication.discard(proof)
    await rows()


async def _in_an_earlier_entry(rows: Any) -> None:
    with request_tail.publication_group() as earlier:
        source_publication.retain(_proof())
        earlier.commit()
    with request_tail.publication_group():
        await rows()


async def _none(rows: Any) -> None:
    await rows()


@pytest.mark.parametrize(
    ("shape", "stored"),
    [
        (_on_the_tail, False),
        (_in_an_open_group, False),
        (_committed_into_an_open_group, False),
        (_in_an_abandoned_group, True),
        (_discarded, True),
        (_in_an_earlier_entry, True),
        (_none, True),
    ],
)
def test_a_call_that_kept_a_publication_proof_stores_no_answer(
    writes: SimpleNamespace, shape: Any, stored: bool
) -> None:
    """Fails when a keyed call stores its answer while a proof of a mirrored copy stands
    in its open publication group or, with none open, on the request's tail; or when a
    proof of a group left without a commit, a discarded proof or an earlier batch entry's
    committed proof stops the store. The audit row is written in every shape."""
    _keyed_rows(shape, elapsed_ms=1)
    assert sorted(writes.rows) == (["audit", "idem"] if stored else ["audit"])


def test_a_call_over_its_budget_that_kept_a_proof_writes_its_budget_row(
    writes: SimpleNamespace,
) -> None:
    """Fails when the proof that stops the store of a keyed call's answer also stops the
    budget row or the audit row of a call that ran past its budget."""
    _keyed_rows(_on_the_tail, elapsed_ms=500)
    assert sorted(writes.rows) == ["audit", "budget"]


def _keyed_rows(shape: Any, *, elapsed_ms: int) -> None:
    """The rows after the handler of one keyed call that took `elapsed_ms` against a
    budget of 10 ms, written inside `shape` under a request tail."""

    async def rows() -> None:
        await post_rows.post_handler_rows(
            _op(),
            transport="mcp",
            request_id="r",
            org="o",
            namespace="n",
            agent="a",
            actor="human:x",
            input_obj=SimpleNamespace(model_dump=lambda mode: {"org": "o"}),
            elapsed_ms=elapsed_ms,
            response_body={"ok": True},
            idem=(idempotency.Scope(key="k", org="o", subject="x"), "h"),
            replay_headers={},
        )

    async def app(scope: Any, receive: Any, send: Any) -> None:
        await shape(rows)

    async def send(message: Any) -> None:
        return None

    asyncio.run(request_tail.RequestTailMiddleware(app)({"type": "http"}, None, send))
