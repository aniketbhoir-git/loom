"""A write of new served text under a key a required regression suite covers is refused
at the commit boundary of both storage authorities until the suite holds satisfied
checks for that text; a write that serves no new text is never held."""

from __future__ import annotations

import ast
import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from clickhouse_connect.driver.exceptions import DatabaseError

from server.core.ch import sequential_reads_active
from server.core.errors import (
    BackendUnavailableError,
    ChecksRequiredError,
    LoomServerError,
    error_class,
)
from server.core.hashing import sha256_value
from server.core.naming import shadow_of
from server.knowledge.app import suite_checks
from server.knowledge.domain.suite_pins import Current
from server.memory import store
from server.memory.app import suite_holds, update
from server.memory.domain import suite_gate as gate
from server.memory.domain.admission import admit, other_names
from server.memory.domain.labels import Pair
from server.memory.domain.suite_gate import Check, Held, SuiteAnswer
from server.memory.store import early_admission, refusals, review_gate, write_fence
from server.memory.store import suite_gate as gate_read
from server.memory.store.rows import MemoryRow, identity_key
from tests.unit.test_memory_admission_point import PG_MEMORY, WRITE_FENCE, calls, function
from tests.unit.test_memory_verify import RULE_OFF, _row

ROOT = Path(__file__).resolve().parents[2]
REFUSALS = ROOT / "server/memory/store/refusals.py"
_OLD, _NEW = "Tue and Thu only; never Friday.", "Any weekday before noon."
_SUITE, _REVISION = "deploys", 3


def _next(head: MemoryRow, **over: Any) -> dict[str, Any]:
    """The version row a writer inserts over `head`."""
    return store.build_memory_version_row(head, version=head.version + 1, **over)


def _heads(*rows: MemoryRow) -> dict[Any, Any]:
    return {identity_key(r): r for r in rows}


def _answer(*rows: Any, state: str | None = "missing", narrowed: bool = False) -> SuiteAnswer:
    """An answer for each row's content: covered by the required suite in `state`, or
    by no required suite when `state` is None."""
    asked = [gate._pair(r) for r in rows]
    checks = (
        {}
        if state is None
        else {p: Check(_SUITE, _REVISION, state, passed=1, failed=2) for p in asked}
    )
    return SuiteAnswer(frozenset(asked), checks, narrowed)


def _held(key: str = "deploy_window", *, high: bool = False, state: str = "failed") -> Held:
    return Held(
        memory_key=key,
        suite=_SUITE,
        revision=_REVISION,
        state=state,
        passed=1,
        failed=2,
        unavailable=0,
        content_sha256="c" * 64,
        high=high,
        identity=("o", "ns", "a", "-", "-", key),
    )


class _CH:
    def __init__(self) -> None:
        self.rows: list[Any] = []

    async def insert(self, table: str, rows: list[Any], **kwargs: Any) -> None:
        self.rows.extend(rows)

    async def query_all(self, *_a: Any, **_k: Any) -> list[Any]:
        return []  # no deletion refuses the value

    async def query_one(self, *_a: Any, **_k: Any) -> None:
        return None


def _reads(monkeypatch: pytest.MonkeyPatch, head: MemoryRow) -> None:
    async def heads(*args: Any, **kwargs: Any) -> dict[Any, Any]:
        return _heads(head)

    monkeypatch.setattr(write_fence, "memory_rows_by_identity_keys", heads)


# ---------------------------------------------------------------- what is held


def test_new_served_content_under_a_required_key_is_held() -> None:
    """Fails when the admission skips the suite check, or holds text the suite's checks
    are satisfied for."""
    head = _row(value=_OLD)
    new = _next(head, value=_NEW)
    with pytest.raises(ChecksRequiredError) as refused:
        admit(
            [new],
            _heads(head),
            writer="human:test",
            rules=RULE_OFF,
            protection=frozenset(),
            suite=_answer(new, state="missing"),
        )
    assert [h.memory_key for h in refused.value.held] == ["deploy_window"]
    assert refused.value.held[0].content_sha256 == sha256_value(_NEW)
    assert refused.value.status_code == 409 and refused.value.code == "CHECKS_REQUIRED"
    admit(
        [new],
        _heads(head),
        writer="human:test",
        rules=RULE_OFF,
        protection=frozenset(),
        suite=_answer(new, state="satisfied"),
    )


@pytest.mark.parametrize("over", [{"pinned": 1}, {"tags": ["reviewed"]}, {"status": "conflicted"}])
def test_the_same_served_content_passes_whatever_the_read_answered(over: dict[str, Any]) -> None:
    """Fails when a pin, a tag or a status change between two served statuses is held,
    or refused on an answer that names no pair: none writes new served text."""
    head = _row(value=_OLD)
    same = _next(head, **over)
    admit(
        [same],
        _heads(head),
        writer="human:test",
        rules=RULE_OFF,
        protection=frozenset(),
        suite=_answer(same, state="failed"),
    )
    admit(
        [same],
        _heads(head),
        writer="human:test",
        rules=RULE_OFF,
        protection=frozenset(),
        suite=SuiteAnswer(),
    )


def test_an_answered_uncovered_key_is_written() -> None:
    head = _row(value=_OLD)
    new = _next(head, value=_NEW)
    admit(
        [new],
        _heads(head),
        writer="human:test",
        rules=RULE_OFF,
        protection=frozenset(),
        suite=_answer(new, state=None),
    )


def test_a_candidate_the_read_did_not_answer_refuses() -> None:
    """Fails when new served text is written on an answer that does not name it: a
    commit path that made no read would write unchecked."""
    head = _row(value=_OLD)
    new = _next(head, value=_NEW)
    with pytest.raises(BackendUnavailableError, match="could not be read; nothing was written"):
        admit(
            [new],
            _heads(head),
            writer="human:test",
            rules=RULE_OFF,
            protection=frozenset(),
            suite=SuiteAnswer(),
        )
    first = store.build_memory_version_row(_row(memory_key="fresh", value=_NEW))
    with pytest.raises(BackendUnavailableError):
        admit(
            [first],
            {},
            writer="human:test",
            rules=RULE_OFF,
            protection=frozenset(),
            suite=SuiteAnswer(),
        )


@pytest.mark.suite_gate
async def test_an_unwired_reader_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails when a process that never wired the reader writes new served text."""
    head = _row(value=_OLD)
    _reads(monkeypatch, head)
    monkeypatch.setattr(gate_read, "_reader", None)
    ch = _CH()
    with pytest.raises(BackendUnavailableError):
        await store.insert_memory_versions([_next(head, value=_NEW)], ch=ch)
    assert ch.rows == []


@pytest.mark.suite_gate
async def test_a_commit_reads_the_suites_through_the_client_it_writes_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when a commit given a client reads the suites through another: where the
    process's own client is not connected, every write of new text would be refused."""
    head = _row(value=_OLD)
    _reads(monkeypatch, head)
    given: list[Any] = []

    async def _reader(org: str, namespace: str, pairs: Any, ch: Any) -> SuiteAnswer:
        given.append(ch)
        return SuiteAnswer(frozenset((org, namespace, k, sha) for k, sha in pairs))

    monkeypatch.setattr(gate_read, "_reader", _reader)
    ch = _CH()
    await store.insert_memory_versions([_next(head, value=_NEW)], ch=ch)
    assert given == [ch] and len(ch.rows) == 1


@pytest.mark.suite_gate
async def test_the_wired_reader_reads_through_the_client_it_is_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when the reader `server.wiring` installs, or `read_required` behind it, drops
    the client a commit hands it: the suites would be read through the process's own."""
    given: list[Any] = []

    async def _for_keys(org: str, namespace: str, contents: Any, **kw: Any) -> dict[Any, Any]:
        given.append(kw.get("ch"))
        return {}

    monkeypatch.setattr(suite_holds.suite_checks, "for_keys", _for_keys)
    commit_client = object()
    assert gate_read._reader is not None
    await gate_read._reader("o", "ns", [("deploy_window", "a" * 64)], commit_client)  # type: ignore[arg-type]
    assert given == [commit_client]


@pytest.mark.suite_gate
async def test_a_read_that_raises_refuses_new_content_and_writes_a_pin(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails when a failed read of the suites lets new served text through, fails a
    write that holds none, or is logged without the code of what failed."""
    head = _row(value=_OLD)
    _reads(monkeypatch, head)

    async def _down(*_a: Any) -> SuiteAnswer:
        raise DatabaseError("Code: 159. DB::Exception: Timeout exceeded: Tue and Thu only")

    monkeypatch.setattr(gate_read, "_reader", _down)
    ch = _CH()
    with (
        caplog.at_level(logging.WARNING, logger="loom.memory.suite_gate"),
        pytest.raises(BackendUnavailableError),
    ):
        await store.insert_memory_versions([_next(head, value=_NEW)], ch=ch)
    assert ch.rows == []
    # The log names what failed, and never the error's text, which may quote a value.
    assert [r.getMessage() for r in caplog.records] == [
        "required-suite read failed for o/ns: DatabaseError code 159"
    ]
    pin = _next(head, pinned=1)
    await store.insert_memory_versions([pin], ch=ch)
    assert ch.rows == [pin]


def test_a_tombstone_a_rejection_and_a_proposal_are_never_held() -> None:
    """Fails when a row that serves nothing is checked, or makes a read."""
    head = _row(value=_OLD)
    now = datetime.now(UTC).replace(tzinfo=None)
    tombstone = _next(head, value=_NEW, tombstoned_at=now)
    rejected = _next(head, value=_NEW, status="rejected")
    redacted = _next(head, value=_NEW, redacted_at=now)
    proposal = store.build_memory_version_row(
        _row(memory_key="fresh", value=_NEW), status="proposed", requires_review=1
    )
    for row in (tombstone, rejected, redacted, proposal):
        assert gate.pairs([row]) == []
        heads = {} if row is proposal else _heads(head)
        admit(
            [row],
            heads,
            writer="human:test",
            rules=RULE_OFF,
            protection=frozenset(),
            suite=SuiteAnswer(),
        )


@pytest.mark.parametrize("status", ["duplicate", "superseded"])
def test_a_row_made_served_from_a_status_that_is_not_served_is_checked(status: str) -> None:
    """Fails when the same text as the head is passed although the head serves nothing:
    a duplicate made active and a superseded row restored serve text nobody is served."""
    head = _row(value=_OLD, status=status)
    served_again = _next(head, status="active")
    with pytest.raises(ChecksRequiredError):
        admit(
            [served_again],
            _heads(head),
            writer="human:test",
            rules=RULE_OFF,
            protection=frozenset(),
            suite=_answer(served_again),
        )
    gone = _row(value=_OLD, tombstoned_at=datetime.now(UTC).replace(tzinfo=None))
    restored = _next(gone, tombstoned_at=None)
    with pytest.raises(ChecksRequiredError):
        admit(
            [restored],
            _heads(gone),
            writer="human:test",
            rules=RULE_OFF,
            protection=frozenset(),
            suite=_answer(restored),
        )


def test_only_the_newest_row_of_a_key_in_a_batch_is_checked() -> None:
    """Fails when a version of a batch that never becomes the head is held, or when
    the head of the batch is skipped because an older version passed."""
    head = _row(value=_OLD)
    older = _next(head, value=_NEW)
    newer = store.build_memory_version_row(
        head,
        version=head.version + 2,
        value=_NEW,
        tombstoned_at=datetime.now(UTC).replace(tzinfo=None),
    )
    admit(
        [older, newer],
        _heads(head),
        writer="human:test",
        rules=RULE_OFF,
        protection=frozenset(),
        suite=_answer(older),
    )
    assert gate.pairs(gate.newest([older, newer])) == []
    served_last = store.build_memory_version_row(head, version=head.version + 3, value=_NEW)
    with pytest.raises(ChecksRequiredError) as refused:
        admit(
            [newer, served_last, older],
            _heads(head),
            writer="human:test",
            rules=RULE_OFF,
            protection=frozenset(),
            suite=_answer(served_last),
        )
    assert len(refused.value.held) == 1


def test_the_hash_is_the_served_one_for_a_value_with_a_null_field() -> None:
    """Fails when the check asks about the stored `content_sha256` column: result sets
    are recorded under the hash of the value a reader is served."""
    value = {"window": "weekdays", "until": None}
    head = _row(value=_OLD)
    new = _next(head, value=value, content_sha256="f" * 64)
    served = sha256_value(value)
    assert served != new["content_sha256"]
    assert [p[3] for p in gate.pairs([new])] == [served]
    by_column = ("o", "ns", "deploy_window", "f" * 64)
    wrong = SuiteAnswer(frozenset({by_column}), {by_column: Check(_SUITE, _REVISION, "satisfied")})
    with pytest.raises(BackendUnavailableError):
        admit(
            [new],
            _heads(head),
            writer="human:test",
            rules=RULE_OFF,
            protection=frozenset(),
            suite=wrong,
        )
    admit(
        [new],
        _heads(head),
        writer="human:test",
        rules=RULE_OFF,
        protection=frozenset(),
        suite=_answer(new, state="satisfied"),
    )
    # A head read as a MemoryRow hashes its value the same way.
    assert gate.served_hash(_row(value=value)) == served


def test_the_suite_check_runs_after_the_review_permit() -> None:
    """Fails when a row both checks refuse answers the suite's 409: the order is the
    permit first."""
    head = _row(status="proposed", requires_review=True, value=_OLD)
    activated = _next(head, status="active", value=_NEW)
    with pytest.raises(PermissionError, match="independent human administrator"):
        admit(
            [activated],
            _heads(head),
            writer="human:test",
            rules=RULE_OFF,
            protection=frozenset(),
            suite=_answer(activated),
        )


# ---------------------------------------------------------------- where it is read


def _with_holding(node: ast.AsyncFunctionDef, call: str) -> ast.AsyncWith:
    """The `async with` of `node` whose context expression calls `call`."""
    for n in ast.walk(node):
        if isinstance(n, ast.AsyncWith) and any(calls(i.context_expr, call) for i in n.items):
            return n
    raise AssertionError(f"{node.name} holds no `async with` over {call}")


@pytest.mark.parametrize(
    ("path", "name", "section"),
    [(WRITE_FENCE, "checked_write", "fenced_many"), (PG_MEMORY, "commit_versions", "transaction")],
)
def test_both_commit_functions_read_before_their_commit_section_and_pass_the_answer(
    path: Path, name: str, section: str
) -> None:
    """Fails when the read of the suites moves inside the fences or the transaction, or
    when the admission is no longer handed the answer of that read."""
    fn = function(path, name)
    held = _with_holding(fn, section)
    (read,) = calls(fn, "read")
    assert isinstance(read.func, ast.Attribute) and ast.unparse(read.func) == "suite_gate.read"
    assert read.lineno < held.lineno, "the suites are read inside the commit section"
    assigned = next(
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Await) and n.value.value is read
    )
    (target,) = assigned.targets
    (admission,) = calls(held, "admit")
    passed = {k.arg: ast.unparse(k.value) for k in admission.keywords}
    assert set(passed) == {"writer", "rules", "protection", "suite"}
    assert passed["suite"] == ast.unparse(target)


@pytest.mark.suite_gate
async def test_the_suite_read_is_sequential(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails when the reader stops reading under `sequential_reads()`: a replica behind
    the one that published a requirement would write unchecked."""
    seen: dict[str, Any] = {}

    async def _for_keys(org: str, namespace: str, contents: Any, **kw: Any) -> dict[Any, Any]:
        seen.update(sequential=sequential_reads_active(), required_only=kw.get("required_only"))
        return {
            ("deploy_window", "a" * 64): suite_checks.Checks(
                _SUITE, _REVISION, "failed", 1, 2, 0, True
            )
        }

    monkeypatch.setattr(suite_holds.suite_checks, "for_keys", _for_keys)
    asked = [("deploy_window", "a" * 64), ("other", "b" * 64)]
    answer = await suite_holds.read_required("o", "ns", asked, ch=None)
    assert seen == {"sequential": True, "required_only": True}
    assert not sequential_reads_active()
    assert answer.answered == {("o", "ns", k, sha) for k, sha in asked}
    assert answer.checks == {
        ("o", "ns", "deploy_window", "a" * 64): Check(_SUITE, _REVISION, "failed", 1, 2, 0)
    }
    assert answer.narrowed is False


async def test_required_only_reads_no_counts_for_a_key_no_required_suite_covers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when a write under a key no required suite covers pays the counts read, or
    is answered with the checks of a suite that is not required."""
    counted: list[list[str]] = []

    async def _selections(*_a: Any, **_k: Any) -> list[dict[str, Any]]:
        return [
            {
                "suite": "advisory",
                "revision": 2,
                "required": 0,
                "memory_keys": ["notes/style"],
                "memory_key_prefixes": [],
            },
            {
                "suite": _SUITE,
                "revision": _REVISION,
                "required": 1,
                "memory_keys": [],
                "memory_key_prefixes": ["deploy/"],
            },
        ]

    async def _counts(_org: str, _ns: str, keys: Any, **_k: Any) -> list[dict[str, Any]]:
        counted.append(sorted(keys))
        return []

    async def _no_pins(*_a: Any, **_k: Any) -> dict[str, list[str]]:
        return {}

    monkeypatch.setattr(suite_checks.suite_stores.suites_repo, "selections", _selections)
    monkeypatch.setattr(suite_checks.suite_stores.suites_repo, "pinned_cases", _no_pins)
    monkeypatch.setattr(suite_checks.suite_stores.suite_results, "newest_counts", _counts)
    sha = "a" * 64
    uncovered = [("notes/style", sha), ("free", sha)]
    assert await suite_checks.for_keys("o", "ns", uncovered, required_only=True) == {}
    assert counted == []
    read = await suite_checks.for_keys(
        "o", "ns", [*uncovered, ("deploy/window", sha)], required_only=True
    )
    assert counted == [["deploy/window"]]
    assert set(read) == {("deploy/window", sha)} and read[("deploy/window", sha)].required
    # Without it the advisory suite's checks are read, as a listing shows them.
    assert set(await suite_checks.for_keys("o", "ns", uncovered)) == {("notes/style", sha)}


async def test_a_derived_shadow_answers_to_the_suites_of_its_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when a row stored in a derived shadow, which has no suite of its own, is asked
    about there: the required suite of the target would not hold it."""
    read: list[tuple[str, str]] = []

    async def _selections(_org: str, namespace: str, **_k: Any) -> list[dict[str, Any]]:
        read.append(("selections", namespace))
        cover = {"memory_keys": ["deploy_window"], "memory_key_prefixes": []}
        return [{"suite": _SUITE, "revision": _REVISION, "required": 1, **cover}]

    async def _counts(_org: str, namespace: str, *_a: Any, **_k: Any) -> list[dict[str, Any]]:
        read.append(("counts", namespace))
        return []

    async def _no_pins(_org: str, namespace: str, *_a: Any, **_k: Any) -> dict[str, list[str]]:
        read.append(("pins", namespace))
        return {}

    monkeypatch.setattr(suite_checks.suite_stores.suites_repo, "selections", _selections)
    monkeypatch.setattr(suite_checks.suite_stores.suites_repo, "pinned_cases", _no_pins)
    monkeypatch.setattr(suite_checks.suite_stores.suite_results, "newest_counts", _counts)
    shadow, pair = shadow_of("ns"), ("deploy_window", "a" * 64)
    answer = await suite_holds.read_required("o", shadow, [pair], ch=None)
    assert answer.answered == {("o", shadow, *pair)}, "asked under the name the row has"
    assert answer.checks[("o", shadow, *pair)].state == "missing"
    assert read == [("selections", "ns"), ("pins", "ns"), ("counts", "ns")]


def test_a_labelled_row_that_says_what_its_target_serves_is_not_held() -> None:
    """Fails when a labelled pin or restatement, stored in the derived shadow, is held for the
    text its key serves in the target already; or when the target's head is read for a row the
    suites pass, or for one of the target itself."""
    head = _row(value=_OLD)
    label = {"namespace": shadow_of(head.namespace), "input_namespaces": ["elsewhere"]}
    same, new = _next(head, pinned=1, **label), _next(head, value=_NEW, **label)

    def judged(row: dict[str, Any], *heads: MemoryRow, state: str | None = "missing") -> bool:
        answer = _answer(row, state=state)
        listed, unanswered = gate.held([row], _heads(*heads), answer)
        assert not unanswered
        return bool(listed)

    assert not judged(same, head) and judged(same) and judged(new, head)
    # The reverse is new text: the target's readers may not read the shadow's.
    apart = _row(value=_NEW, **label)
    assert judged(_next(head, value=_NEW), head, apart)

    def beside(row: dict[str, Any], answer: SuiteAnswer) -> list[Any]:
        return other_names([row], {}, frozenset(), answer)

    for held_by in (_answer(same), SuiteAnswer()):
        assert beside(same, held_by) == [identity_key(head)]
    for passed in ("satisfied", None):
        assert beside(same, _answer(same, state=passed)) == []
    unlabelled = _next(head, value=_NEW)
    assert beside(unlabelled, _answer(unlabelled)) == []


@pytest.mark.suite_gate
async def test_a_text_a_hidden_version_holds_is_refused_as_any_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when a write that repeats a version its request is not served passes, which would
    tell the writer that text; or when one that repeats a served version is refused, or a
    write of another text costs a read of the suites."""
    label = {"namespace": shadow_of("ns"), "input_namespaces": ["elsewhere"]}
    hidden = _row(value=_NEW, **label)
    row = _next(_row(value=_OLD), value=_NEW, **{**label, "input_namespaces": ["another"]})
    asked: list[str] = []

    async def reader(org: str, namespace: str, pairs: Any, _ch: Any) -> SuiteAnswer:
        asked.append(namespace)
        return _answer(row)

    async def rules_for(*_a: Any, **_k: Any) -> review_gate.CommitRules:
        return review_gate.CommitRules(RULE_OFF, frozenset())

    monkeypatch.setattr(gate_read, "_reader", reader)
    heads = [hidden]

    async def read(*_a: Any, **_k: Any) -> dict[Any, Any]:
        return _heads(*heads)

    monkeypatch.setattr(review_gate, "rules_for", rules_for)
    monkeypatch.setattr(early_admission, "memory_rows_by_identity_keys", read)
    with pytest.raises(ChecksRequiredError):
        await early_admission.refuse_hidden_text(row, Pair(None, (hidden,), (hidden,)))
    assert asked == [shadow_of("ns")]
    told = _row(value=_NEW)
    heads.append(told)
    await early_admission.refuse_hidden_text(row, Pair(told, (hidden,), (told, hidden)))
    asked.clear()
    await early_admission.refuse_hidden_text(row, Pair(None, (_row(**label),), (hidden,)))
    await early_admission.refuse_hidden_text(row, Pair(hidden, (), (hidden,)))
    assert asked == []


_PROPOSED = {"status": "proposed", "requires_review": True}
_VERIFIED = {
    "verified_by": "human:ann@acme.com",
    "verified_at": datetime(2026, 1, 1),
    "verified_sha256": sha256_value(_NEW),
}


@pytest.mark.suite_gate
@pytest.mark.parametrize("written", ["ns", shadow_of("ns")])
@pytest.mark.parametrize("held", ["ns", shadow_of("ns")])
@pytest.mark.parametrize("proposal", [None, "live", "deleted"])
@pytest.mark.parametrize(
    "columns",
    [
        {},
        {"agent": ""},
        {"user_id": ""},
        _PROPOSED,
        _VERIFIED,
        _VERIFIED | {"agent": ""},
        {**_PROPOSED, **_VERIFIED},
    ],
)
async def test_a_hidden_versions_text_is_refused_as_its_commit_refuses_another_text(
    monkeypatch: pytest.MonkeyPatch,
    written: str,
    held: str,
    proposal: str | None,
    columns: dict[str, Any],
) -> None:
    """Fails when a write that repeats a version its request is not served is refused
    otherwise than another text is: the difference would tell the text. The version is held
    under either name of the key, the write is stored under either, and the key's other head
    may be a proposal, a deleted one included."""
    hidden = _row(namespace=held, value=_NEW, **columns)
    heads = [hidden]
    if proposal:
        gone = None if proposal == "live" else datetime(2026, 1, 1)
        name = "ns" if held != "ns" else shadow_of("ns")
        other = {"agent": hidden.agent, "user_id": hidden.user_id, "tombstoned_at": gone}
        heads.append(_row(namespace=name, value="Later.", **other, **_PROPOSED))
    row = {"namespace": written, "status": "active", "requires_review": False}
    row |= {"verified_by": "", "verified_at": None, "verified_sha256": ""}
    repeats, another = (_next(hidden, value=v, **row) for v in (_NEW, _OLD))
    protection = frozenset({("o", "ns")})

    async def reader(org: str, namespace: str, pairs: Any, _ch: Any) -> SuiteAnswer:
        return _answer(repeats)

    async def rules_for(*_a: Any, **_k: Any) -> review_gate.CommitRules:
        return review_gate.CommitRules(RULE_OFF, protection)

    async def read(keys: Any, **kwargs: Any) -> dict[Any, Any]:
        assert kwargs["sequential"] and kwargs["include_tombstoned"]
        return {k: h for k, h in _heads(*heads).items() if k in keys}

    monkeypatch.setattr(gate_read, "_reader", reader)
    monkeypatch.setattr(review_gate, "rules_for", rules_for)
    monkeypatch.setattr(early_admission, "memory_rows_by_identity_keys", read)
    suite = _answer(another)
    asked = [identity_key(another), *other_names([another], RULE_OFF, protection, suite)]
    with pytest.raises(LoomServerError) as commit:
        admit(
            [another],
            {k: h for k, h in _heads(*heads).items() if k in asked},
            writer=review_gate.writer(),
            rules=RULE_OFF,
            protection=protection,
            suite=suite,
        )
    live = tuple(h for h in heads if h.tombstoned_at is None)
    with pytest.raises(LoomServerError) as early:
        await early_admission.refuse_hidden_text(repeats, Pair(None, live, live))
    assert type(early.value) is type(commit.value)
    assert early.value.message.replace(sha256_value(_NEW), "") == commit.value.message.replace(
        sha256_value(_OLD), ""
    )


@pytest.mark.suite_gate
async def test_a_revision_to_a_hidden_versions_text_is_refused_as_any_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when an update of a labelled row to the text its target holds, which the caller is
    not served, passes where another text is held; or when an update that changes no text, or
    of a row of the target, reads the key's other version."""
    hidden = _row(value=_NEW)
    labelled = _row(namespace=shadow_of("ns"), value=_OLD)
    read: list[str] = []

    async def key_pair(identity: Any, memory_key: str, **_: Any) -> Pair[MemoryRow]:
        read.append(memory_key)
        return Pair(labelled, (hidden,), (labelled, hidden))

    async def reader(org: str, namespace: str, pairs: Any, _ch: Any) -> SuiteAnswer:
        return _answer(_next(labelled, value=_NEW))

    async def rules_for(*_a: Any, **_k: Any) -> review_gate.CommitRules:
        return review_gate.CommitRules(RULE_OFF, frozenset())

    async def heads(*_a: Any, **_k: Any) -> dict[Any, Any]:
        return _heads(labelled, hidden)

    monkeypatch.setattr(update.labels, "key_pair", key_pair)
    monkeypatch.setattr(gate_read, "_reader", reader)
    monkeypatch.setattr(review_gate, "rules_for", rules_for)
    monkeypatch.setattr(early_admission, "memory_rows_by_identity_keys", heads)
    for existing, value in ((labelled, _OLD), (hidden, _OLD)):
        await update.refuse_hidden_text(existing, _next(existing, value=value), ch=None)
    assert read == []
    unserved = labelled.model_copy(update={"value": _NEW, "status": "duplicate"})
    for existing in (labelled, unserved):
        with pytest.raises(ChecksRequiredError):
            again = _next(existing, value=_NEW, status="active")
            await update.refuse_hidden_text(existing, again, ch=None)


async def test_the_store_reads_once_a_namespace_and_never_for_a_batch_that_serves_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when a batch of tombstones reads the suites, or a batch over two
    namespaces is asked in one read scoped to neither."""
    asked: list[tuple[str, str, list[tuple[str, str]]]] = []

    async def _reader(org: str, namespace: str, pairs: Any, _ch: Any) -> SuiteAnswer:
        asked.append((org, namespace, list(pairs)))
        return SuiteAnswer(frozenset((org, namespace, k, sha) for k, sha in pairs))

    monkeypatch.setattr(gate_read, "_reader", _reader)
    now = datetime.now(UTC).replace(tzinfo=None)
    assert await gate_read.read([_next(_row(), tombstoned_at=now)], None) == SuiteAnswer()
    assert asked == []
    here = _next(_row(value=_NEW))
    there = _next(_row(namespace="other", value=_NEW))
    answer = await gate_read.read([here, there], None)
    assert asked == [
        ("o", "ns", [("deploy_window", sha256_value(_NEW))]),
        ("o", "other", [("deploy_window", sha256_value(_NEW))]),
    ]
    assert answer.answered == set(gate.pairs([here, there]))


# ---------------------------------------------------------------- the refusal


def test_the_wire_detail_lists_50_keys_and_the_error_holds_them_all() -> None:
    """Fails when the served detail grows with the batch, or the error drops the
    entries past the served ones, which a batch handler reads."""
    error = ChecksRequiredError([_held(f"k{n}") for n in range(60)])
    detail = error.to_detail()
    assert len(detail["held"]) == 50 and detail["held_total"] == 60
    assert [h["memory_key"] for h in detail["held"]] == [f"k{n}" for n in range(50)]
    assert len(error.held) == 60
    assert detail["message"].startswith("'k0' is held by")
    assert detail["message"].endswith("; 59 more keys are held.")
    assert error_class(error.code, error.status_code) == ("input", False)


def test_a_narrowed_token_gets_no_state_and_no_counts() -> None:
    """Fails when a token narrowed below the namespace reads what the suite's checks
    say about a text."""
    detail = ChecksRequiredError([_held()], narrowed=True).to_detail()
    assert detail["held"] == [
        {
            "memory_key": "deploy_window",
            "suite": _SUITE,
            "revision": _REVISION,
            "state": "",
            "content_sha256": "c" * 64,
        }
    ]
    assert f"(revision {_REVISION})" in detail["message"]
    assert "failed" not in detail["message"]


def test_a_held_entry_serves_its_drifted_cases_beside_the_counts() -> None:
    """Fails when the cases left out because their pinned evidence changed are lost
    between the suite's check and the refusal."""
    check = Check(_SUITE, _REVISION, "missing", passed=3, drifted=2)
    held = gate.hold(("o", "ns", "deploy_window", "c" * 64), check, high=False, identity=())
    (entry,) = ChecksRequiredError([held]).to_detail()["held"]
    assert (entry["state"], entry["passed"], entry["failed"], entry["drifted"]) == (
        "missing",
        3,
        0,
        2,
    )


def test_a_drifted_hold_names_the_re_pin_before_the_results() -> None:
    """Fails when a write held on drifted cases asks for results alone: a submit cannot
    clear drift, so the same write sent again would be held again. Without drift, and
    for a token served no counts, the message asks for results alone."""
    pair = ("o", "ns", "deploy_window", "c" * 64)
    drifted = Check(_SUITE, _REVISION, "missing", passed=3, drifted=2)
    held = gate.hold(pair, drifted, high=False, identity=())
    assert ChecksRequiredError([held]).message == (
        "'deploy_window' is held by required regression suite 'deploys' (revision 3, "
        "missing): 2 cases drifted: the pinned evidence changed or is gone; an administrator "
        "of the namespace pins the current evidence (Pin current evidence on the Regression "
        "suites page, or `loom suites show deploys --namespace <namespace> --out "
        "suite.json`, then `loom suites publish suite.json --namespace <namespace> --repin "
        "--apply`, with any pin whose evidence is gone, or its case, removed from "
        "suite.json first), then records passing results at the new revision for content "
        f"hash {'c' * 64} with knowledge.suites.submit_results, then send the same write "
        "again."
    )
    high = gate.hold(pair, Check(_SUITE, _REVISION, "missing", drifted=1), high=True, identity=())
    message = ChecksRequiredError([high]).message
    assert message.startswith(
        "'deploy_window' is held by required regression suite 'deploys' (revision 3, "
        "missing): 1 case drifted: the pinned evidence changed or is gone; read the row "
        "with memory.get_by_id for its content hash; an administrator of the namespace pins "
        "the current evidence ("
    )
    assert message.endswith(
        "removed from suite.json first), then records passing results at the new revision "
        "for it with knowledge.suites.submit_results, then send the same write again."
    )
    # The re-pin is worded as the administrator's step, never as the writer's.
    assert "Pin the current evidence" not in message and "; then " not in message
    narrowed = ChecksRequiredError([held], narrowed=True).message
    undrifted = gate.hold(pair, Check(_SUITE, _REVISION, "missing"), high=False, identity=())
    for message in (narrowed, ChecksRequiredError([undrifted]).message):
        assert "drifted" not in message and "new revision" not in message
        assert message.endswith(
            f"records passing results for content hash {'c' * 64} with "
            "knowledge.suites.submit_results, then send the same write again."
        )


@pytest.mark.suite_gate
async def test_a_write_whose_only_passing_set_has_a_drifted_case_is_held_naming_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when the write gate counts the outcome of a case whose pinned evidence
    changed, and so writes on a set that is no evidence, or holds the write without
    naming the drifted case."""
    head = _row(value=_OLD)
    new = _next(head, value=_NEW)
    org, ns, key, sha = gate._pair(new)
    pin = {"kind": "memory_version", "namespace": "", "key": "deploy/freeze", "path": ""}
    pinned = {"case_id": "c-1", "pins": [{**pin, "revision": "7", "digest": "1" * 64}]}

    async def _selections(*_a: Any, **_k: Any) -> list[dict[str, Any]]:
        return [
            {
                "suite": _SUITE,
                "revision": _REVISION,
                "required": 1,
                "memory_keys": [key],
                "memory_key_prefixes": [],
            }
        ]

    async def _pinned(_org: str, _ns: str, revisions: Any, **_k: Any) -> dict[str, list[str]]:
        assert revisions == {_SUITE: _REVISION}
        return {_SUITE: [json.dumps(pinned)]}

    async def _counts(_org: str, _ns: str, keys: Any, *, cases: bool, **_k: Any) -> list[Any]:
        assert cases is True  # a covering case drifted: the counts read takes the case ids
        group = {"memory_key": key, "suite": _SUITE, "content_sha256": sha, "sets": 1}
        outcomes = {"case_ids": ["c-1", "c-2"], "candidate": ["pass", "pass"]}
        counts = {"passed": 2, "failed": 0, "unavailable": 0}
        return [{**group, "suite_revision": _REVISION, **outcomes, **counts}]

    async def _changed(org: str, namespace: str, keys: list[str]) -> dict[str, Current]:
        return {"deploy/freeze": Current("8", "2" * 64)}

    monkeypatch.setattr(suite_checks.suite_stores.suites_repo, "selections", _selections)
    monkeypatch.setattr(suite_checks.suite_stores.suites_repo, "pinned_cases", _pinned)
    monkeypatch.setattr(suite_checks.suite_stores.suite_results, "newest_counts", _counts)
    monkeypatch.setattr(suite_checks.suite_pins, "_READS", {"memory_version": _changed})
    answer = await suite_holds.read_required(org, ns, [(key, sha)], ch=None)
    with pytest.raises(ChecksRequiredError) as refused:
        admit(
            [new],
            _heads(head),
            writer="human:test",
            rules=RULE_OFF,
            protection=frozenset(),
            suite=answer,
        )
    (entry,) = refused.value.to_detail()["held"]
    assert (entry["state"], entry["passed"], entry["failed"], entry["drifted"]) == (
        "missing",
        1,
        0,
        1,
    )
    assert "(revision 3, missing): 1 case drifted: " in refused.value.message
    assert "records passing results at the new revision for content hash" in refused.value.message


def test_a_high_row_the_request_did_not_carry_names_no_hash() -> None:
    """Fails when the hash of a `high` row is served to a request that named a row and
    not its value."""
    error = ChecksRequiredError([_held(high=True)])
    detail = error.to_detail()
    assert detail["held"][0]["content_sha256"] == ""
    assert "c" * 64 not in detail["message"]
    assert "read the row with memory.get_by_id for its content hash" in detail["message"]
    carried = error.mark_value_carried().to_detail()
    assert carried["held"][0]["content_sha256"] == "c" * 64
    assert f"content hash {'c' * 64}" in carried["message"]
    assert str(error) == carried["message"]


async def test_a_move_of_a_high_row_names_no_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails when a move, whose request names a row, keeps the value-carried mark its
    destination write set."""
    from server.memory.api.models_move import MemoryMoveInput
    from server.memory.app import move as mv

    source = _row(sensitivity="high")

    async def _load(_input: Any) -> MemoryRow:
        return source

    async def _set(_input: Any) -> Any:
        raise ChecksRequiredError([_held("moved", high=True)]).mark_value_carried()

    async def _no_edges(*_: Any) -> Any:
        return mv._EdgeMove()

    monkeypatch.setattr(mv, "_load_source", _load)
    monkeypatch.setattr(mv, "_edge_move", _no_edges)
    monkeypatch.setattr(mv.write_mod, "handle_memory_set", _set)
    with pytest.raises(ChecksRequiredError) as refused:
        await mv.handle_memory_move(
            MemoryMoveInput(
                org="o",
                namespace="ns",
                agent=source.agent,
                from_key=source.memory_key,
                to_key="moved",
            )
        )
    assert refused.value.to_detail()["held"][0]["content_sha256"] == ""


async def test_a_restore_of_a_high_row_names_the_read_that_serves_a_deleted_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when a held restore of a `high` row points its writer at `memory.get_by_id`,
    which answers nothing for a key with no live row, or serves the hash to a request
    that named a key and not its value."""
    from server.memory.api.models_crud import MemoryRestoreInput
    from server.memory.app import restore

    head = _row(sensitivity="high")

    async def _refused(*_a: Any, **_k: Any) -> Any:
        raise ChecksRequiredError([_held(high=True)])

    async def _mirror() -> None:
        raise AssertionError("a refused restore mirrors nothing")

    monkeypatch.setattr(store, "insert_versions_over_heads", _refused)
    with pytest.raises(ChecksRequiredError) as refused:
        await restore._insert_restore(
            MemoryRestoreInput(org="o", namespace="ns", agent="a", memory_key="deploy_window"),
            _next(head),
            head,
            ch=None,
            what="the restore",
            mirror=_mirror,
            policy={},
        )
    detail = refused.value.to_detail()
    assert detail["held"][0]["content_sha256"] == ""
    assert (
        "read the key's newest version with memory.history for its content hash"
        in detail["message"]
    )
    assert "memory.get_by_id" not in detail["message"]


def test_the_message_names_the_key_the_suite_the_hash_and_who_acts() -> None:
    """Fails when the one sentence a writer reads stops naming what to do next."""
    one = ChecksRequiredError([_held()])
    assert one.message == (
        "'deploy_window' is held by required regression suite 'deploys' (revision 3, "
        "failed): an administrator of the namespace records passing results for content "
        f"hash {'c' * 64} with knowledge.suites.submit_results, then send the same write "
        "again."
    )
    two = ChecksRequiredError([_held(), _held("other")])
    assert two.message.endswith("then send the same write again; 1 more key is held.")


async def test_a_suite_refusal_counts_as_rejected_not_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when a suite's refusal is counted as a failure of the store, or leaves
    `memory.set` without the mark that its request carried the value."""
    from server.memory.api.models_crud import MemorySetInput
    from server.memory.app import write

    counted: list[str] = []

    async def _refused(*_a: Any, **_k: Any) -> Any:
        raise ChecksRequiredError([_held(high=True)])

    monkeypatch.setattr(write, "_handle_memory_set", _refused)
    monkeypatch.setattr(write, "count_write", counted.append)
    with pytest.raises(ChecksRequiredError) as refused:
        await write.handle_memory_set(
            MemorySetInput(org="o", namespace="ns", agent="a", memory_key="k", value=_NEW)
        )
    assert counted == ["rejected"]
    assert refused.value.value_carried
    assert refused.value.to_detail()["held"][0]["content_sha256"] == "c" * 64


@pytest.mark.parametrize("carried", [True, False])
async def test_an_update_marks_the_value_it_carried(
    monkeypatch: pytest.MonkeyPatch, carried: bool
) -> None:
    """Fails when an update that sent a value is answered without the hash of a `high`
    row, or a tags-only update is answered with it."""
    from server.memory.api.models_crud import MemoryUpdateByIdInput
    from server.memory.app import update

    async def _namespace(*_a: Any, **_k: Any) -> str:
        return "ns"

    async def _existing(*_a: Any, **_k: Any) -> MemoryRow:
        return _row(sensitivity="high")

    async def _refused(*_a: Any, **_k: Any) -> Any:
        raise ChecksRequiredError([_held(high=True)])

    monkeypatch.setattr("server.memory.app.id_namespace.namespace_for_id", _namespace)
    monkeypatch.setattr(store, "get_by_id", _existing)
    monkeypatch.setattr(update, "_update_live_row", _refused)
    monkeypatch.setattr(update, "get_client", lambda: None)
    sent: dict[str, Any] = {"value": _NEW} if carried else {"tags": ["reviewed"]}
    with pytest.raises(ChecksRequiredError) as refused:
        await update.handle_memory_update_by_id(
            MemoryUpdateByIdInput(org="o", memory_id=str(_row().memory_id), **sent)
        )
    assert refused.value.value_carried is carried


async def test_a_bulk_write_names_the_hash_of_a_high_entry_it_carried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when a held `high` entry of `memory.bulk_set` is answered without its hash:
    the entry's key may hold no row to read the hash from, so nobody could record results
    for the text."""
    from server.memory.api.models_bulk import MemoryBulkSetInput, _BulkSetEntry
    from server.memory.app import bulk_set
    from tests.unit.bulk_stubs import BatchEmbedder, StubCH, no_delete_in_flight, wire_stubs

    async def _refused(*_a: Any, **_k: Any) -> Any:
        raise ChecksRequiredError([_held(high=True)])

    no_delete_in_flight(monkeypatch)
    wire_stubs(monkeypatch, StubCH(), BatchEmbedder(), [])
    monkeypatch.setattr(store, "insert_memory_versions", _refused)
    with pytest.raises(ChecksRequiredError) as refused:
        await bulk_set.handle_memory_bulk_set(
            MemoryBulkSetInput(
                org="o",
                namespace="ns",
                agent="a",
                entries=[_BulkSetEntry(memory_key="deploy_window", value="Tue/Thu only.")],
            )
        )
    assert refused.value.value_carried
    assert refused.value.to_detail()["held"][0]["content_sha256"] == "c" * 64
    assert "content hash " + "c" * 64 in refused.value.message


# ---------------------------------------------------------------- a shared row

_TARGET = "shared/deploy_window"


def _shared_pair(source: MemoryRow, target_key: str = _TARGET) -> gate.Pair:
    return (source.org, source.namespace, target_key, sha256_value(source.value))


def _shared_reader(
    monkeypatch: pytest.MonkeyPatch, state: str | None, *, narrowed: bool = False
) -> list[Any]:
    """Wire a reader that answers every pair asked: covered by the required suite in
    `state`, or by none when `state` is None. Returns the calls it got."""
    asked: list[Any] = []

    async def _reader(org: str, namespace: str, pairs: Any, ch: Any) -> SuiteAnswer:
        asked.append((org, namespace, list(pairs)))
        named = [(org, namespace, key, sha) for key, sha in pairs]
        checks = (
            {} if state is None else {p: Check(_SUITE, _REVISION, state, failed=2) for p in named}
        )
        return SuiteAnswer(frozenset(named), checks, narrowed)

    monkeypatch.setattr(gate_read, "_reader", _reader)
    return asked


def _shared_layer(monkeypatch: pytest.MonkeyPatch, row: dict[str, Any] | None) -> list[Any]:
    """The shared layer holds `row` under every key. Returns the reads made of it."""
    reads: list[Any] = []

    async def _fetch(org: str, namespace: str, key: str, **kw: Any) -> dict[str, Any] | None:
        reads.append((org, namespace, key, kw.get("strong")))
        return row

    monkeypatch.setattr("server.memory.store.shared.fetch_shared", _fetch)
    return reads


async def _publish(source: MemoryRow, target_key: str = _TARGET) -> None:
    await refusals._refuse_unchecked_publication(
        _CH(),  # type: ignore[arg-type]
        source,
        target_key,
        identity_key(source),
    )


def test_the_shared_admission_checks_before_its_fence() -> None:
    """Fails when the suite check of a shared row moves inside the admission fence of
    its source key, or leaves `source_publication`: a refused promotion would hold the
    fence, or a shared row would be written unchecked."""
    fn = function(REFUSALS, "source_publication")
    fenced = _with_holding(fn, "fenced_many")
    (check,) = calls(fn, "_refuse_unchecked_publication")
    assert check.lineno < fenced.lineno, "the suites are read inside the admission fence"
    assert not calls(fenced, "_refuse_unchecked_publication")
    checked = function(REFUSALS, "_refuse_unchecked_publication")
    assert len(calls(checked, "read_pairs")) == 1 and len(calls(checked, "verdict")) == 1
    assert not calls(checked, "fenced_many")


@pytest.mark.suite_gate
async def test_a_shared_row_with_the_same_content_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when a promotion of the content the live shared row already holds is
    refused (a vector repair would stop), or when a tombstoned shared row or one that
    holds other content lets a held promotion through."""
    import json

    source = _row(value=_NEW)
    _shared_reader(monkeypatch, "outdated")
    live = {"value": json.dumps(_NEW), "tombstoned_at": None}
    _shared_layer(monkeypatch, live)
    await _publish(source)
    for other in ({**live, "tombstoned_at": datetime(2026, 1, 1)}, {**live, "value": '"x"'}, None):
        _shared_layer(monkeypatch, other)
        with pytest.raises(ChecksRequiredError):
            await _publish(source)


@pytest.mark.suite_gate
@pytest.mark.parametrize("reader", ["unwired", "raises"])
async def test_an_unanswered_shared_pair_refuses_with_503_unless_the_content_is_already_shared(
    monkeypatch: pytest.MonkeyPatch, reader: str
) -> None:
    """Fails when a promotion is written on a failed read of the suites, or when that
    failed read refuses a publication of the content the shared row already holds."""
    import json

    async def _down(*_a: Any) -> SuiteAnswer:
        raise DatabaseError("Code: 159. DB::Exception: Timeout exceeded")

    monkeypatch.setattr(gate_read, "_reader", None if reader == "unwired" else _down)
    source = _row(value=_NEW)
    _shared_layer(monkeypatch, None)
    with pytest.raises(BackendUnavailableError, match="could not be read; nothing was written"):
        await _publish(source)
    _shared_layer(monkeypatch, {"value": json.dumps(_NEW), "tombstoned_at": None})
    await _publish(source)


@pytest.mark.suite_gate
async def test_the_shared_refusal_names_the_target_key_and_the_hash_of_the_source_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when the suites are asked about the source's key and not the key the shared
    row is served under, when the refusal names another hash than the one the
    publication permit binds, or when it lists more than the one key a promotion
    publishes."""
    source = _row(value={"term": "deploy window", "definition": _NEW}, memory_key="notes/window")
    asked = _shared_reader(monkeypatch, "missing")
    _shared_layer(monkeypatch, None)
    with pytest.raises(ChecksRequiredError) as refused:
        await _publish(source)
    sha = sha256_value(source.value)
    assert asked == [("o", "ns", [(_TARGET, sha)])]
    assert refused.value.held == [
        Held(
            memory_key=_TARGET,
            suite=_SUITE,
            revision=_REVISION,
            state="missing",
            passed=0,
            failed=2,
            unavailable=0,
            content_sha256=sha,
            high=False,
            identity=identity_key(source),
        )
    ]
    assert refused.value.extra["held_total"] == 1
    assert refused.value.extra["held"][0]["content_sha256"] == sha
    assert f"'{_TARGET}' is held by required regression suite" in refused.value.message


@pytest.mark.suite_gate
async def test_a_narrowed_request_reads_no_state_from_a_shared_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when the refusal of a promotion serves the suite's state or counts to a
    token narrowed below the namespace."""
    _shared_reader(monkeypatch, "failed", narrowed=True)
    _shared_layer(monkeypatch, None)
    with pytest.raises(ChecksRequiredError) as refused:
        await _publish(_row(value=_NEW))
    (entry,) = refused.value.extra["held"]
    assert entry["state"] == "" and "failed" not in entry and "passed" not in entry


@pytest.mark.suite_gate
@pytest.mark.parametrize("state", [None, "satisfied"])
async def test_the_shared_row_is_read_only_when_the_check_would_refuse(
    monkeypatch: pytest.MonkeyPatch, state: str | None
) -> None:
    """Fails when a promotion the suites pass pays for a read of the shared row."""
    asked = _shared_reader(monkeypatch, state)
    reads = _shared_layer(monkeypatch, None)
    await _publish(_row(value=_NEW))
    assert len(asked) == 1 and reads == []
    _shared_reader(monkeypatch, "missing")
    with pytest.raises(ChecksRequiredError):
        await _publish(_row(value=_NEW))
    assert reads == [("o", "ns", _TARGET, True)]


@pytest.mark.parametrize("state", [None, "satisfied", "missing", "failed", "outdated", "unread"])
def test_held_and_the_shared_admission_decide_by_one_verdict(state: str | None) -> None:
    """Fails when `held` keeps a rule of its own: a memory row and a shared row with
    the same key and content would then be decided differently."""
    row = _next(_row(value=_OLD), value=_NEW)
    pair = gate._pair(row)
    answer = SuiteAnswer() if state == "unread" else _answer(row, state=state)
    listed, unanswered = gate.held([row], {}, answer)
    try:
        check = gate.verdict(pair, answer)
    except gate.Unanswered:
        assert unanswered and listed == [] and state == "unread"
    else:
        assert not unanswered
        assert [(h.suite, h.revision, h.state) for h in listed] == (
            [] if check is None else [(check.suite, check.revision, check.state)]
        )
        assert (check is None) == (state in (None, "satisfied"))
    tree = ast.parse((ROOT / "server/memory/domain/suite_gate.py").read_text())
    (fn,) = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "held"]
    assert len(calls(fn, "verdict")) == 1
    assert not [n for n in ast.walk(fn) if isinstance(n, ast.Attribute) and n.attr == "checks"]


# ---------------------------------------------------------------- the rule


def test_the_rolling_upgrade_rule_states_both_cases() -> None:
    """Fails when the rule on direct writes under a required suite leaves the page, or
    stops stating what a replica of each build does and what an upgrade changes."""
    page = (ROOT / "docs/architecture/rolling-upgrades.md").read_text()
    rule = re.search(
        r"^\d+\. \*\*Every memory write under a required regression suite\*\*(.*?)(?=^\d+\. \*\*|^## )",
        page,
        re.S | re.M,
    )
    assert rule is not None
    text = " ".join(rule.group(1).split())
    assert "no migration" in text
    assert "no requirement can be published" in text
    assert "refused on a replica of N and written unchecked on a replica of N-1" in text
    assert "with no act by its administrator" in text
    assert "`CHECKS_REQUIRED`" in text
