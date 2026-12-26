"""Under the Postgres authority a commit stores its rows sealed under content keys Postgres
makes (`server.core.content_keys`), a transaction that deletes keys marks their org owed a
retirement of its wrap (`content_keys.mark_deleted`), and a boot seals the rows stored plain
once (`content_keys.seal_at_boot`). Under ClickHouse alone none of it runs."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import contextvars
import dataclasses
import inspect
import os
import re
import textwrap
from collections.abc import AsyncIterator
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from server import boot
from server.core import content_keys, election_fence, pg
from server.core.seal import SEALED
from server.erasure.app import saga_steps
from server.erasure.store import steps_pg
from server.memory import store
from server.memory.domain import sealed_memory
from server.memory.domain.sealed_memory import open_row
from server.memory.store import pg_memory
from tests.unit.lifespan_calls import lifespan_calls
from tests.unit.test_memory_verify import RULE_OFF, _row

ROOT = Path(__file__).resolve().parents[2]
KEY = os.urandom(32)


def test_postgres_alone_makes_a_content_key() -> None:
    """Fails when a statement writes a key's bytes from a parameter, or when another
    statement than the commit's inserts or changes a key."""
    insert = content_keys._INSERT_KEYS
    assert "gen_random_bytes(32)" in insert and "ON CONFLICT DO NOTHING" in insert
    assert set(re.findall(r"\$\d+::(\w+\[\])", insert)) == {"text[]", "uuid[]"}
    writers = [
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "server").rglob("*.py")
        for _ in re.finditer(
            r"(INSERT INTO|UPDATE|COPY)\s+loom\.content_keys\b", path.read_text(), re.IGNORECASE
        )
    ]
    assert writers == ["server/core/content_keys.py"]


def test_postgres_alone_makes_an_answer_key() -> None:
    from server.core import idempotency

    insert = idempotency._MAKE_ANSWER_KEYS
    assert "gen_random_bytes(32)" in insert and "ON CONFLICT (org, day) DO NOTHING" in insert
    assert set(re.findall(r"\$\d+::(\w+\[\])", insert)) == {"text[]"}
    writers = [
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "server").rglob("*.py")
        for _ in re.finditer(
            r"(INSERT INTO|UPDATE|COPY)\s+loom\.answer_keys\b", path.read_text(), re.IGNORECASE
        )
    ]
    assert writers == ["server/core/idempotency.py"]


class _Conn:
    """A Postgres connection that answers a commit's statements, keeping each one sent
    with its arguments; it reads the head of no key."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.sent.append((sql, args))
        if sql == content_keys._READ_KEYS:
            return [
                {"org": o, "namespace": n, "key_id": k, "key": KEY}
                for o, n, k in zip(*args, strict=True)
            ]
        if sql == pg_memory._JUDGE:
            return [{"generations": [5] * len(args[-1]), "row": None}]
        if sql == pg_memory._WRITE:
            return [{"written": True, "idempotency_held": False, "org": None}]
        return []

    async def fetchval(self, sql: str, *args: Any) -> bool:
        self.sent.append((sql, args))
        return "pg_try_advisory" in sql

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any]:
        self.sent.append((sql, args))
        return {"n": 0, "applied": True, "counted_at": None}  # the org's live-head count

    async def execute(self, sql: str, *args: Any) -> None:
        self.sent.append((sql, args))

    def first(self, sql: str) -> int:
        return next(i for i, (s, _) in enumerate(self.sent) if s == sql)

    def args(self, sql: str) -> tuple[Any, ...]:
        return self.sent[self.first(sql)][1]


async def test_a_commit_makes_its_keys_after_the_head_locks_and_stores_sealed_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = _Conn()

    @contextlib.asynccontextmanager
    async def transaction() -> AsyncIterator[_Conn]:
        yield conn

    monkeypatch.setattr(pg, "transaction", transaction)
    row = store.build_memory_version_row(_row(), value="the written value")
    await pg_memory.commit_versions(
        [row], [{}], writer="human:alice", rules=RULE_OFF, protection=frozenset()
    )
    assert (
        conn.first(pg_memory._JUDGE)
        < conn.first(content_keys._INSERT_KEYS)
        < conn.first(content_keys._READ_KEYS)
        < conn.first(pg_memory._WRITE)
    )
    org, namespace, memory_id = conn.args(content_keys._INSERT_KEYS)
    assert (org, namespace, memory_id) == (["o"], ["ns"], [UUID(str(row["memory_id"]))])
    write = pg_memory._WriteArgs(*conn.args(pg_memory._WRITE)[: len(pg_memory._WriteArgs._fields)])
    for stored in (write.head_rows, write.journal_rows):
        (sealed,) = stored
        assert SEALED in sealed and "value" not in sealed
        assert open_row(sealed, KEY)["value"] == "the written value"


async def test_a_shared_heads_commit_stores_its_row_sealed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under its memory id's key, which the commit makes once it holds the head's lock."""
    from server.core import governance_journal, jobs
    from server.memory.store import pg_shared

    conn = _Conn()

    async def commit_pending(conn: Any) -> None:
        pass

    async def enqueue_held(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(governance_journal, "commit_pending", commit_pending)
    monkeypatch.setattr(jobs, "enqueue_held", enqueue_held)
    memory_id = UUID("00000000-0000-0000-0000-0000000000aa")
    row = {"org": "o", "namespace": "ns", "memory_key": "shared/k", "version": 2}
    await pg_shared.commit(
        conn,
        pg_shared.WriterHead(memory_id, 1, {}),
        {**row, "value": "the shared value", "promoted_from": []},
        content_sha256="",
        actor="agent:a",
        source_class="user",
        sources={},
        lease_s=1.0,
    )
    assert conn.args(content_keys._INSERT_KEYS) == (["o"], ["ns"], [memory_id])
    assert conn.first(content_keys._READ_KEYS) < conn.first(pg_shared._SET_HEAD)
    stored = conn.args(pg_shared._SET_HEAD)[5]
    assert SEALED in stored and "value" not in stored
    assert open_row(stored, KEY)["value"] == "the shared value"


class _SealSession:
    """The boot seal's session: no mark yet, its lock free, one plain row in each table that
    holds memory rows, a journal partition left out of the journal among them, and none in
    the other tables whose writers seal."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, tuple[Any, ...]]] = []

    async def execute(self, sql: str, *args: Any) -> None:
        self.sent.append((sql, args))

    async def fetchval(self, sql: str, *args: Any) -> bool:
        return "pg_try_advisory_lock" in sql

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any]:
        # The journal's hourly partitions, the one left out not attached.
        assert "'loom.memory_journal'::regclass" in sql
        return {"now": datetime(2026, 1, 2), "tables": [_LEFT_OUT.table], "attached": []}

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        if sql == content_keys._READ_KEYS:
            return [
                {"org": o, "namespace": n, "key_id": k, "key": KEY}
                for o, n, k in zip(*args, strict=True)
            ]
        tables = [t for t in _MEMORY_TABLES if f" FROM loom.{t.table} " in sql]
        if not tables:
            return []
        key = {c: f"{c}-1" for c, _ in tables[0].key} | {"org": "o", "namespace": "ns"}
        if "pg_column_size" in sql:  # a page's keys: one row, then none past it
            return [] if len(args) > 1 else [key | {"size": 10}]
        return [key | {"memory_id": UUID(int=1), "stored": {"value": "plain", "version": 1}}]

    def transaction(self) -> Any:
        return _no_transaction()


@contextlib.asynccontextmanager
async def _no_transaction() -> AsyncIterator[None]:
    yield None


# A journal partition left out of the journal, which the boot seals right after it.
_LEFT_OUT = dataclasses.replace(
    sealed_memory.JOURNAL, table="memory_journal_2026010203", hourly=False
)
_MEMORY_TABLES = (
    sealed_memory.HEADS,
    sealed_memory.JOURNAL,
    _LEFT_OUT,
    sealed_memory.SHARED_HEADS,
)


async def test_the_boot_seal_seals_every_table_of_memory_rows_then_rewrites_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The heads, the journal's payload rows, those of a journal partition left out of
    the journal, and the shared heads; then one `VACUUM FULL` of every table it seals,
    then the mark."""
    session = _SealSession()

    @contextlib.asynccontextmanager
    async def migration_session() -> AsyncIterator[_SealSession]:
        yield session

    monkeypatch.setattr(pg, "enabled", lambda: True)
    monkeypatch.setattr(pg, "migration_session", migration_session)
    assert await content_keys.seal_at_boot(boot.sealed_tables()) == len(_MEMORY_TABLES)
    updates = [(sql, args) for sql, args in session.sent if sql.startswith("UPDATE")]
    assert [sql.split()[1] for sql, _ in updates] == [f"loom.{t.table}" for t in _MEMORY_TABLES]
    for _, args in updates:
        (sealed,) = args[-1]
        assert SEALED in sealed and open_row(sealed, KEY)["value"] == "plain"
    journal = content_keys._update(sealed_memory.JOURNAL)
    assert "SET payload = jsonb_set(t.payload, '{row}', s.sealed)" in journal
    statements = [sql for sql, _ in session.sent]
    sealed = [t.table for t in boot.sealed_tables()]
    sealed.insert(sealed.index(sealed_memory.JOURNAL.table) + 1, _LEFT_OUT.table)
    tables = ", ".join(f"loom.{t}" for t in sealed)
    assert statements[-2:] == [
        f"VACUUM FULL {tables}",
        "INSERT INTO loom.content_seal (done_at) VALUES (now()) ON CONFLICT DO NOTHING",
    ]


# The statements that delete content keys by name: a memory's, a source's, and a rotated
# source's.
_KEY_DELETES = {"DELETE_CONTENT_KEYS_SQL", "DROP_KEYS", "ROTATED_KEYS"}
_MARK = re.compile(
    r"await (content_keys\.mark_deleted|_mark_keys_deleted)\(conn, org(, saga|, \*sagas)?\)$"
)


def _called(call: ast.Call) -> str:
    func = call.func
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def _deletes_keys(node: ast.AST, helpers: set[str]) -> bool:
    return any(
        isinstance(n, ast.Call)
        and (
            any(isinstance(a, ast.Name) and a.id in _KEY_DELETES for a in n.args)
            or _called(n) in helpers
        )
        for n in ast.walk(node)
    )


def _awaits(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Await) for n in ast.walk(node))


def test_every_transaction_that_deletes_keys_marks_its_org_last() -> None:
    """Fails when a transaction deletes content keys and its last statement is not the mark,
    which makes the org owed a retirement and holds its row only to the commit. A function
    that deletes keys outside a transaction of its own is a helper, and its callers'
    transactions are checked. The org deletion's batch marks in `org_scope.delete_pg_batch`
    (test_org_deletion.py)."""

    def files(text: str) -> list[str]:
        return sorted(
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / "server").rglob("*.py")
            if text in p.read_text()
        )

    # Every delete of a key by statement text is one of the two the census follows.
    assert files("DELETE FROM loom.content_keys") == [
        "server/knowledge/domain/sealed_documents.py",
        "server/memory/domain/pg_followers.py",
    ]
    trees = {p: ast.parse(p.read_text()) for p in (ROOT / "server").rglob("*.py")}
    helpers: set[str] = set()
    checked: set[str] = set()
    while True:
        found = set(helpers)
        for path, tree in trees.items():
            for fn in ast.walk(tree):
                if not isinstance(fn, ast.AsyncFunctionDef) or not _deletes_keys(fn, helpers):
                    continue
                blocks = [
                    w
                    for w in ast.walk(fn)
                    if isinstance(w, ast.AsyncWith)
                    and _deletes_keys(w, helpers)
                    and not any(
                        isinstance(s, ast.AsyncWith) and _deletes_keys(s, helpers)
                        for s in ast.walk(w)
                        if s is not w
                    )
                ]
                if not blocks:
                    found.add(fn.name)
                    continue
                for block in blocks:
                    last = [s for s in block.body if _awaits(s)][-1]
                    if isinstance(last, ast.If):
                        last = last.body[-1]
                    where = f"{path.relative_to(ROOT).as_posix()}:{fn.name}"
                    assert _MARK.match(ast.unparse(last)), where
                    checked.add(where)
        if found == helpers:
            break
        helpers = found
    assert helpers == {"_drop_document_keys", "rotate_keys"}
    assert checked == {
        "server/erasure/store/steps_pg.py:_erase_page",
        "server/erasure/store/steps_pg.py:_erase_knowledge_once",
        "server/memory/store/pg_memory.py:delete_pg_memory_keys",
        "server/knowledge/store/pg_documents.py:drop_purged",
        "server/knowledge/store/pg_documents.py:drop_version",
        "server/knowledge/store/pg_documents.py:_purge_by_uris",
        "server/knowledge/store/pg_documents.py:drop_unbacked",
        "server/knowledge/store/pg_documents.py:delete_revisions",
    }


class _MarkConn:
    def __init__(self) -> None:
        self.sent: list[tuple[str, tuple[Any, ...]]] = []

    async def execute(self, sql: str, *args: Any) -> None:
        self.sent.append((sql, args))


async def test_the_mark_reads_the_newest_generation_and_raises_the_sagas_receipt() -> None:
    """The org owed where it is not already, and under a saga its ledger row's
    `key_generation` raised to the org's newest generation, in one statement."""
    from server.erasure.store import mutations

    conn = _MarkConn()
    with mutations.saga_scope("e1"):
        await steps_pg._mark_keys_deleted(conn, "o")
    await steps_pg._mark_keys_deleted(conn, "o")  # outside a saga
    assert conn.sent == [(content_keys._MARK, ("o", ["e1"])), (content_keys._MARK, ("o", []))]
    mark = content_keys._MARK
    assert "max(generation) AS g FROM loom.content_key_wraps WHERE org = $1" in mark
    assert "SET owed_since = now()" in mark and "owed_since IS NULL" in mark
    assert "key_generation = GREATEST(key_generation, (SELECT g FROM newest))" in mark
    assert "WHERE org = $1 AND id = ANY($2::uuid[])" in mark


@pytest.mark.parametrize("cause", ["erasure", "retention", "held_purge"])
async def test_a_speaker_erasures_document_purges_name_its_saga(
    monkeypatch: pytest.MonkeyPatch, cause: str
) -> None:
    """An erasure's purge of older versions and of a deleted document hands the erasure to
    the purge, whose key delete raises its receipt; another cause's purge names none."""
    from server.knowledge.app import speaker_documents
    from server.knowledge.domain.removals import Removal
    from server.knowledge.store.document_purge import PurgeResult

    named: list[list[str]] = []
    removal = Removal(
        removal_id="r1",
        kind="privacy",
        cause="erasure",
        state="removed",
        source_name="",
        item_type="transcript",
        item_time=None,
        hold_ids=(),
        pass_id="e1",
        source_uri="a.md",
        doc_id="d1",
    )

    async def purge_documents(*_: Any, sagas: list[str], **__: Any) -> PurgeResult:
        named.append(list(sagas))
        return PurgeResult(done=["a.md"], left=[], statements=1)

    async def records(*_: Any) -> dict[str, list[Removal]]:
        return {"a.md": [removal]}

    async def nothing(*_: Any, **__: Any) -> None:
        return None

    monkeypatch.setattr(speaker_documents.document_purge, "purge_documents", purge_documents)
    monkeypatch.setattr(speaker_documents.removal_audit, "audit_removed", nothing)
    monkeypatch.setattr(speaker_documents.document_removals, "removed_records_of", records)
    monkeypatch.setattr(speaker_documents.document_removals, "set_state", nothing)
    await speaker_documents.purge_older_versions(
        "o", "n", {"a.md": 3}, pass_id="e1", actor="w", cause=cause
    )
    assert named == [["e1"] if cause == "erasure" else []]
    await speaker_documents.purge_deleted("o", "n", {"a.md": "d1"}, erasure_id="e1", actor="w")
    assert named[1:] == [["e1"]]


async def test_a_commit_locks_every_org_of_its_keys_shared_before_their_insert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With refs of three orgs, as a boot seal page passes them: one statement locks each
    org once, shared, in ascending lock-key order; then each org with no retirement row gets
    one and generation 1; then the keys go in. A lock on the first org alone fails it."""
    conn = _Conn()
    refs = [("c", "n", UUID(int=3)), ("a", "n", UUID(int=1)), ("b", "m", UUID(int=2))]
    refs += [("a", "n", UUID(int=4))]
    await content_keys.keys_for(conn, refs)
    statements = [sql for sql, _ in conn.sent]
    assert statements[:3] == [
        content_keys._LOCK_ORGS,
        content_keys._FIRST_WRAPS,
        content_keys._INSERT_KEYS,
    ]
    assert conn.args(content_keys._LOCK_ORGS) == (["a", "b", "c"],)
    assert conn.args(content_keys._FIRST_WRAPS) == (["a", "b", "c"],)
    lock = content_keys._LOCK_ORGS
    assert "pg_advisory_xact_lock_shared(k)" in lock and "SELECT DISTINCT" in lock
    assert lock.endswith("ORDER BY 1) AS keys")
    assert content_keys.lock_key("o") == "hashtextextended('loom.content_keys/' || o, 0)"
    first = content_keys._FIRST_WRAPS
    assert first.index("WHERE NOT EXISTS") < first.index("ON CONFLICT DO NOTHING")
    assert "RETURNING org" in first and "SELECT org, 1, gen_random_bytes(32) FROM new" in first
    insert = content_keys._INSERT_KEYS
    assert insert.index("WHERE NOT EXISTS") < insert.index("ON CONFLICT DO NOTHING")
    assert "ORDER BY n.generation DESC LIMIT 1" in insert


async def test_a_commit_whose_org_has_no_wrap_fails_naming_the_org() -> None:
    """No write leaves an org's retirement row without a wrap, but a partial restore can:
    the key insert finds no wrap to wrap under, and the commit fails naming the org."""

    class _NoWrap(_Conn):
        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            self.sent.append((sql, args))
            return []

    with pytest.raises(RuntimeError, match=r"\['b'\] have no wrap"):
        await content_keys.keys_for(_NoWrap(), [("b", "n", UUID(int=1))])


def test_a_content_key_is_read_only_unwrapped_through_the_wraps_primary_key() -> None:
    """`key_sql` (seal.unwrapped_key_sql) and `_READ_KEYS` are the only statements that
    select a stored key, and each reads its wrap in a sub-select by (org, generation), which
    is planned apart as a probe of the wraps' primary key, never joined; a retirement's
    re-wrap unwraps a key only into its new wrap."""
    from server.core import seal

    probe = "WHERE ckw.org = ck.org AND ckw.generation = ck.wrap)"
    assert f"decrypt(ck.key, (SELECT ckw.key FROM loom.content_key_wraps ckw {probe}, " in (
        seal.unwrapped_key_sql("true")
    )
    assert f"decrypt(k.key, {seal.wrap_key_sql('k')}, " in content_keys._READ_KEYS
    for sql in (seal.unwrapped_key_sql("true"), content_keys._READ_KEYS):
        assert "JOIN loom.content_key_wraps" not in sql
    readers = sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "server").rglob("*.py")
        for _ in re.finditer(r"(?<!encrypt\()decrypt\((ck|k)\.key\b", path.read_text())
    )
    assert readers == ["server/core/content_keys.py", "server/core/seal.py"]


def test_no_caller_names_its_rows_as_the_key_read_names_its_own() -> None:
    """The key read's subquery names its key row `ck` and its wrap `ckw`: a caller whose
    rows had either alias would match the key against the subquery's own rows. The restore
    window reads its journal rows as `w`."""
    from server.memory.store import restore_backlog

    aliases = {
        m.group(1)
        for path in (ROOT / "server").rglob("*.py")
        for m in re.finditer(r"\bkey_sql\(\s*['\"](\w+)['\"]\s*\)", path.read_text())
    }
    assert aliases and not aliases & {"ck", "ckw"}
    window = restore_backlog._WINDOW
    assert "ck.key_id = w.memory_id" in window and "content_key_wraps ckw" in window


@pytest.mark.parametrize("steps", [saga_steps.USER_STEPS, saga_steps.NAMESPACE_STEPS])
def test_no_saga_step_rewrites_keys(steps: tuple[tuple[str, Any], ...]) -> None:
    """The retirement is the worker's: an erasure deletes keys and marks the org, and no
    step waits for a rewrite."""
    names = [n for n, _ in steps]
    assert not [n for n in names if n.startswith("content_keys.")]
    assert not hasattr(saga_steps, "KEY_DELETING_STEPS")
    assert not hasattr(steps_pg, "rewrite_keys_by_user")


def test_nothing_runs_or_installs_pg_repack() -> None:
    """The tables of keys are rewritten by `VACUUM FULL` and the partitions' keys retired by
    their wraps: no client, extension or check of pg_repack is left."""
    paths = [
        *(ROOT / "server").rglob("*.py"),
        *(ROOT / "scripts").rglob("*.py"),
        # Source files: a test that imports a script under `dev/` leaves its bytecode there.
        *(p for p in (ROOT / "dev").rglob("*") if p.is_file() and "__pycache__" not in p.parts),
        ROOT / "Dockerfile",
        *(ROOT / ".github/workflows").glob("*.yml"),
    ]
    named = [p.relative_to(ROOT).as_posix() for p in paths if "pg_repack" in p.read_text()]
    assert named == []
    assert not (ROOT / "server/core/key_rewrite.py").exists()


def test_the_boot_seals_after_every_copy_of_plain_rows() -> None:
    """The boot's one-time copies store rows plain: the steps of
    `carry_clickhouse_only_rows`, the shared heads copied from ClickHouse among them. Fails
    when a copy runs after the seal, which is that function's last statement, run after
    `start_postgres`."""
    from server import boot

    wanted = ["boot.start_postgres", "boot.carry_clickhouse_only_rows"]
    assert [c for c in lifespan_calls() if c in wanted] == wanted
    (carry,) = ast.parse(textwrap.dedent(inspect.getsource(boot.carry_clickhouse_only_rows))).body
    assert isinstance(carry, ast.AsyncFunctionDef)
    assert ast.unparse(carry.body[-1]) == "await content_keys.seal_at_boot(sealed_tables())"


def test_an_org_deletion_deletes_its_keys_after_every_table_a_sealed_row_lives_in() -> None:
    """Fails when a sealed table's batch comes after the keys': a deletion cancelled
    between the two would leave its rows sealed under keys that are gone."""
    from server.core import idempotency
    from server.erasure.store import org_scope

    order = [b.table for b in org_scope.PG_ORG_BATCHES]
    for t in boot.sealed_tables():
        keys = "loom.answer_keys" if t is idempotency.ANSWERS else "loom.content_keys"
        assert order.index(f"loom.{t.table}") < order.index(keys), t.table


async def test_a_clickhouse_only_boot_seals_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_session() -> Any:
        raise AssertionError("a ClickHouse-only boot opened a Postgres session")

    monkeypatch.setattr(pg, "enabled", lambda: False)
    monkeypatch.setattr(pg, "migration_session", no_session)
    assert await content_keys.seal_at_boot(boot.sealed_tables()) == 0


class _BootSession:
    """A boot's session that answers `fetchval` from `answers` in turn and records every
    statement. It finds no journal partition left out of the journal."""

    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.statements: list[str] = []

    async def fetchval(self, sql: str, *_args: Any) -> Any:
        self.statements.append(sql)
        return self.answers.pop(0)

    async def fetchrow(self, sql: str, *_args: Any) -> dict[str, Any]:
        self.statements.append(sql)
        return {"now": datetime(2026, 1, 2), "tables": [], "attached": []}

    async def execute(self, sql: str, *_args: Any) -> None:
        self.statements.append(sql)


def _boot_on(monkeypatch: pytest.MonkeyPatch, conn: _BootSession) -> None:
    @contextlib.asynccontextmanager
    async def session() -> AsyncIterator[Any]:
        yield conn

    monkeypatch.setattr(pg, "enabled", lambda: True)
    monkeypatch.setattr(pg, "migration_session", session)


async def test_a_boot_after_the_seal_reads_the_mark_and_takes_no_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Processes booting together after the seal do not take turns on its lock."""
    conn = _BootSession(True)
    _boot_on(monkeypatch, conn)
    assert await content_keys.seal_at_boot(boot.sealed_tables()) == 0
    assert conn.statements == [content_keys.SEALED_MARK]


async def test_a_new_deployments_boot_sets_the_mark_without_a_wait_or_a_rewrite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no page in the tables it seals, the boot has no row to seal or rewrite, so it
    waits for no older transaction of the server."""
    conn = _BootSession(False, True, False, True)  # no mark, the lock, no mark, no page
    _boot_on(monkeypatch, conn)
    assert await content_keys.seal_at_boot(boot.sealed_tables()) == 0
    mark, partitions, *rest = conn.statements[2:]
    assert mark == content_keys.SEALED_MARK
    assert "'loom.memory_journal'::regclass" in partitions
    assert rest == [
        content_keys._NO_PAGES,
        "INSERT INTO loom.content_seal (done_at) VALUES (now()) ON CONFLICT DO NOTHING",
    ]


class _AnswerConn:
    """A Postgres connection that stores and replays answers under the key of their claims,
    `key` (None: the claim has none, or no row)."""

    def __init__(self, key: bytes | None = KEY) -> None:
        self.key = key
        self.sent: list[tuple[str, tuple[Any, ...]]] = []

    async def execute(self, sql: str, *args: Any) -> str:
        self.sent.append((sql, args))
        return "UPDATE 1"

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        from server.core import idempotency

        self.sent.append((sql, args))
        assert sql == idempotency._READ_ANSWER_KEYS
        if self.key is None:
            return []
        return [{"org": o, "key_hash": k, "key": self.key} for o, k in zip(*args, strict=True)]


# The columns of a stored answer's row a replay reads besides its body.
_STORED_ROW = {
    "status_code": 200,
    "response_headers": None,
    "row_namespace": None,
    "handler_checks": None,
    "served_namespaces": None,
    "served_items": None,
    "touched_labelled": None,
}


def _owner() -> Any:
    """The claim `answers` binds."""
    from server.core import idempotency

    return idempotency.Scope(key="k", org="o", subject="s")


@pytest.fixture
def answers(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The answer store's transaction on a `_AnswerConn`."""
    from server.core import idempotency

    box: dict[str, Any] = {"conn": _AnswerConn()}

    @contextlib.asynccontextmanager
    async def transaction() -> AsyncIterator[_AnswerConn]:
        yield box["conn"]

    monkeypatch.setattr(pg, "transaction", transaction)
    monkeypatch.setattr(idempotency, "_bound", contextvars.ContextVar("b", default=("o", "k", 3)))
    return box


async def test_a_stored_answer_is_sealed_under_its_orgs_key_after_the_claim_lock(
    answers: dict[str, Any],
) -> None:
    """The store holds the org's claim lock shared before it makes or reads the key, so an
    erasure's fence waits for it, and stores only on a claim made after the org's last
    fence."""
    from server.core import idempotency
    from server.core.seal import unseal_content

    body = {"memory_id": "m", "value": "the written value"}
    await idempotency._pg_store(
        "o", "k", "memory.set", 200, body, {"X-H": "1"}, "", {}, (), (), False
    )
    conn = answers["conn"]
    (lock, lock_args), (make, make_args), (read, read_args), (update, args) = conn.sent
    assert "pg_advisory_xact_lock_shared(hashtextextended('loom.idempotency/'" in lock
    assert lock_args == ("o",)
    assert (make, make_args) == (idempotency._MAKE_ANSWER_KEYS, (["o"], ["k"]))
    assert (read, read_args) == (idempotency._READ_ANSWER_KEYS, (["o"], ["k"]))
    assert "AND created_at > COALESCE((SELECT fenced_at FROM loom.idempotency_fences" in update
    assert args[:4] == ("o", "k", 3, 200)
    stored = args[4]
    assert set(stored) == {SEALED} and "written" not in str(stored)
    assert unseal_content(stored[SEALED], KEY) == body
    # A replay opens it with its claim's key, read in a statement of its own.
    row = {**_STORED_ROW, "response_body": stored, "response_headers": {"X-H": "1"}}
    hit = await idempotency._done_hit(conn, _owner(), row)
    assert hit is not None and (hit.body, hit.headers) == (body, {"X-H": "1"})
    assert conn.sent[-1] == (idempotency._READ_ANSWER_KEYS, (["o"], ["k"]))


async def test_a_claim_with_no_key_stores_nothing(answers: dict[str, Any]) -> None:
    """The claim's row went between the key's make and its read (an erasure deleted it, or a
    retry took it over on another day): no key, and no answer."""
    from server.core import idempotency

    answers["conn"] = conn = _AnswerConn(None)
    await idempotency._pg_store(
        "o", "k", "memory.set", 200, {"value": "v"}, None, "", {}, (), (), False
    )
    assert [sql for sql, _ in conn.sent][1:] == [
        idempotency._MAKE_ANSWER_KEYS,
        idempotency._READ_ANSWER_KEYS,
    ]


@pytest.mark.parametrize("key", [None, bytes(32)], ids=["no key", "a later key"])
async def test_an_answer_the_orgs_key_does_not_open_replays_as_erased(key: bytes | None) -> None:
    """An erasure's fence deleted the key it was sealed under: none is left, or the org has
    the one a later store made for the claim's day."""
    from server.core import idempotency
    from server.core.seal import seal_content

    row = {**_STORED_ROW, "response_body": {SEALED: seal_content({"value": "v"}, KEY)}}
    assert await idempotency._done_hit(_AnswerConn(key), _owner(), row) is None


async def test_the_expiry_sweep_deletes_the_answer_keys_of_past_days(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After the expired answers: the keys of the days before the one a day ago began, whose
    answers, each expiring a day after its claim, have all expired."""
    from server.core import idempotency

    sent: list[tuple[str, tuple[Any, ...]]] = []

    async def fetchrow(sql: str, *args: Any) -> Any:
        sent.append((sql, args))
        return (0, None)

    async def execute(sql: str, *args: Any) -> str:
        sent.append((sql, args))
        return "DELETE 0"

    monkeypatch.setattr(pg, "fetchrow", fetchrow)
    monkeypatch.setattr(pg, "execute", execute)
    assert await idempotency.sweep_expired(10) == (0, None)
    assert "DELETE FROM loom.idempotency" in sent[0][0]
    ttl = idempotency.TTL.total_seconds()
    assert sent[1] == (idempotency._DROP_PAST_ANSWER_KEYS, (ttl, *election_fence.fence_args()))


def test_an_answer_replays_only_opened() -> None:
    """The boot seals the answers stored plain before anything serves: a replay opens
    the stored answer, and one stored plain fails."""
    from server.core import idempotency
    from server.core.seal import seal_content

    sealed = {SEALED: seal_content({"value": "v"}, KEY)}
    row = {**_STORED_ROW, "response_body": sealed, "status_code": 201}
    hit = asyncio.run(idempotency._done_hit(_AnswerConn(), _owner(), row))
    assert hit is not None and (hit.status_code, hit.body) == (201, {"value": "v"})
    for body in ({"value": "v"}, ["v"], "v"):
        plain = {**_STORED_ROW, "response_body": body, "status_code": 201}
        with pytest.raises(RuntimeError, match="a row stored plain was read; the boot seal"):
            asyncio.run(idempotency._done_hit(_AnswerConn(), _owner(), plain))


@pytest.mark.parametrize(("keys", "saga"), [(1, ""), (1, "e1"), (0, "e1")])
async def test_an_answers_erasure_deletes_the_orgs_key_in_its_fence_and_counts_it(
    monkeypatch: pytest.MonkeyPatch, keys: int, saga: str
) -> None:
    """The keys go in the fence's transaction, under the org's claim lock alone, their
    delete counted last when one went, and under a saga its receipt raised to the count; the
    table's rewrite is the `key_tables_rewrite` worker's. A delete that removed no key
    counts nothing."""
    from server.erasure.store import key_tables, mutations

    done: list[str] = []
    sent: list[tuple[Any, ...]] = []

    class _Conn:
        async def execute(self, sql: str, *args: Any) -> str:
            done.append(sql)
            sent.append(args)
            return f"DELETE {keys}" if "answer_keys" in sql else ""

        async def fetchval(self, sql: str, *args: Any) -> Any:
            done.append(sql)
            sent.append(args)
            if "idempotency_fences" in sql:
                return datetime(2026, 1, 1)
            return 7 if sql == key_tables._COUNT_DELETE else 0

    @contextlib.asynccontextmanager
    async def session(**_kw: Any) -> AsyncIterator[_Conn]:
        done.append("session")
        sent.append(())
        yield _Conn()

    monkeypatch.setattr(pg, "enabled", lambda: True)
    monkeypatch.setattr(pg, "transaction", session)
    monkeypatch.setattr(pg, "dedicated", session)
    with mutations.saga_scope(saga):
        assert await steps_pg.delete_pg_idempotency("o") == 0
    lock, tokens, fence, key = done[1:5]
    assert "pg_advisory_xact_lock(hashtextextended('loom.idempotency/'" in lock
    assert tokens.startswith("UPDATE loom.idempotency SET lease_token")
    assert "INSERT INTO loom.idempotency_fences" in fence
    assert key == "DELETE FROM loom.answer_keys WHERE org = $1"
    rest = list(zip(done[5:], sent[5:], strict=True))
    if keys:
        assert rest.pop(0) == (key_tables._COUNT_DELETE, (key_tables.ANSWER_KEYS,))
        if saga:
            assert rest.pop(0) == (key_tables._ANSWER_KEY_SEQ, ("o", saga, 7))
    assert [sql for sql, _ in rest[:1]] == ["session"]
    assert "DELETE FROM loom.idempotency" in rest[1][0] and len(rest) == 2


def _sealed_table_name(call: ast.Call, path: Path) -> str:
    """The table a `SealedTable(...)` call names (`table=`)."""
    arg = next((k.value for k in call.keywords if k.arg == "table"), None)
    assert isinstance(arg, ast.Constant) and isinstance(arg.value, str), (
        f"{path}:{call.lineno} names its SealedTable's table by no string literal"
    )
    return arg.value


_SEALING = {"seal_content", "seal_fields"}


def _uses_seal_primitives(tree: ast.AST) -> bool:
    """Whether a module imports `seal_content` or `seal_fields` from server.core.seal, or
    calls them on the module (`from server.core import seal`, then
    `seal.seal_content(...)`)."""
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module == "server.core.seal":
            if {a.name for a in n.names} & _SEALING:
                return True
        if (
            isinstance(n, ast.Attribute)
            and n.attr in _SEALING
            and isinstance(n.value, ast.Name)
            and n.value.id == "seal"
        ):
            return True
    return False


def test_the_seal_check_sees_each_way_to_reach_the_primitives() -> None:
    for source in (
        "from server.core.seal import seal_content",
        "from server.core.seal import KeyRef, seal_fields",
        "from server.core import seal\nseal.seal_content(x, k)",
        "from server.core import seal\nseal.seal_fields(r, f, k)",
    ):
        assert _uses_seal_primitives(ast.parse(source)), source
    for source in (
        "from server.core.seal import unseal_content",
        "from server.core import seal\nseal.unseal_content(x, k)",
    ):
        assert not _uses_seal_primitives(ast.parse(source)), source


def test_the_boot_seals_every_table_a_sealing_module_declares() -> None:
    """A module that uses the seal primitives (`seal_content`, `seal_fields`) declares the
    tables it seals for the boot (`SealedTable`), and the boot seals every table declared. A
    store that seals through such a module's helpers (`seal_document`, `sealed_rows`) is not
    checked itself: that module's declared tables stand for it."""
    declared: set[str] = set()
    for path in (ROOT / "server").rglob("*.py"):
        if path == ROOT / "server/core/seal.py":
            continue
        tree = ast.parse(path.read_text())
        seals = _uses_seal_primitives(tree)
        tables = {
            _sealed_table_name(n, path)
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "SealedTable"
        }
        assert tables or not seals, f"{path} seals, and declares no table for the boot"
        declared |= tables
    assert {t.table for t in boot.sealed_tables()} == declared
    assert len(declared) == 6


async def test_a_seal_page_reads_no_document_to_find_its_rows() -> None:
    """The page's keys come from their stored sizes alone, and past its first row it takes
    rows only while those before them store under the byte bound; whether a row is sealed,
    which reads the whole value, is asked only of the rows the bound let in."""
    from server.knowledge.domain import sealed_documents

    table = sealed_documents.DELIVERIES
    page = content_keys._page(table, None)
    assert f"? '{SEALED}'" not in page
    sealed = f"jsonb_typeof(t.row) = 'object' AND t.row ? '{SEALED}'"
    plain = content_keys._plain_rows(table)
    assert f"WHERE NOT ({sealed})" in plain and plain.endswith("FOR UPDATE OF t")
    sent: list[tuple[str, tuple[Any, ...]]] = []

    class _PageConn:
        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            sent.append((sql, args))
            if sql == page:
                return [
                    {"org": "o", "namespace": "n", "source_uri": u, "version": 1, "size": 10}
                    for u in "abc"
                ]
            return []  # both rows let in are sealed already

    assert await content_keys.seal_plain(_PageConn(), table, None, 1000, 15) == (
        0,
        ("o", "n", "b", 1),
    )
    assert sent[0][1] == (1000,)
    assert sent[1][1] == (["o", "o"], ["n", "n"], ["a", "b"], [1, 1])
