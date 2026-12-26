"""`loom reconcile`'s governance journal replay on real stores (`server/cli/journal_replay.py`,
`server/core/governance_replay.py`), run in this process on orgs of the test's own.

On ClickHouse, a grant restored from before its revocation is revoked again at the record's
version, read whole under FINAL, typed from `system.columns` and inserted as a new version,
while another org's row of the same key is left as it is; a bounded `memory.clear`
tombstones only the rows written before it; a redaction of a version the restore made the
live head again is listed, not applied; a user's erasure runs again in-process and its
residue census counts nothing left; and a dry run of a revocation, a clear and an erasure
leaves every table of the org as it was. Under the Postgres authority, on a database of
the test's own, the outbox rows the journal lacks are appended under the drainer's lease,
and the grant's Postgres head takes the revocation as an update guarded by its version.

The journal is a bucket store whose objects are held in memory (`tests/fixtures/governance`),
signed and sealed as on a bucket.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator, Iterator, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import pytest

from server.cli import journal_replay
from server.cli.journal_replay import JournalRun
from server.core import governance_journal, pg
from server.core import governance_journal_store as journal_store
from server.core.ch import CHClient, get_client
from server.core.governance_fields import classify, record_key
from server.settings import settings
from tests.fixtures.governance import MemoryJournalStore, genesis_pending, journal_env, outbox_row
from tests.integration._pg_database import own_database
from tests.integration._resources import unique_org

pytestmark = pytest.mark.asyncio

Restored = Literal["clickhouse", "postgres"]

GRANTS = "loom.namespace_grants"
NAMESPACE = "team"
SUBJECT = "ada@example.com"
COVERED = "2026-01-01T00:00:00.000000Z"
# The backup's point, and when the revocation it lacks was committed.
POINT = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=1)
REVOKED_AT = POINT + timedelta(minutes=30, milliseconds=250)
ERASED_AT = REVOKED_AT + timedelta(minutes=5)


def _ns(at: datetime) -> int:
    return int(at.timestamp() * 10**9)


def _grant(org: str) -> dict[str, Any]:
    """An active admin grant as the backup holds it, written before the point."""
    return {
        "org": org,
        "namespace": NAMESPACE,
        "subject": SUBJECT,
        "role": "admin",
        "granted_by": "owner@example.com",
        "granted_at": POINT - timedelta(days=1),
        "revoked_at": None,
        "version": _ns(POINT - timedelta(days=1)),
        "status": "active",
    }


def _write_memory(
    ch_client: Any,
    org: str,
    key: str,
    written: datetime,
    *,
    user_id: str = "reader",
    memory_id: str | None = None,
) -> None:
    """A memory row of `user_id` that the backup holds, written at `written`."""
    row = {
        "org": org,
        "namespace": NAMESPACE,
        "agent": "writer",
        "user_id": user_id,
        "session_id": "session",
        "memory_key": key,
        "memory_id": memory_id or str(uuid.uuid4()),
        "value": json.dumps(key),
        "version": _ns(written),
        "updated_at": written.replace(microsecond=0, tzinfo=None),
    }
    ch_client.insert("loom.memory", [list(row.values())], column_names=list(row))


def _live_memory(ch_client: Any, org: str) -> list[tuple[str, str]]:
    return ch_client.query(
        "SELECT user_id, memory_key FROM loom.memory FINAL WHERE org = {org:String} "
        "AND tombstoned_at IS NULL ORDER BY user_id, memory_key",
        parameters={"org": org},
        settings={"select_sequential_consistency": 1},
    ).result_rows


def _erasure(org: str, erasure_id: str, user_id: str) -> dict[str, Any]:
    """The record of `user_id`'s erasure, as its saga writes it once it starts."""
    body = {"erasure_id": erasure_id, "scope_type": "user_id", "scope_value": user_id}
    record_id = governance_journal.erasure_record_id(erasure_id)
    row = outbox_row(ERASED_AT, body=body, kind="erasure.request", record_id=record_id)
    return {**row, "org": org, "namespace": ""}


def _receipt(org: str, erasure_id: str) -> dict[str, Any]:
    """A completion record of that erasure: the fields a replay reads, not every one its
    saga writes."""
    done = ERASED_AT + timedelta(minutes=1)
    body = {
        "erasure_id": erasure_id,
        "scope_type": "user_id",
        "requester": "dpo@example.com",
        "urgency": "urgent",
        "requested_at": ERASED_AT.isoformat(timespec="milliseconds"),
        "completed_at": done.isoformat(timespec="milliseconds"),
        "steps_completed": ["memory.tombstone"],
        "residue": 0,
        "mirror_marked": False,
    }
    record_id = governance_journal.stable_record_id("erasure.receipt", erasure_id)
    row = outbox_row(done, body=body, kind="erasure.receipt", record_id=record_id)
    return {**row, "org": org, "namespace": ""}


def _counts(ch_client: Any, org: str) -> dict[str, int]:
    """The rows of `org`, every version counted, in each table with an `org` column."""
    tables = ch_client.query(
        "SELECT DISTINCT c.table FROM system.columns AS c INNER JOIN system.tables AS t "
        "ON t.database = c.database AND t.name = c.table "
        "WHERE c.database = currentDatabase() AND c.name = 'org' "
        "AND t.engine LIKE '%MergeTree'"
    ).result_rows
    counts = {}
    for (table,) in tables:
        (n,) = ch_client.query(
            f"SELECT count() FROM loom.{table} WHERE org = {{org:String}}",
            parameters={"org": org},
            settings={"select_sequential_consistency": 1},
        ).result_rows[0]
        if n:
            counts[table] = n
    return counts


def _revocation(org: str) -> dict[str, Any]:
    """The body of the grant's revocation, as its governed write records it."""
    old = _grant(org)
    new = {**old, "status": "revoked", "revoked_at": REVOKED_AT.replace(microsecond=0)}
    fields = classify(GRANTS, old, new).restrictive
    assert fields, "a revocation restricts"
    return {"rows": [{"key": record_key(GRANTS, old), "fields": fields}]}


async def _journal(
    rows: Sequence[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> MemoryJournalStore:
    """A journal holding its genesis, covering changes from before the point, then `rows`."""
    st = MemoryJournalStore()
    genesis = genesis_pending(journal_env(monkeypatch), coverage_start=COVERED)
    await st.append([genesis, *(journal_store.Pending.from_row(r) for r in rows)])
    return st


def _run(st: journal_store.JournalStore, restored: Restored, *, apply: bool) -> JournalRun:
    points = journal_replay.parse_points([POINT.isoformat()])
    report = journal_replay.new_report(restored, points, apply=apply, store=st.kind)
    return JournalRun(points, report, st)


async def _replayed(
    st: journal_store.JournalStore, restored: Restored, *, apply: bool, ch: Any, drain: bool = False
) -> JournalRun:
    """A run verified, drained when `drain` (only an outbox of the test's own: the
    session's holds every test's rows), its widening changes' rows read, and replayed."""
    run = _run(st, restored, apply=apply)
    assert await run.prepare(restored) == 0
    assert run.report.recovery_target_met, run.report.recovery_target_reasons
    if drain:
        assert await run.drain(apply=apply, ch=ch) == 0
    await run.read_widening_heads(restored, ch=ch)
    assert await run.replay(restored, apply=apply, ch=ch) == 0
    return run


def _statuses(run: JournalRun) -> list[str]:
    return [r.status for r in run.report.restrictive]


@pytest.fixture
def clickhouse_only(monkeypatch: pytest.MonkeyPatch, ch_target_required: None) -> Iterator[None]:
    """A deployment under the ClickHouse authority, with a journal store. Under the Postgres
    authority the heads of grants and of memory are in Postgres, so a replay of a restored
    ClickHouse skips their records and runs no census; the last case covers that authority."""
    if pg.enabled():
        pytest.skip("ClickHouse-only: the Postgres authority's case is the last one")
    monkeypatch.setattr(settings, "governance_journal_store", "bucket")
    yield


@pytest.fixture
async def ch() -> AsyncIterator[CHClient]:
    client = CHClient()
    await client.connect()
    try:
        yield client
    finally:
        await client.disconnect()


def _grant_row(ch_client: Any, org: str) -> dict[str, Any]:
    result = ch_client.query(
        "SELECT status, revoked_at, version FROM loom.namespace_grants FINAL "
        "WHERE org = {org:String} AND namespace = {ns:String} AND subject = {s:String}",
        parameters={"org": org, "ns": NAMESPACE, "s": SUBJECT},
        settings={"select_sequential_consistency": 1},
    )
    (row,) = result.result_rows
    return dict(zip(result.column_names, row, strict=True))


async def test_a_restored_grant_is_revoked_again_at_its_records_version(
    clickhouse_only: None, ch: CHClient, ch_client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dry run lists the revocation and writes nothing; the apply writes one version at
    the record's commit, over that org's row alone; a second apply finds it held."""
    org, other = unique_org("reconcile-grant"), unique_org("reconcile-other")
    rows = [_grant(org), _grant(other)]
    ch_client.insert(GRANTS, [list(r.values()) for r in rows], column_names=list(rows[0]))
    revoke = {**outbox_row(REVOKED_AT, body=_revocation(org), kind="namespace_grants"), "org": org}
    st = await _journal([revoke], monkeypatch)
    before, untouched = _grant_row(ch_client, org), _grant_row(ch_client, other)

    dry = await _replayed(st, "clickhouse", apply=False, ch=ch)
    assert _statuses(dry) == ["would apply"]
    assert _grant_row(ch_client, org) == before

    assert _statuses(await _replayed(st, "clickhouse", apply=True, ch=ch)) == ["applied"]
    after = _grant_row(ch_client, org)
    assert after["status"] == "revoked"
    assert after["revoked_at"].replace(tzinfo=None) == REVOKED_AT.replace(
        microsecond=0, tzinfo=None
    )
    assert after["version"] == _ns(REVOKED_AT)
    assert _grant_row(ch_client, other) == untouched

    assert _statuses(await _replayed(st, "clickhouse", apply=True, ch=ch)) == ["held"]


async def test_a_bounded_clear_tombstones_only_the_rows_written_before_it(
    clickhouse_only: None, ch: CHClient, ch_client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    org = unique_org("reconcile-clear")
    cleared_at = REVOKED_AT
    _write_memory(ch_client, org, "old", cleared_at - timedelta(minutes=5))
    _write_memory(ch_client, org, "same_second", cleared_at - timedelta(milliseconds=200))
    _write_memory(ch_client, org, "new", cleared_at + timedelta(milliseconds=100))
    st = await _journal([_clear(org, cleared_at)], monkeypatch)
    assert _statuses(await _replayed(st, "clickhouse", apply=True, ch=ch)) == ["applied"]
    # Rows store whole seconds: the version stamp tells the rows of the clear's own
    # second apart.
    assert _live_memory(ch_client, org) == [("reader", "new")]


async def test_a_redaction_of_the_restored_live_head_is_listed_not_applied(
    clickhouse_only: None, ch: CHClient, ch_client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A redaction scrubbed a version once a later write had replaced it, and the restore
    lost that write, so the version is the live head again. A redaction refuses a live
    head and no other store holds it redacted: a dry run and an apply list it for the
    operator, the recovery target is not met, and nothing is written."""
    await get_client().connect()
    org = unique_org("reconcile-redact")
    memory_id, written = str(uuid.uuid4()), POINT - timedelta(hours=1)
    _write_memory(ch_client, org, "leaked", written, memory_id=memory_id)
    body = {"ids": [memory_id], "version": _ns(written)}
    redact = {**outbox_row(REVOKED_AT, body=body, kind="memory.redact"), "org": org}
    st = await _journal([redact], monkeypatch)
    before = _counts(ch_client, org)
    for apply in (False, True):
        run = await _replayed(st, "clickhouse", apply=apply, ch=ch)
        assert _statuses(run) == ["re-issue"]
        assert run.report.restrictive[0].detail == journal_replay.REDACTED_HEAD
        assert not run.report.recovery_target_met
    assert _counts(ch_client, org) == before


def _clear(org: str, cleared_at: datetime) -> dict[str, Any]:
    """The record of a `memory.clear` of user `reader`'s rows, run at `cleared_at`."""
    body = {
        "agent": "*",
        "user_id": "reader",
        "session_id": "*",
        "before": cleared_at.replace(tzinfo=None).isoformat(),
    }
    return {**outbox_row(cleared_at, body=body, kind="memory.clear"), "org": org}


async def test_an_erasure_runs_again_and_its_census_finds_nothing_left(
    clickhouse_only: None, ch: CHClient, ch_client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a ClickHouse-only deployment the restore took back a completed erasure: its record
    and receipt run it again, which takes the user's rows the backup held and leaves another
    user's, and the residue census, bounded at the second the erasure was recorded in,
    counts none."""
    await get_client().connect()
    org = unique_org("reconcile-erase")
    _write_memory(ch_client, org, "theirs", POINT - timedelta(hours=1), user_id="ada")
    _write_memory(ch_client, org, "kept", POINT - timedelta(hours=1))
    erasure_id = str(uuid.uuid4())
    records = [_erasure(org, erasure_id, "ada"), _receipt(org, erasure_id)]
    st = await _journal(records, monkeypatch)
    run = await _replayed(st, "clickhouse", apply=True, ch=ch)
    assert _statuses(run) == ["applied"]
    assert await run.census() == 0
    assert [(c.erasure_id, c.rows) for c in run.report.census] == [(erasure_id, 0)]
    assert _live_memory(ch_client, org) == [("reader", "kept")]


async def test_a_dry_run_leaves_every_table_the_apply_writes_as_it_was(
    clickhouse_only: None, ch: CHClient, ch_client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dry run of a grant revocation, a bounded clear and a user's erasure lists each and
    leaves the rows of every table of the org as they were, counted version by version; the
    apply then writes the grant's version, the clear's tombstones and the erasure's ledger
    rows."""
    await get_client().connect()
    org = unique_org("reconcile-dry")
    grant = _grant(org)
    ch_client.insert(GRANTS, [list(grant.values())], column_names=list(grant))
    _write_memory(ch_client, org, "old", REVOKED_AT - timedelta(minutes=5))
    revoke = {**outbox_row(REVOKED_AT, body=_revocation(org), kind="namespace_grants"), "org": org}
    records = [revoke, _clear(org, REVOKED_AT), _erasure(org, str(uuid.uuid4()), "ada")]
    st = await _journal(records, monkeypatch)
    before = _counts(ch_client, org)

    dry = await _replayed(st, "clickhouse", apply=False, ch=ch)
    assert _statuses(dry) == ["would apply"] * 3
    assert _counts(ch_client, org) == before

    assert _statuses(await _replayed(st, "clickhouse", apply=True, ch=ch)) == ["applied"] * 3
    after = _counts(ch_client, org)
    grew = {t for t, n in after.items() if n > before.get(t, 0)}
    assert {"namespace_grants", "memory", "erasure_requests"} <= grew


@pytest.fixture
async def postgres_authority(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[str]:
    """This process under the Postgres authority on a database of the test's own, with a
    journal store: the outbox is that database's."""
    async with own_database() as target:
        await pg.close_pool()
        monkeypatch.setattr(settings, "pg_dsn", target)
        monkeypatch.setattr(settings, "storage_authority", "postgres")
        monkeypatch.setattr(settings, "governance_journal_store", "bucket")
        monkeypatch.setattr(settings, "cell", "")
        try:
            yield target
        finally:
            await pg.close_pool()


async def test_under_the_postgres_authority_the_outbox_is_drained_and_the_head_revoked(
    postgres_authority: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a Postgres restore the outbox holds a revocation the journal lacks: it is
    appended under the drainer's lease and verified, and the grant's head takes it as an
    update at the record's version."""
    org = unique_org("reconcile-pg")
    grant = _grant(org)
    columns = list(grant)
    with governance_journal.ungoverned("the test seeds the head a backup restored"):
        await pg.execute(
            f"INSERT INTO {GRANTS} ({', '.join(columns)}) "
            f"VALUES ({', '.join(f'${i}' for i in range(1, len(columns) + 1))})",
            *grant.values(),
        )
    (record_id,) = await governance_journal.record(
        governance_journal.Change(
            "namespace_grants",
            "restrictive",
            org,
            NAMESPACE,
            "namespace",
            _revocation(org),
            actor="owner@example.com",
        )
    )
    st = await _journal([], monkeypatch)
    run = await _replayed(st, "postgres", apply=True, ch=None, drain=True)
    assert _statuses(run) == ["applied"]
    assert (run.report.drained, run.report.drain) == ({"namespace_grants": 1}, "appended")
    assert [(r.record_id, r.source) for r in run.report.restrictive] == [(record_id, "outbox")]
    head = await st.head()
    assert head is not None and head.seq == 2
    row = await pg.fetchrow(
        f"SELECT status, revoked_at, version FROM {GRANTS} WHERE org = $1 AND subject = $2",
        org,
        SUBJECT,
    )
    committed = run.report.restrictive[0].committed_at
    assert row is not None and row["status"] == "revoked" and row["revoked_at"] is not None
    assert row["version"] >= _ns(committed)

    # The next run reads the revocation from the journal, and its head holds it.
    again = await _replayed(st, "postgres", apply=True, ch=None, drain=True)
    assert _statuses(again) == ["held"]
    assert again.report.drained == {}
