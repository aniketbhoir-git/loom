"""The table groups of a native backup (`server/core/backup_groups.py`): which tables each
group takes, the statements and paths `loom backup` builds, and the restorable set the
doctor line, `ops.health` and the backup age gauges read."""

from __future__ import annotations

import re
from datetime import datetime, timedelta

import pytest

from server.core import backup_groups as bg
from server.core.backup_groups import HeadRow
from server.core.governance_fields import GOVERNED_FIELDS
from server.core.paths import MIGRATIONS_DIR
from server.core.schema import table_rebuild as tr
from server.core.schema.journal import live_tables, migration_number, object_ddl, through_target
from tests.unit.schema_ddl import ddl, schema_text, tables, views

NOW = datetime(2026, 5, 3, 12, 0)

# The lists as native backups first took them, at the migration that created
# loom.backup_points: a backup taken since holds each of these tables under this group.
FIRST_GOVERNANCE: frozenset[str] = frozenset(
    {
        "loom.audit_checkpoints",
        "loom.audit_keys",
        "loom.audit_log",
        "loom.backup_points",
        "loom.blacklist",
        "loom.blacklist_version",
        "loom.code_repo_audience",
        "loom.code_repo_groups",
        "loom.code_repos",
        "loom.collections",
        "loom.delegation_consents",
        "loom.deployment_config",
        "loom.document_rules",
        "loom.erasure_hold_waits",
        "loom.erasure_requests",
        "loom.erasure_reversals",
        "loom.extraction_policies",
        "loom.governance_outbox",
        "loom.knowledge_group_members",
        "loom.knowledge_source_controls",
        "loom.knowledge_source_rules",
        "loom.knowledge_sources",
        "loom.legal_holds",
        "loom.machine_identities",
        "loom.namespace_grants",
        "loom.namespace_invites",
        "loom.namespace_policies",
        "loom.namespaces",
        "loom.org_admins",
        "loom.org_deletions",
        "loom.org_directory",
        "loom.org_retention",
        "loom.principal_groups",
        "loom.revoked_tokens",
        "loom.runtime_overrides",
        "loom.scim_users",
        "loom.service_accounts",
        "loom.signing_keys",
        "loom.speaker_suppressions",
        "loom.sql_access",
        "loom.sso_links",
        "loom.storage_authority",
    }
)
FIRST_MEMORY: frozenset[str] = frozenset(
    {
        "loom.corrections",
        "loom.entity_decisions",
        "loom.memory",
        "loom.memory_record_fields",
        "loom.memory_record_versions",
        "loom.memory_records",
        "loom.memory_refusals",
        "loom.memory_user_corrections",
        "loom.memory_versions",
        "loom.read_receipts",
        "loom.shared",
        "loom.shared_versions",
        "loom.working_memory",
    }
)


def _created_tables() -> set[str]:
    """Every `loom` table a migration of this build creates, dropped since or not."""
    return {
        f"loom.{name}"
        for path in MIGRATIONS_DIR.glob("*.sql")
        for op, kind, name in object_ddl(path.read_text("utf-8"))
        if op == "create" and kind == "table" and "." not in name
    }


def test_the_lists_are_disjoint_and_name_tables_a_migration_created() -> None:
    """A table a later migration drops stays listed: a restore of a backup taken before
    the drop migrates to that backup's head, where the table exists, and takes it from
    its group's backup."""
    assert not bg.GOVERNANCE_TABLES & bg.MEMORY_TABLES
    assert sorted((bg.GOVERNANCE_TABLES | bg.MEMORY_TABLES) - _created_tables()) == []


def test_a_table_joins_a_group_when_it_lands_and_never_moves() -> None:
    """A restore takes each group's tables from the lists of the build that runs it, at the
    layout each path names. A table that left the group an older backup holds it under
    would be named in the RESTORE of a group whose backup lacks it, which fails
    (`Table ... not found in backup`), and the backup of its old group would restore it
    nowhere. A table that joins a second group is a declared move: its first group's
    backups hold it at every layout, the second group's from the move's layout on."""
    (created,) = MIGRATIONS_DIR.glob("*_backup_points.sql")
    first = migration_number(created.name)
    assert first is not None
    at_first = {
        f"loom.{t}" for t in live_tables(through_target(MIGRATIONS_DIR.glob("*.sql"), first))
    }
    for group, listed, first_listed in (
        ("governance", bg.GOVERNANCE_TABLES, FIRST_GOVERNANCE),
        ("memory", bg.MEMORY_TABLES, FIRST_MEMORY),
    ):
        left = sorted(first_listed - listed)
        assert left == [], f"{left} left {group}: no restore of an older {group} backup holds them"
    joined = (bg.GOVERNANCE_TABLES | bg.MEMORY_TABLES) - FIRST_GOVERNANCE - FIRST_MEMORY
    moved = sorted(joined & at_first)
    assert moved == sorted(m.table for m in bg.MOVES if m.table in at_first), (
        f"{moved} were content tables when native backups began: a restore of an older backup "
        "would name them in a group whose backup lacks them. A table joins a group in the "
        "change that creates it, or another one as a declared move (MOVES)"
    )
    assert len({m.table for m in bg.MOVES}) == len(bg.MOVES), "a table moves once"
    assert sorted({m.layout for m in bg.MOVES}) == list(range(1, bg.LAYOUT + 1))
    layouts = range(bg.LAYOUT + 1)
    for move in bg.MOVES:
        if move.table in at_first:
            assert move.first == "content", "a table leaves no list it was in (FIRST_*)"
        assert move.to == bg.group_of(move.table) != move.first
        assert [bg.holds(move.first, move.table, n) for n in layouts] == [True for _ in layouts]
        assert [bg.holds(move.to, move.table, n) for n in layouts] == [
            n >= move.layout for n in layouts
        ]
        assert bg.groups_holding(move.table) == tuple(
            g for g in bg.GROUPS if g in (move.first, move.to)
        )


def test_every_governed_table_is_backed_up_every_30_minutes() -> None:
    governed = {table for table, _ in GOVERNED_FIELDS}
    frequent = bg.GOVERNANCE_TABLES | bg.MEMORY_TABLES
    assert sorted(governed - frequent) == []


def test_the_address_history_is_restored_to_the_point_of_the_person_stores_beside_it() -> None:
    """Fails when the address history is backed up apart from the provisioning users and
    the keep-out entries: a restore then takes a user row newer than the history, and an
    address a write dropped in between is in neither, so the mail guard admits a mailbox
    that was a person's."""
    guarded = ("loom.scim_users", "loom.speaker_suppressions", "loom.person_address_history")
    assert {bg.group_of(t) for t in guarded} == {"governance"}


def test_one_failed_30_minute_backup_stays_inside_the_recovery_point() -> None:
    for group in ("governance", "memory"):
        assert bg.BACKUP_INTERVAL[group] == timedelta(minutes=30)
        assert bg.RECOVERY_POINT[group] >= 2 * bg.BACKUP_INTERVAL[group]


def test_only_coordination_tables_are_left_out() -> None:
    keeper = {f"loom.{t}" for t in tables() if re.search(r"^ENGINE = KeeperMap", ddl(t), re.M)}
    runner = {t for t in bg.NOT_BACKED_UP if t.startswith("loom._")}
    assert set(bg.NOT_BACKED_UP) == keeper | runner
    assert bg.tables_of("content", ["loom.instances", "loom._migrations", "loom.memory"]) == []


def test_every_materialized_view_writes_to_a_table_of_its_own() -> None:
    # No `.inner` table holds a view's rows, so leaving them out loses nothing.
    for view in views():
        assert " TO loom." in ddl(view), view
    assert ".inner" not in schema_text()


def test_a_table_no_list_names_is_content() -> None:
    assert bg.group_of("loom.a_table_added_later") == "content"
    assert bg.group_of("loom.memory") == "memory"
    assert bg.group_of("loom.namespace_grants") == "governance"
    existing = ["loom.namespace_grants", "loom.memory", "loom.chunks", "loom.a_table_added_later"]
    assert bg.tables_of("content", existing) == ["loom.a_table_added_later", "loom.chunks"]
    assert bg.tables_of("governance", existing) == ["loom.namespace_grants"]


def test_a_rebuilds_twin_and_rollback_copy_are_left_out_of_every_group() -> None:
    """A restore restores only the tables the migrations create, and the rollback copy is
    the rebuild tool's to keep or drop."""
    live = ["loom.code_chunks", "loom.shared", "loom.namespace_grants"]
    copies = [t + suffix for t in live for suffix in (tr.TWIN_SUFFIX, tr.PRE_SUFFIX)]
    assert {group: bg.tables_of(group, [*live, *copies]) for group in bg.GROUPS} == {
        "governance": ["loom.namespace_grants"],
        "memory": ["loom.shared"],
        "content": ["loom.code_chunks"],
    }


def test_every_table_a_migration_creates_is_backed_up_but_coordination_state() -> None:
    """So no table of the schema has a name `tables_of` leaves out as a rebuild's copy."""
    created = _created_tables()
    taken = {t for group in bg.GROUPS for t in bg.tables_of(group, created)}
    left = created - taken - bg.NOT_BACKED_UP.keys()
    assert sorted(t for t in left if not t.startswith("loom._")) == []


@pytest.mark.parametrize(
    ("setting", "dest"),
    [
        ("s3:backups_nc", "S3(backups_nc, 'memory/20260503T120000000Z-m340-g1/')"),
        ("disk:backups", "Disk('backups', 'memory/20260503T120000000Z-m340-g1/')"),
    ],
)
def test_a_destination_is_built_from_the_setting_and_a_path(setting: str, dest: str) -> None:
    path = bg.backup_path("memory", NOW, 340, None, retake=False)
    assert bg.destination(setting, path) == dest


@pytest.mark.parametrize(
    ("setting", "path"),
    [
        ("s3:x'; DROP TABLE loom.memory --", "memory/20260503T120000000Z-m340"),
        ("ftp:backups", "memory/20260503T120000000Z-m340"),
        ("disk:backups", "memory/../../etc"),
        ("", "memory/20260503T120000000Z-m340"),
    ],
)
def test_a_destination_takes_no_other_text(setting: str, path: str) -> None:
    with pytest.raises(ValueError, match="s3:<named collection> or disk:<backup disk>"):
        bg.destination(setting, path)


def test_the_statements_name_each_table_and_the_id() -> None:
    dest = "Disk('backups', 'content/x/')"
    tables_ = ["loom.chunks", "loom.documents"]
    assert bg.backup_statement(tables_, dest, backup_id="loom-1", base=None) == (
        "BACKUP TABLE loom.chunks, TABLE loom.documents TO Disk('backups', 'content/x/') "
        "SETTINGS id = 'loom-1' ASYNC"
    )
    based = bg.backup_statement(tables_, dest, backup_id="loom-2", base="Disk('backups', 'b/')")
    assert based.endswith("SETTINGS id = 'loom-2', base_backup = Disk('backups', 'b/') ASYNC")
    # ClickHouse refuses a table whose definition differs from the backup's.
    assert bg.restore_statement(tables_, dest, restore_id="r-1") == (
        "RESTORE TABLE loom.chunks, TABLE loom.documents FROM Disk('backups', 'content/x/') "
        "SETTINGS id = 'r-1' ASYNC"
    )
    # The definitions alone go into copies the `_` prefix keeps out of every backup.
    copies = bg.structure_copies(tables_, "a1b2")
    assert copies == {
        "loom.chunks": "loom._restore_a1b2_chunks",
        "loom.documents": "loom._restore_a1b2_documents",
    }
    assert bg.tables_of("content", copies.values()) == []
    assert bg.structure_statement(copies, dest, restore_id="r-2") == (
        "RESTORE TABLE loom.chunks AS loom._restore_a1b2_chunks, TABLE loom.documents AS "
        "loom._restore_a1b2_documents FROM Disk('backups', 'content/x/') "
        "SETTINGS id = 'r-2', structure_only = 1 ASYNC"
    )


def test_a_path_round_trips_its_point_head_layout_in_flight_start_and_retake() -> None:
    since = datetime(2026, 4, 30, 23, 59, 58, 125000)
    point = datetime(2026, 5, 3, 12, 0, 1, 7000)
    path = bg.backup_path("governance", point, 212, since, retake=True)
    assert path == "governance/20260503T120001007Z-m212-g1-i20260430T235958125Z-r1"
    parsed = bg.parse_path(path)
    assert (parsed.group, parsed.point, parsed.head, parsed.layout, parsed.in_flight_since) == (
        "governance",
        point,
        212,
        bg.LAYOUT,
        since,
    )
    assert parsed.retake and parsed.path == path and parsed.replay_from == since
    plain = bg.parse_path(bg.backup_path("content", point, 212, None, retake=False))
    assert not plain.retake and plain.replay_from == point and not plain.path.endswith("-r1")
    # A path a build before the first move wrote names no layout: layout 0.
    untagged = "governance/20260503T120001007Z-m212-i20260430T235958125Z-r1"
    assert bg.parse_path(untagged).layout == 0 and bg.parse_path(untagged).path == untagged


# The path pattern of a build before the first move.
_BEFORE_LAYOUTS = re.compile(
    r"^(?P<group>governance|memory|content)/(?P<point>\d{8}T\d{9})Z-m(?P<head>\d+)"
    r"(?:-i(?P<in_flight>\d{8}T\d{9})Z)?(?P<retake>-r1)?$"
)


@pytest.mark.parametrize("since", [None, datetime(2026, 4, 30, 23, 59, 58, 125000)])
@pytest.mark.parametrize("retake", [False, True])
def test_a_build_before_the_first_move_refuses_a_path_that_names_a_layout(
    since: datetime | None, retake: bool
) -> None:
    """Such a build reads each group's tables from its own lists, which lack the moves: its
    pattern does not match a path that names a layout, so its `loom backup restore` refuses
    the path before any statement (`parse_path`), and its run takes no such backup as a
    base. A path without one, which it may write on a newer build's schema during a rolling
    upgrade, it reads as it always did."""
    point = datetime(2026, 5, 3, 12, 0, 1, 7000)
    tagged = bg.backup_path("governance", point, 212, since, retake=retake)
    assert _BEFORE_LAYOUTS.fullmatch(tagged) is None
    untagged = bg.backup_path("governance", point, 212, since, retake=retake, layout=0)
    assert _BEFORE_LAYOUTS.fullmatch(untagged) is not None
    assert bg.parse_path(untagged).layout == 0


LABELS = "loom.namespace_label_settings"
_EXISTING = [LABELS, "loom.namespace_grants", "loom.memory", "loom.chunks"]


@pytest.mark.parametrize(
    ("layouts", "source"),
    [
        # Paths a build before the move wrote: the content backup holds the label settings.
        ({"governance": 0, "memory": 0, "content": 0}, "content"),
        # Paths of this build: both hold them, and they come from the governance backup.
        ({"governance": 1, "memory": 1, "content": 1}, "governance"),
        # Paths of one head that builds on either side of the move wrote, as during a
        # rolling upgrade: whichever path holds them, the newer where both do.
        ({"governance": 1, "memory": 0, "content": 0}, "governance"),
        ({"governance": 0, "memory": 1, "content": 1}, "content"),
        ({"governance": 1}, "governance"),
        ({"content": 0}, "content"),
        ({"content": 1}, "content"),
    ],
)
def test_a_restore_takes_a_moved_table_from_one_path_by_the_layouts_they_name(
    layouts: dict[bg.Group, int], source: bg.Group
) -> None:
    restore = bg.Restore(layouts)
    taken = {g: restore.tables(g, _EXISTING) for g in layouts}
    assert restore.source(LABELS) == source
    assert [g for g, tables in taken.items() if LABELS in tables] == [source]
    others = {
        "loom.namespace_grants": "governance",
        "loom.memory": "memory",
        "loom.chunks": "content",
    }
    for table, group in others.items():
        assert [g for g, tables in taken.items() if table in tables] == (
            [group] if group in layouts else []
        )
    assert (LABELS in restore.listed("governance")) == (source == "governance")


def test_a_restore_whose_paths_lack_a_moved_table_leaves_it_as_the_migrate_wrote_it() -> None:
    """A governance path written before the move, with no content path: the label settings
    are in no path, as before the move, and their ledger entries are cut at the point of the
    group with no path, the oldest."""
    restore = bg.Restore({"governance": 0, "memory": 0})
    assert restore.tables("governance", _EXISTING) == ["loom.namespace_grants"]
    assert restore.source(LABELS) == "content"
    assert LABELS not in restore.listed("governance") + restore.listed("memory")


def test_this_builds_backups_hold_a_moved_table_in_both_groups() -> None:
    assert bg.tables_of("governance", _EXISTING) == ["loom.namespace_grants", LABELS]
    assert bg.tables_of("content", _EXISTING) == ["loom.chunks", LABELS]
    assert bg.tables_of("governance", _EXISTING, 0) == ["loom.namespace_grants"]
    assert bg.tables_of("content", _EXISTING, 0) == ["loom.chunks", LABELS]


@pytest.mark.parametrize(
    "path",
    [
        "governance/20260503T120001007Z",
        "memory/20260503T120001007Z-m212/extra",
        "drill/20260503T120001007Z-m212",
        "memory/20260503T120001007Z-m212-r2",
        "../memory/20260503T120001007Z-m212",
        # Layout 0 is a path with no tag, and the tag stands before the other two.
        "memory/20260503T120001007Z-m212-g0",
        "memory/20260503T120001007Z-m212-g01",
        "memory/20260503T120001007Z-m212-r1-g1",
    ],
)
def test_parse_path_refuses_any_other_text(path: str) -> None:
    with pytest.raises(ValueError, match="is not a path loom backup run wrote"):
        bg.parse_path(path)


def _row(group: str, head: int, newest: datetime | None, oldest: datetime) -> HeadRow:
    return HeadRow(group, head, newest, oldest)  # type: ignore[arg-type]


def _at(minutes: int) -> datetime:
    return NOW - timedelta(minutes=minutes)


def test_the_restorable_set_stays_at_the_head_every_group_has_a_backup_at() -> None:
    rows = [
        _row("governance", 1, _at(100), _at(2000)),
        _row("governance", 2, _at(10), _at(90)),
        _row("memory", 1, _at(100), _at(2000)),
        _row("memory", 2, _at(12), _at(90)),
        _row("content", 1, _at(300), _at(2000)),
    ]
    reading = bg.restorable_set(rows)
    assert reading.head == 1 and reading.newest_head == 2
    assert dict(reading.points) == {"governance": _at(100), "memory": _at(100), "content": _at(300)}
    assert reading.behind == ("content",) and reading.age_from == reading.points
    # A content backup still running at head 2 changes nothing.
    running = bg.restorable_set([*rows, _row("content", 2, None, _at(20))])
    assert running.head == 1 and dict(running.points) == dict(reading.points)
    # Once it completes, the set moves to head 2.
    done = bg.restorable_set([*rows, _row("content", 2, _at(5), _at(20))])
    assert done.head == 2 and done.behind == ()
    assert dict(done.points) == {"governance": _at(10), "memory": _at(12), "content": _at(5)}


def test_a_group_with_only_failed_rows_has_no_restorable_point() -> None:
    rows = [
        _row("governance", 3, _at(10), _at(400)),
        _row("memory", 3, _at(10), _at(400)),
        _row("content", 3, None, _at(700)),
    ]
    reading = bg.restorable_set(rows)
    assert reading.head == 3 and set(reading.points) == {"governance", "memory"}
    assert reading.age_from["content"] == _at(700)


def test_no_shared_head_ages_every_group_from_its_oldest_row() -> None:
    rows = [_row("governance", 4, _at(10), _at(50)), _row("memory", 5, _at(20), _at(60))]
    reading = bg.restorable_set(rows)
    assert reading.head is None and dict(reading.points) == {} and reading.newest_head == 5
    assert dict(reading.age_from) == {"governance": _at(50), "memory": _at(60)}
    assert "content" not in reading.age_from  # a group with no row has no reading
    empty = bg.restorable_set([])
    assert (empty.head, empty.newest_head, dict(empty.age_from)) == (None, None, {})


def test_the_gauges_publish_each_group_with_a_row() -> None:
    reading = bg.restorable_set(
        [_row("governance", 1, _at(61), _at(900)), _row("memory", 1, _at(5), _at(900))]
    )
    series = bg.age_series(reading, NOW)
    assert series["backup_point_age_seconds"] == [
        (3660.0, {"table_group": "governance"}),
        (300.0, {"table_group": "memory"}),
    ]
    assert series["backup_recovery_point_seconds"] == [
        (3600.0, {"table_group": "governance"}),
        (3600.0, {"table_group": "memory"}),
    ]
    assert bg.age_series(bg.restorable_set([]), NOW) == {
        "backup_point_age_seconds": [],
        "backup_recovery_point_seconds": [],
    }


def test_the_check_reads_points_only_and_names_the_groups_behind() -> None:
    rows = [
        _row("governance", 211, _at(12), _at(900)),
        _row("governance", 212, _at(5), _at(30)),
        _row("memory", 211, _at(12), _at(900)),
        _row("content", 211, None, _at(900)),
    ]
    status, detail, repair = bg.backups_check(bg.restorable_set(rows), NOW)
    assert status == "fail" and "loom backup run" in repair
    assert detail.startswith(
        "restorable at migration head 211: governance 12m ago, memory 12m ago, "
        "content: no restorable point (recovery points 1h, 1h, 24h); head 212 waits for a "
        "backup of memory, content"
    )
    assert detail.endswith("past the recovery point: content")
    assert "15h" not in detail  # never an age from age_from


def test_the_check_is_ok_within_every_recovery_point_and_warns_with_no_row() -> None:
    rows = [
        _row("governance", 7, _at(20), _at(900)),
        _row("memory", 7, _at(20), _at(900)),
        _row("content", 7, _at(180), _at(900)),
    ]
    assert bg.backups_check(bg.restorable_set(rows), NOW)[:2] == (
        "ok",
        "restorable at migration head 7: governance 20m ago, memory 20m ago, content 3h ago "
        "(recovery points 1h, 1h, 24h)",
    )
    assert bg.backups_check(bg.restorable_set([]), NOW)[:2] == ("warn", bg.NONE_RECORDED)
    late = [*rows[:2], _row("content", 7, _at(25 * 60), _at(2000))]
    assert bg.backups_check(bg.restorable_set(late), NOW)[0] == "fail"
    apart = [_row("governance", 4, _at(10), _at(50)), _row("memory", 5, _at(20), _at(60))]
    assert bg.backups_check(bg.restorable_set(apart), NOW)[:2] == (
        "fail",
        "no migration head at which every group has a completed backup (newest head 5)",
    )
