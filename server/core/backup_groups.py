"""The table groups a native backup takes, their recovery points, and the statements
`loom backup run` and `loom backup restore` send (`server/cli/backup.py`).

Every MergeTree table of the schema is in one group, and a declared move (`MOVES`) adds a
second: `governance` (grants, holds, revocations, the audit log, rules, the erasure ledger)
and `memory` (live memory, its versions and read receipts) are backed up every 30 minutes,
`content` (every other table, so a new one is backed up the day it lands) once a day. A
restore takes one path per group, all of one migration head (`restorable_set`). KeeperMap
tables and the migration runner's `_` tables hold coordination state no restore brings
back (`NOT_BACKED_UP`). A rebuild's twin `<t>_rebuild` and rollback copy
`<t>_pre_rebuild` (`server/core/schema/table_rebuild.py`) are left out too: a restore
restores only the tables the migrations create, and the rollback copy is the rebuild tool's
to keep or drop.

The retention ledgers (`loom.retention_restamps`, `loom.retention_backfills`,
`loom.retention_tables`) are content tables that record writes to the tables of every
group, each backed up at its own point. A restore therefore resets each ledger entry
written after the point of the group it took the entry's table from, so none records a
write the restored rows lack, and the workers apply it again
(`retention_state.reset_after_restore`).

A table joins a group in the change that creates it and never leaves it, even once a
migration drops it: a backup taken before a change still holds the table where its group
put it, and a dropped table stays listed because a restore of a backup taken before the
drop migrates to that backup's head, where the table exists again
(`tests/unit/test_backup_groups.py` pins the lists). A table that a later change must back
up more often joins a second group under a backup layout (`MOVES`): from that layout on,
`loom backup run` backs it up with both groups and names the layout in each path it writes
(`-g<layout>`). A restore takes each table from one path, read from the layouts its paths
name (`Restore`): from the group the table is in now where that group's path holds it, else
from the group it joined first, whose backups keep it. So every set of paths of one head
holds each moved table, whichever build wrote each path.

The layout is the writing build's own, never read from the schema. During a rolling upgrade
build N-1 runs `loom backup run` on N's schema: the path it writes names N's migration head
but no layout, and holds N-1's lists, which is what a restore reads from it. A build refuses
a path whose layout is newer than its own before any statement, and a build that predates
the tag refuses every tagged path the same way, since its path pattern does not match.

A table a change creates straight into `governance` or `memory` is no move, and its
rolling upgrade leaves a known gap: N-1 backs it up with the content group, whose list is
every table in neither of its own lists, so a governance or memory path N-1 writes at N's
head lacks it, and N's restore of that path fails at its `RESTORE` with `Table ... not
found in backup`. A restore of that group takes a path N wrote.

Pure: nothing here talks to ClickHouse.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final, Literal, get_args

from server.core.schema.table_rebuild import PRE_SUFFIX, TWIN_SUFFIX

Group = Literal["governance", "memory", "content"]
GROUPS: Final[tuple[Group, ...]] = get_args(Group)
CheckStatus = Literal["ok", "warn", "fail"]

# How old a group's newest restorable backup may be: the data a restore loses at most.
RECOVERY_POINT: Final[Mapping[Group, timedelta]] = {
    "governance": timedelta(hours=1),
    "memory": timedelta(hours=1),
    "content": timedelta(hours=24),
}
# The capacity class a deployment is sized for: up to 10 or 100 million vectors.
CapacityClass = Literal["10m", "100m"]
# How long a restore of every group may take, by capacity class: from an empty ClickHouse
# to the last reset vector index built again (`loom restore-drill run` measures it).
RECOVERY_TIME: Final[Mapping[CapacityClass, timedelta]] = {
    "10m": timedelta(hours=4),
    "100m": timedelta(hours=24),
}
# How often each group is backed up, half its recovery point or less, so one failed
# 30-minute backup stays inside it.
BACKUP_INTERVAL: Final[Mapping[Group, timedelta]] = {
    "governance": timedelta(minutes=30),
    "memory": timedelta(minutes=30),
    "content": timedelta(hours=24),
}
LONGEST_INTERVAL: Final = max(BACKUP_INTERVAL.values())
# An incremental backup's base is the group's last full one, at most this old.
FULL_EVERY: Final = timedelta(days=7)
# One 30-minute backup interval: a patch row left unfolded longer fires LoomPatchFoldBehind.
FOLD_BOUND: Final = timedelta(minutes=30)
# A partition whose oldest unfolded patch row is older than this is folded.
FOLD_AGE: Final = timedelta(minutes=10)
# A `running` row older than this is a run that ended without recording its end.
RUNNING_STALE: Final = timedelta(hours=12)

GOVERNANCE_TABLES: Final[frozenset[str]] = frozenset(
    {
        "loom.namespaces",
        "loom.namespace_grants",
        # A namespace's label settings, whose restrictive changes a restore must not lose
        # past the hour (`MOVES`).
        "loom.namespace_label_settings",
        "loom.namespace_invites",
        "loom.namespace_policies",
        "loom.collections",
        "loom.legal_holds",
        "loom.revoked_tokens",
        "loom.scim_users",
        # At the point of the provisioning users whose dropped addresses it keeps: a restore
        # takes no user row newer than the history that outlives it.
        "loom.person_address_history",
        "loom.principal_groups",
        "loom.org_admins",
        "loom.org_directory",
        "loom.org_retention",
        "loom.service_accounts",
        "loom.sso_links",
        "loom.signing_keys",
        "loom.machine_identities",
        "loom.runtime_overrides",
        "loom.blacklist",
        "loom.blacklist_version",
        "loom.document_rules",
        "loom.knowledge_sources",
        "loom.knowledge_source_rules",
        "loom.knowledge_source_controls",
        "loom.knowledge_group_members",
        "loom.code_repos",
        "loom.code_repo_groups",
        "loom.code_repo_audience",
        "loom.extraction_policies",
        "loom.sql_access",
        "loom.erasure_requests",
        "loom.erasure_reversals",
        "loom.erasure_hold_waits",
        "loom.speaker_suppressions",
        "loom.org_deletions",
        "loom.audit_log",
        "loom.audit_checkpoints",
        "loom.audit_keys",
        "loom.delegation_consents",
        "loom.deployment_config",
        "loom.storage_authority",
        "loom.governance_outbox",
        "loom.backup_points",
    }
)
MEMORY_TABLES: Final[frozenset[str]] = frozenset(
    {
        "loom.memory",
        "loom.memory_versions",
        "loom.memory_refusals",
        "loom.read_receipts",
        "loom.entity_decisions",
        "loom.corrections",
        "loom.memory_user_corrections",
        "loom.shared",
        "loom.shared_versions",
        "loom.memory_records",
        "loom.memory_record_versions",
        "loom.memory_record_fields",
        "loom.working_memory",
    }
)
_KEEPER: Final = (
    "KeeperMap coordination state at Keeper paths, which a restored deployment writes again"
)
NOT_BACKED_UP: Final[Mapping[str, str]] = {
    "loom.agent_run_claims": _KEEPER,
    "loom.cell_heartbeats": _KEEPER,
    "loom.control_state": _KEEPER,
    "loom.graph_projections": _KEEPER,
    "loom.instances": _KEEPER,
    "loom.knowledge_mirror_latch": _KEEPER,
    "loom.namespace_write_keys": _KEEPER,
    "loom.oauth_signin_state": _KEEPER,
    "loom.task_leases": _KEEPER,
    "loom.upstream_budgets_km": _KEEPER,
    "loom._migrations": "the migration ledger, which the restore's own `loom migrate` writes",
    "loom._migration_lock": "the migration runner's lock (KeeperMap)",
    "loom._provider_participants": "the live processes of a provider change; none at a restore",
}


@dataclass(frozen=True)
class Move:
    """A table that joined group `to` at backup layout `layout`, after it was in `first`: a
    backup of `to` holds it from that layout on, and every backup of `first` holds it
    still."""

    table: str
    first: Group
    to: Group
    layout: int


MOVES: Final[tuple[Move, ...]] = (
    # Governed (`governance_fields.GOVERNED_FIELDS`), and a content table since before native
    # backups began.
    Move("loom.namespace_label_settings", "content", "governance", 1),
)
# The backup layout `loom backup run` writes: the newest move's. Layout 0 is a path with no
# tag, as every build before the first move wrote.
LAYOUT: Final = max((m.layout for m in MOVES), default=0)


def group_of(table: str) -> Group:
    """The group of `loom.<name>`: content unless a list names it."""
    if table in GOVERNANCE_TABLES:
        return "governance"
    return "memory" if table in MEMORY_TABLES else "content"


def holds(group: Group, table: str, layout: int = LAYOUT) -> bool:
    """Whether a backup of `group` written at backup layout `layout` holds `table`, where
    the schema has it: a moved table in the group it joined first at every layout, and in
    the group it joined later from that move's layout on."""
    for move in MOVES:
        if move.table == table and group in (move.first, move.to):
            return group == move.first or layout >= move.layout
    return group_of(table) == group


def groups_holding(table: str) -> tuple[Group, ...]:
    """Every group whose backups hold `table` at this build's layout, in `GROUPS` order.
    Every group a backup of any layout holds it under is among these, since a moved table's
    first group holds it at every layout."""
    return tuple(g for g in GROUPS if holds(g, table))


def tables_of(group: Group, existing: Iterable[str], layout: int = LAYOUT) -> list[str]:
    """The tables of `group` at backup layout `layout` among `existing`, the schema's
    MergeTree-family tables (`system.tables`, as `loom.<name>`), in name order. Content is
    every table in neither list, and each moved table it held first: a new table is backed
    up the day it lands. A rebuild's twin `<t>_rebuild` and rollback copy `<t>_pre_rebuild`
    are in no group: every twin a rebuild fills and exchanges in takes its name from these
    suffixes, and no migration creates a table under either
    (`tests/unit/test_backup_groups.py` checks the second). No `loom._` table is in any group
    either: the migration runner's tables, a provider change's copies and a restore's
    structure copies."""
    return sorted(
        t
        for t in set(existing)
        if holds(group, t, layout)
        and t not in NOT_BACKED_UP
        and not t.startswith("loom._")
        and not t.endswith((TWIN_SUFFIX, PRE_SUFFIX))
    )


@dataclass(frozen=True)
class Restore:
    """A restore of one path per group of `layouts`, each with the backup layout its path
    names."""

    layouts: Mapping[Group, int]

    def source(self, table: str) -> Group:
        """The group whose path the restore takes `table` from: the group it is in now where
        that path holds it, else the other group whose path does. A table no path holds
        keeps what the migrate wrote, as the tables of a group with no path do: one of its
        groups that has no path, which it always has, since a path of a moved table's first
        group holds it at every layout."""
        named = [g for g in groups_holding(table) if g in self.layouts]
        found = [g for g in named if holds(g, table, self.layouts[g])]
        if found:
            return group_of(table) if group_of(table) in found else found[0]
        return next(g for g in groups_holding(table) if g not in named)

    def tables(self, group: Group, existing: Iterable[str]) -> list[str]:
        """The tables of `existing` the restore takes from the path of `group`."""
        return [
            t for t in tables_of(group, existing, self.layouts[group]) if self.source(t) == group
        ]

    def listed(self, group: Group) -> list[str]:
        """The tables a list or a move names whose rows the restore takes from `group`, or
        would were it given a path: a retention ledger entry of any other table is cut at
        the content point."""
        named = GOVERNANCE_TABLES | MEMORY_TABLES | {m.table for m in MOVES}
        return sorted(t for t in named if self.source(t) == group)


# `backup_destination`: a named collection on the deployment's bucket, or a backup disk.
DESTINATION_RE: Final = re.compile(r"^(s3|disk):([A-Za-z_][A-Za-z0-9_]{0,127})$")


def destination(setting: str, path: str) -> str:
    """The `BACKUP … TO` target for `path` under `backup_destination`. Both come from
    validated text: the setting's pattern and a path `backup_path` built, since a backup
    destination takes no query parameter."""
    m = DESTINATION_RE.fullmatch(setting)
    if m is None or PATH_RE.fullmatch(path) is None:
        raise ValueError("a backup destination is s3:<named collection> or disk:<backup disk>")
    kind, name = m.groups()
    return f"S3({name}, '{path}/')" if kind == "s3" else f"Disk('{name}', '{path}/')"


def _table_list(tables: list[str]) -> str:
    return ", ".join(f"TABLE {t}" for t in tables)


def backup_statement(tables: list[str], dest: str, *, backup_id: str, base: str | None) -> str:
    """One group's `BACKUP`, sent async and polled by id in `system.backups`."""
    extra = f", base_backup = {base}" if base else ""
    return f"BACKUP {_table_list(tables)} TO {dest} SETTINGS id = '{backup_id}'{extra} ASYNC"


def truncate_statement(table: str) -> str:
    """Empties a table of what a restore's own migrate wrote into it: `RESTORE` refuses a
    table that holds a row."""
    return f"TRUNCATE TABLE {table}"


def structure_copies(tables: Iterable[str], run: str) -> dict[str, str]:
    """`loom._restore_<run>_<name>` for each `loom.<name>`: the table a restore restores the
    definition alone of `loom.<name>` into. The `_` prefix keeps a copy that a restore cut
    short left out of every backup (`tables_of`)."""
    return {t: f"loom._restore_{run}_{t.removeprefix('loom.')}" for t in tables}


def structure_statement(copies: Mapping[str, str], dest: str, *, restore_id: str) -> str:
    """A `RESTORE` of the definitions alone of the backup's tables, each into the new table
    `copies` names for it, sent async and polled by id: a table takes its TTL at the backup
    from its copy, or is exchanged for the copy where its layout differs there."""
    tables = ", ".join(f"TABLE {t} AS {copy}" for t, copy in copies.items())
    return f"RESTORE {tables} FROM {dest} SETTINGS id = '{restore_id}', structure_only = 1 ASYNC"


def restore_statement(tables: list[str], dest: str, *, restore_id: str) -> str:
    """One group's `RESTORE` into the emptied tables of a fresh database, sent async and
    polled by id. `allow_different_table_def` stays 0: ClickHouse refuses a table whose
    definition differs from the backup's, such as a vector index of another width. What a
    running deployment changes apart from the migrations, the TTLs the retention settings
    set and a layout kept without the block-number columns, is taken from the backup before
    it (`structure_statement`)."""
    return f"RESTORE {_table_list(tables)} FROM {dest} SETTINGS id = '{restore_id}' ASYNC"


# A backup's path names what a restore needs and the backup cannot hold: its group, its
# point, the migration head it was taken at, the backup layout of the build that wrote it
# (none for layout 0), the oldest mutation in flight, and a retake.
STAMP: Final = "%Y%m%dT%H%M%S%f"
PATH_RE: Final = re.compile(
    r"^(?P<group>governance|memory|content)/(?P<point>\d{8}T\d{9})Z-m(?P<head>\d+)"
    r"(?:-g(?P<layout>[1-9]\d*))?(?:-i(?P<in_flight>\d{8}T\d{9})Z)?(?P<retake>-r1)?$"
)
# What every reason a restore's paths are refused for starts with (`parse_path`,
# `server.cli.backup.restore_refusal`).
RESTORE_PREFIX: Final = "loom backup restore: "


@dataclass(frozen=True)
class BackupPath:
    group: Group
    point: datetime
    head: int
    in_flight_since: datetime | None
    retake: bool = False
    layout: int = LAYOUT

    @property
    def path(self) -> str:
        """The path this was parsed from."""
        return backup_path(
            self.group,
            self.point,
            self.head,
            self.in_flight_since,
            retake=self.retake,
            layout=self.layout,
        )

    @property
    def replay_from(self) -> datetime:
        """Where a reconcile's replay of this backup starts: its point, or the creation of
        the oldest mutation that was in flight while it was taken."""
        return min(self.point, self.in_flight_since or self.point)


def _stamp(t: datetime) -> str:
    return t.strftime(STAMP)[:-3]  # milliseconds


def backup_path(
    group: Group,
    point: datetime,
    head: int,
    in_flight_since: datetime | None,
    *,
    retake: bool,
    layout: int = LAYOUT,
) -> str:
    """`<group>/<point>Z-m<head>[-g<layout>][-i<in_flight_since>Z][-r1]`, from server times
    and integers only, so no caller text reaches a statement. Layout 0 names none."""
    path = f"{group}/{_stamp(point)}Z-m{head}"
    if layout:
        path += f"-g{layout}"
    if in_flight_since is not None:
        path += f"-i{_stamp(in_flight_since)}Z"
    return path + ("-r1" if retake else "")


def _parsed_stamp(text: str) -> datetime:
    return datetime.strptime(text + "000", STAMP)


def parse_path(path: str) -> BackupPath:
    """The facts a path `backup_path` wrote names; ValueError for any other text."""
    m = PATH_RE.fullmatch(path)
    if m is None:
        raise ValueError(f"{RESTORE_PREFIX}{path} is not a path loom backup run wrote")
    in_flight = m["in_flight"]
    return BackupPath(
        group=m["group"],  # type: ignore[arg-type]  # the pattern admits only a Group
        point=_parsed_stamp(m["point"]),
        head=int(m["head"]),
        in_flight_since=_parsed_stamp(in_flight) if in_flight else None,
        retake=m["retake"] is not None,
        layout=int(m["layout"] or 0),
    )


@dataclass(frozen=True)
class HeadRow:
    """One (table_group, schema_head) of `loom.backup_points`."""

    table_group: Group
    head: int
    newest_completed: datetime | None
    oldest: datetime  # the oldest point of any status


@dataclass(frozen=True)
class RestorableSet:
    head: int | None  # the highest head at which every group with a completed point has one
    points: Mapping[Group, datetime]  # the newest completed point of each group at `head`
    newest_head: int | None  # the highest head any group has a completed point at
    behind: tuple[Group, ...]  # groups with no completed point at `newest_head`
    age_from: Mapping[Group, datetime]  # the alert's input only: points[g], else g's oldest row


def restorable_set(rows: Iterable[HeadRow]) -> RestorableSet:
    """What `loom backup restore` can take: one path per group, all of one migration head.
    `points` is the one reading of what is restorable; `age_from` falls back to a group's
    oldest row of any status so the backup age keeps rising where nothing is restorable,
    and no gate reads it. A group with no row is in neither."""
    rows = list(rows)
    seen: dict[Group, datetime] = {}
    completed: dict[int, dict[Group, datetime]] = {}
    for r in rows:
        seen[r.table_group] = min(r.oldest, seen.get(r.table_group, r.oldest))
        if r.newest_completed is not None:
            completed.setdefault(r.head, {})[r.table_group] = r.newest_completed
    with_points = {g for at_head in completed.values() for g in at_head}
    shared = [h for h, at_head in completed.items() if with_points <= at_head.keys()]
    head = max(shared, default=None)
    points = dict(completed[head]) if head is not None else {}
    newest_head = max(completed, default=None)
    behind = (
        tuple(g for g in GROUPS if g in seen and g not in completed[newest_head])
        if newest_head is not None
        else ()
    )
    age_from = {g: points.get(g, oldest) for g, oldest in seen.items()}
    return RestorableSet(head, points, newest_head, behind, age_from)


def age_series(
    reading: RestorableSet, now: datetime
) -> dict[str, list[tuple[float, dict[str, str]]]]:
    """The backup gauges' points: each group's age from `age_from` and its recovery point.
    A group with no row has neither."""
    groups = [g for g in GROUPS if g in reading.age_from]
    return {
        "backup_point_age_seconds": [
            (max(0.0, (now - reading.age_from[g]).total_seconds()), {"table_group": g})
            for g in groups
        ],
        "backup_recovery_point_seconds": [
            (RECOVERY_POINT[g].total_seconds(), {"table_group": g}) for g in groups
        ],
    }


NONE_RECORDED: Final = "none recorded (recovery target not met)"
BACKUPS_DOCS: Final = "docs/operations/backup-and-recovery.md#native-backups"
# Loom Lite keeps every table in its data directory, which is its backup.
LITE: Final = (
    "Loom Lite: back up its data directory (docs/operations/backup-and-recovery.md#loom-lite)"
)


def duration_text(t: timedelta) -> str:
    """`45m`, `5h12m`, `4h`, `9d3h`: minutes below an hour, hours and minutes below two
    days, days and hours from there."""
    minutes = max(0, int(t.total_seconds())) // 60
    if minutes < 60:
        return f"{minutes}m"
    hours, minute = divmod(minutes, 60)
    if hours < 48:
        return f"{hours}h{minute:02d}m" if minute else f"{hours}h"
    days, hour = divmod(hours, 24)
    return f"{days}d{hour}h" if hour else f"{days}d"


def backups_check(reading: RestorableSet, now: datetime) -> tuple[CheckStatus, str, str]:
    """(status, detail, repair) of the `backups` line of `loom doctor` and `ops.health`,
    from `points` only: ok when every group has a restorable backup within its recovery
    point, fail naming each group that has none or one past it, warn with no backup row."""
    if not reading.age_from:
        return "warn", NONE_RECORDED, f"schedule loom backup run for each group; see {BACKUPS_DOCS}"
    repair = (
        "run loom backup run --group <group> for each group named, and read the failed rows "
        f"of loom.backup_points for the error; see {BACKUPS_DOCS}"
    )
    if reading.head is None:
        newest = reading.newest_head if reading.newest_head is not None else "none"
        return (
            "fail",
            f"no migration head at which every group has a completed backup (newest head {newest})",
            repair,
        )
    ages = [
        f"{g} {duration_text(now - reading.points[g])} ago"
        if g in reading.points
        else f"{g}: no restorable point"
        for g in GROUPS
    ]
    spans = ", ".join(duration_text(RECOVERY_POINT[g]) for g in GROUPS)
    detail = (
        f"restorable at migration head {reading.head}: {', '.join(ages)} (recovery points {spans})"
    )
    if reading.behind:
        detail += f"; head {reading.newest_head} waits for a backup of {', '.join(reading.behind)}"
    late = [
        g for g in GROUPS if g not in reading.points or now - reading.points[g] > RECOVERY_POINT[g]
    ]
    if late:
        return "fail", f"{detail}; past the recovery point: {', '.join(late)}", repair
    return "ok", detail, ""
