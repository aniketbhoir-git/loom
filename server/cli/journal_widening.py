"""The widening side of `loom reconcile` (`server/cli/journal_replay.py`): every widening
change the governance journal holds from the governance tables' replay start that the
restored store lacks is listed, each row of it as one `governance.restore_not_reapplied`
audit event filed where the change's own record was filed and naming what makes it again
(`governance_fields.REDO`). A restore never makes a widening change again: an admin decides
whether it still should hold.

Whether the restored store holds a change is decided from its rows as restored, read once
the outbox is drained and before any step of the reconcile writes to that store: the source
cleanup and the replay write newer versions of rows, which would read as holding a lost
widening of the same row. A row written after the change was recorded holds it or a later
change of the row, when the restored copy could hold that version (`_trusted_until`): a
version a reconcile could have written, as an earlier run of the same restore did, is not
taken. Any other row holds the change when it holds the change's values. So a rerun lists
every change the first run listed, and may list one more as superseded: a change the first
run found held in a row drawn before a later restriction of the same field, once that
restriction's replay wrote the row. The outbox is never asked: a backup copies its tables
one after another, so a restored outbox row says nothing about the table the change was
made in.

A change's event is filed on its namespace, its org (`-` namespace) or the deployment (`-`,
`-`), as its record was, so `audit.list` shows it to whoever may read that scope (`filing`).
One filed on a namespace the restore lacks is filed on its org, saying so and naming neither
that namespace nor the row, since the org's admins may not read them; the report names both
for the operator. Its request id is the restore's id (`restore_id`) and the row's place, so
a second run of the same restore finds the events the first wrote and writes none again.
The subject names ids only (`ids`): the row's key but the scope the event is filed on, the
record and the request id its change was made under, the parent a collection was moved
under, and the members whose change widened a set where every reader of the event's scope
sees them (`_NAMED`). Any other set's members are counted in the event, and named in the
operator's report alone (`members`) unless they are values (`_VALUES`), as are a named set's
members when the event names only the first of them.

A change the deployment's configuration made (its record carries the configuration
generation, `governance_journal.configuration`) gets no event: the configuration writes it
again at the next start, and the report lists it as re-applied from configuration.

A change is one governed write: its records share the write's id (`_change_of`). A widening
record of a write that also restricted is its widening part, and the restrictive record of
another write on the same row and field, just before or after, is the one it reverses or
the one that supersedes it.

It also names the windows in which a change may be in no record: a governed field that
joined the journal after the replay start of the groups holding its table, the earlier one
for a moved table (`coverage`).
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import islice
from typing import TYPE_CHECKING, Any, Final, Literal

from server.cli.journal_replay import (
    GroupPoint,
    Opened,
    earliest,
    family,
    replay_start,
    restored_until,
)
from server.cli.restore_report import (
    IDS_KEPT,
    ConfigurationHeld,
    NotReapplied,
    ScimSummary,
    Uncovered,
)
from server.core import governance_journal_store as journal_store
from server.core import governance_replay
from server.core.backup_groups import groups_holding
from server.core.ch import decision_reads, query_tag, sequential_reads
from server.core.error_summary import error_with_code
from server.core.governance_fields import (
    GOVERNED_FIELDS,
    TABLE_KEYS,
    FieldRule,
    holds,
    redo_of,
    widened,
)
from server.core.governance_journal import WRITE_ID

if TYPE_CHECKING:
    from server.cli.journal_replay import JournalRun

EVENT: Final = "governance.restore_not_reapplied"
# not a setting: it bounds the key list of one statement of a one-shot command, not serving
HEADS_BATCH: Final = 1_000
# The most characters of a set's members one event names; the rest are counted.
MEMBERS_SHOWN: Final = 300
# The sets whose members an event names: the principals and roles every reader of the org
# it is filed on already sees. Any other set's members are counted. A namespace is among
# them: an org admin reads the org's events, and may not read a restricted namespace or a
# repository members join by approval. A hold's targets and a repository group's members
# are an admin's to read, a source group's members and an account's released aliases are
# people's addresses, and keys and URIs are values.
_NAMED: Final = frozenset(
    {
        ("loom.principal_groups", "members"),
        ("loom.scim_users", "subjects"),
        ("loom.service_accounts", "roles"),
    }
)
# The sets whose members are values, not ids: a bot's keys and return URIs, the label
# mappings a bot or a source reads as, and the document digests a keep-out entry holds
# back. The report counts them as an event does.
_VALUES: Final = frozenset(
    {
        ("loom.machine_identities", "public_keys"),
        ("loom.machine_identities", "redirect_uris"),
        ("loom.machine_identities", "reads_as"),
        ("loom.knowledge_sources", "reads_as"),
        ("loom.speaker_suppressions", "added_sha256"),
    }
)
# The most a replay's version of a row runs past its record's commit time: a whole-second
# version is rounded up to the next second (`governance_replay.version_at`).
_VERSION_STEP: Final = timedelta(seconds=1)
_DIRECTORY: Final = frozenset({"principal_groups", "scim_users"})
_WRITTEN_SQL: Final = (
    "SELECT request_id FROM loom.audit_log "
    "WHERE org IN {orgs:Array(String)} AND event_type = {event:String} "
    "AND ts >= {since:DateTime64(3)} AND startsWith(request_id, {prefix:String})"
)

Heads = dict[tuple[str, tuple[Any, ...]], dict[str, Any]]


def in_widening_window(record: Opened, points: Sequence[GroupPoint]) -> bool:
    """A widening record a restore may have lost: committed at or after the governance
    tables' replay start, whatever its own table's group."""
    return record.committed_at >= replay_start(points, "governance")


def restore_id(restored: str, points: Sequence[GroupPoint]) -> str:
    """The same for every run of one restore: the store and its points."""
    doc = {"restored": restored, "points": sorted([p.group, p.point.isoformat()] for p in points)}
    text = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _rows(record: Opened) -> list[Mapping[str, Any]]:
    return [e for e in record.body.get("rows") or () if isinstance(e, Mapping)]


def _key(table: str, entry: Mapping[str, Any]) -> Mapping[str, Any] | None:
    key = entry.get("key")
    names = TABLE_KEYS[table].names
    return key if isinstance(key, Mapping) and key.keys() >= set(names) else None


def _readable(table: str) -> bool:
    """Whether the table's head is read by its key here: a Postgres head keyed apart from
    its record is not."""
    return governance_replay.head_store(table) == "clickhouse" or TABLE_KEYS[table].in_postgres


def checkable(table: str, entry: Mapping[str, Any]) -> bool:
    """Whether the restored row of a record's entry is read by its key: one that is not is
    listed unchecked, for an admin to confirm before redoing it."""
    return _key(table, entry) is not None and _readable(table)


async def read_heads(records: Iterable[Opened], restored: str, *, ch: Any) -> Heads | None:
    """The restored row of every key the records name in the restored store, read once per
    table in batches, before any step of the reconcile writes to that store. None when a
    read failed, which it prints: no widening change is then listed, and the run fails
    once."""
    keys: dict[str, dict[tuple[Any, ...], Mapping[str, Any]]] = defaultdict(dict)
    for record in records:
        table = f"loom.{record.kind}"
        if family(record.kind) != "field" or governance_replay.head_store(table) != restored:
            continue
        for entry in _rows(record):
            if checkable(table, entry):
                keys[table][governance_replay.key_of(table, entry["key"])] = entry["key"]
    heads: Heads = {}
    try:
        for table, named in keys.items():
            listed = list(named.values())
            for i in range(0, len(listed), HEADS_BATCH):
                found = await governance_replay.heads(
                    table, listed[i : i + HEADS_BATCH], ch=ch, tag="reconcile.journal.widening"
                )
                heads.update({(table, k): row for k, row in found.items()})
    except Exception as e:  # noqa: BLE001 — a listing must not stop the restrictive replay after it
        _not_listed(e)
        return None
    return heads


def _not_listed(e: Exception) -> None:
    print(f"  widening changes: not all listed: {error_with_code(e)}; run again", file=sys.stderr)


def held(
    table: str,
    entry: Mapping[str, Any],
    heads: Heads,
    *,
    restored: str,
    at: datetime,
    until: datetime,
) -> bool:
    """Whether the restored store holds one row of a widening record committed at `at`:
    always where its head is in a store that was not restored; never where its row cannot
    be read by its key (`checkable`), so an admin checks it. A row drawn after `at` and
    before `until` (`_trusted_until`) holds the change or a later one; any other row holds
    it when it holds the change's values."""
    if governance_replay.head_store(table) != restored:
        return True
    if not checkable(table, entry):
        return False
    head = heads.get((table, governance_replay.key_of(table, entry["key"])))
    # Strictly after: a row drawn at the record's own commit time may be the change or a
    # write before it, which its values decide.
    if (
        head is not None
        and governance_replay.newer(table, head, at, strict=True)
        and not governance_replay.newer(table, head, until)
    ):
        return True
    return holds(table, entry, head)


def filing(record: Opened, restored: set[tuple[str, str]]) -> tuple[str, str, str]:
    """The (org, namespace) a record's event is filed on, and the namespace it was filed on
    when the restore lacks it ('' otherwise). An event is filed where its record was, but
    one of a namespace the restore lacks on its org: that namespace's readers went with
    it. Its subject names neither the namespace nor the row (`NotReapplied.subject`), which
    the org's admins may not read."""
    filed_on = record.doc.get("filed_on")
    if filed_on == "deployment":
        return "-", "-", ""
    if filed_on == "org" or not record.namespace:
        return record.org or "-", "-", ""
    if (record.org, record.namespace) not in restored:
        return record.org, "-", record.namespace
    return record.org, record.namespace, ""


def _named_count(members: Sequence[str]) -> int:
    """How many of `members` an event names before it counts the rest: the first, and each
    after it that keeps the list within `MEMBERS_SHOWN` characters."""
    size = 0
    for i, m in enumerate(members):
        size += len(m) + (2 if i else 0)
        if i and size > MEMBERS_SHOWN:
            return i
    return len(members)


def _shown(members: Sequence[str]) -> str:
    n = _named_count(members)
    shown = ", ".join(members[:n])
    return shown if n == len(members) else f"{shown} and {len(members) - n} more"


def _fragments(
    table: str, entry: Mapping[str, Any], kind: str
) -> Iterator[tuple[str, FieldRule, Mapping[str, Any]]]:
    """Each field of a record's entry whose rule is of `kind`, with its rule and fragment."""
    for name, fragment in (entry.get("fields") or {}).items():
        rule = GOVERNED_FIELDS.get((table, name))
        if rule is not None and rule.kind == kind and isinstance(fragment, Mapping):
            yield name, rule, fragment


def _widened_sets(
    table: str, entry: Mapping[str, Any]
) -> Iterator[tuple[str, Literal["added", "removed"], list[str]]]:
    """Each set the entry's change widened: its field, the side whose members widened it
    (`widened`) and those members."""
    for name, rule, fragment in _fragments(table, entry, "set_diff"):
        side = widened(rule, fragment)
        if listed := [str(m) for m in fragment.get(side) or ()]:
            yield name, side, listed


def ids(table: str, entry: Mapping[str, Any], filed: tuple[str, str]) -> dict[str, str]:
    """The ids an event filed on `filed` (org, namespace) names: the row's key but the org
    and namespace it is filed on, the parent a collection was moved under, which its
    readers saw as its parent once it was moved (`collection.list`), and the members whose
    change widened each set, counted unless `_NAMED` lists the set."""
    org, namespace = filed
    key = entry.get("key")
    out = {
        str(k): str(v)
        for k, v in (key if isinstance(key, Mapping) else {}).items()
        if not ((k == "org" and v == org) or (k == "namespace" and v == namespace))
    }
    for name, _, fragment in _fragments(table, entry, "parent_reach"):
        if parent := str(fragment.get("new_parent") or ""):
            out[name] = parent
    for name, side, listed in _widened_sets(table, entry):
        out[name] = _shown(listed) if (table, name) in _NAMED else f"{len(listed)} {side}"
    return dict(islice(out.items(), IDS_KEPT))


def members(table: str, entry: Mapping[str, Any]) -> dict[str, list[str]]:
    """The members `ids` does not name in full, by set, for the operator's report alone:
    those of a set it counts, which the event's readers may not see, and those of a set it
    names past `MEMBERS_SHOWN` characters. A set whose members are values (`_VALUES`)
    stays counted."""
    return {
        name: listed
        for name, _, listed in _widened_sets(table, entry)
        if (table, name) not in _VALUES
        and ((table, name) not in _NAMED or _named_count(listed) < len(listed))
    }


@dataclass(frozen=True)
class _Edit:
    """One row a restrictive record changed."""

    at: tuple[datetime, int]
    record_id: str
    change: str  # the write it came from (`_change_of`)
    fields: frozenset[str]


_Edits = dict[tuple[str, tuple[Any, ...]], list[_Edit]]


def _edits(records: Iterable[Opened]) -> _Edits:
    """The rows each restrictive record changed, by table and key."""
    out: _Edits = defaultdict(list)
    for r in records:
        table = f"loom.{r.kind}"
        if family(r.kind) != "field":
            continue
        at, change = (r.committed_at, r.seq), _change_of(r)
        for entry in _rows(r):
            if (key := _key(table, entry)) is not None:
                edit = _Edit(at, r.record_id, change, frozenset(entry.get("fields") or ()))
                out[(table, governance_replay.key_of(table, key))].append(edit)
    return out


def _row_edits(edits: _Edits, table: str, entry: Mapping[str, Any]) -> list[_Edit]:
    """The restrictive records' changes of one record entry's row."""
    key = _key(table, entry)
    return edits.get((table, governance_replay.key_of(table, key)), []) if key else []


def _trusted_until(at: datetime, row_edits: Iterable[_Edit], until: datetime) -> datetime:
    """The time a restored row must be drawn before for its version alone to say it holds a
    widening change committed at `at`: its group's point plus the margin (`until`), or
    the commit time of the row's first restrictive record whose replay may version the row
    after `at`, when earlier. A reconcile of the same restore may have written such a
    version: the replay versions a row at its record's commit time, rounded up to the
    second, or a second past the version it wrote for the record before, and the other
    steps at the time they run."""
    replayed = datetime.min.replace(tzinfo=UTC)
    for e in sorted(row_edits, key=lambda e: e.at):
        # The latest version the replay may write for this record, past the ones before it.
        replayed = max(replayed, e.at[0]) + _VERSION_STEP
        if replayed > at:
            return min(until, e.at[0])
    return until


def _related(
    edits: Sequence[_Edit], record: Opened, change: str, fields: frozenset[str]
) -> tuple[str, str]:
    """The restrictive record of the same row and field just before the widening one,
    which it reverses, and the one just after, which supersedes it; '' for none. A change's
    own restrictive part (`change`) is neither, and a row's creation or removal touches
    every field."""
    at = (record.committed_at, record.seq)
    same = [
        e
        for e in edits
        if e.change != change and (e.fields & fields or "row" in (e.fields | fields))
    ]
    before = max((e for e in same if e.at < at), key=lambda e: e.at, default=None)
    after = min((e for e in same if e.at > at), key=lambda e: e.at, default=None)
    return (before.record_id if before else ""), (after.record_id if after else "")


async def restored_namespaces(records: Iterable[Opened], *, ch: Any) -> set[tuple[str, str]]:
    """The namespaces the records were filed on that the restored registry holds."""
    from server.identity.store import namespaces as namespaces_repo

    wanted: dict[str, set[str]] = defaultdict(set)
    for r in records:
        if r.doc.get("filed_on") == "namespace" and r.namespace:
            wanted[r.org].add(r.namespace)
    found: set[tuple[str, str]] = set()
    # A decision read: an event of a namespace it misses is filed on its org, naming neither
    # the namespace nor the row.
    with decision_reads():
        for org, names in wanted.items():
            registered = await namespaces_repo.classifications(org, sorted(names), ch=ch)
            found |= {(org, ns) for ns in registered}
    return found


async def written(prefix: str, orgs: Iterable[str], since: datetime, *, ch: Any) -> set[str]:
    """The request ids of the events already written for this restore: a decision read,
    since an id it misses is written again."""
    with sequential_reads(), decision_reads():
        rows = await ch.query_all(
            _WRITTEN_SQL,
            params={"orgs": sorted(set(orgs)), "event": EVENT, "since": since, "prefix": prefix},
        )
    return {str(r["request_id"]) for r in rows}


async def report_widening(
    run: JournalRun, restored: str, heads: Heads | None, *, apply: bool, ch: Any
) -> int:
    """Each widening change from the governance replay start the restored store lacks, in
    the report and, with `apply`, as its audit event, but one the deployment's configuration
    made, which it makes again (`_set_aside_configuration_changes`): how many failed.
    `heads` (`read_heads`) is None when their read failed or never ran, which fails a run
    with a change to list."""
    records = [
        r
        for r in sorted(run.widening, key=lambda r: (r.committed_at, r.seq))
        if family(r.kind) == "field" and in_widening_window(r, run.points)
    ]
    if not records:
        return 0
    if heads is None:
        return 1
    with query_tag("reconcile.journal.widening"):
        try:
            until = restored_until(run.points, "governance")
            lacking = _lacking(records, heads, _edits(run.records), restored=restored, until=until)
            lacking = _set_aside_configuration_changes(run, lacking)
            if not lacking:
                return 0
            restore = restore_id(run.report.restored, run.points)
            places = await restored_namespaces((r for r, _ in lacking), ch=ch)
            filed = {r.record_id: filing(r, places) for r, _ in lacking}
            orgs = {org for org, _, _ in filed.values()}
            done = await written(f"{restore}:", orgs, earliest(run.points), ch=ch)
            return await _listed(run, restore, lacking, filed, done, apply=apply, ch=ch)
        except Exception as e:  # noqa: BLE001 — a listing must not stop the reconcile steps after it
            _not_listed(e)
            return 1


@dataclass(frozen=True)
class _Lost:
    """One row of a widening record the restored store lacks."""

    place: int  # its index in the record's rows
    entry: Mapping[str, Any]
    edits: list[_Edit]  # the restrictive records' changes of the row


# Each record with a row the restored store lacks, and those rows.
_Lacking = list[tuple[Opened, list[_Lost]]]


def _lacking(
    records: Iterable[Opened], heads: Heads, edits: _Edits, *, restored: str, until: datetime
) -> _Lacking:
    """Each row of `records` the restored store does not hold (`held`); `until` is the
    governance tables' point plus the margin (`restored_until`)."""
    out: _Lacking = []
    for record in records:
        table, at = f"loom.{record.kind}", record.committed_at
        rows = []
        for place, entry in enumerate(_rows(record)):
            row_edits = _row_edits(edits, table, entry)
            trusted = _trusted_until(at, row_edits, until)
            if not held(table, entry, heads, restored=restored, at=at, until=trusted):
                rows.append(_Lost(place, entry, row_edits))
        if rows:
            out.append((record, rows))
    return out


def _set_aside_configuration_changes(run: JournalRun, lacking: _Lacking) -> _Lacking:
    """`lacking` but the changes the deployment's configuration made, whose records carry
    its generation (`governance_journal.configuration`): the configuration writes each
    again at its next start, so the report lists it as re-applied from configuration, with
    no event and nothing to redo."""
    out: _Lacking = []
    for record, rows in lacking:
        if not (generation := str(record.doc.get("config_generation") or "")):
            out.append((record, rows))
            continue
        table = f"loom.{record.kind}"
        for row in rows:
            run.report.configuration.append(
                ConfigurationHeld(
                    record_id=record.record_id,
                    entry=row.place,
                    kind=record.kind,
                    committed_at=record.committed_at,
                    org=record.org,
                    namespace=record.namespace,
                    fields=sorted(row.entry.get("fields") or ()),
                    ids=ids(table, row.entry, (record.org, record.namespace)),
                    generation=generation,
                )
            )
            where = f"{record.kind} {record.record_id}#{row.place}"
            print(f"  {where}: re-applied from configuration at generation {generation}")
    return out


async def _listed(
    run: JournalRun,
    restore: str,
    lacking: _Lacking,
    filed: Mapping[str, tuple[str, str, str]],
    done: set[str],
    *,
    apply: bool,
    ch: Any,
) -> int:
    """`lacking` in the report and, with `apply`, each as an audit event of the restore
    `restore` filed where `filed` says (`filing`), unless `done` holds its request id: how
    many events failed."""
    report = run.report
    # The changes that also restrict: a widening record of one is its widening part.
    parts = {_change_of(r) for r in run.records}
    # Each record once, in the order listed.
    superseded: dict[str, None] = {}
    reversals: dict[tuple[str, str], None] = {}
    scim: dict[str, ScimSummary] = {}
    failed = 0
    try:
        for record, rows in lacking:
            table = f"loom.{record.kind}"
            org, namespace, missing = filed[record.record_id]
            change = _change_of(record)
            part: Literal["whole", "widening part"] = (
                "widening part" if change in parts else "whole"
            )
            for row in rows:
                fields = frozenset(row.entry.get("fields") or ())
                redo = redo_of(record.kind, row.entry.get("key") or {})
                reverses, superseded_by = _related(row.edits, record, change, fields)
                request_id = f"{restore}:{record.record_id}:{row.place}"
                out = NotReapplied(
                    restore_id=restore,
                    record_id=record.record_id,
                    entry=row.place,
                    seq=record.seq,
                    kind=record.kind,
                    change_id=_request_id(record),
                    committed_at=record.committed_at,
                    fields=sorted(fields),
                    ids=ids(table, row.entry, (org, namespace)),
                    members=members(table, row.entry),
                    label=redo.label,
                    control=redo.control,
                    redo=redo.how,
                    self_service=redo.self_service,
                    part=part,
                    checked=checkable(table, row.entry),
                    reverses=reverses,
                    superseded_by=superseded_by,
                    namespace_missing=missing,
                    filed=(org, namespace),
                    event="already written" if request_id in done else "would write",
                )
                if apply and out.event == "would write":
                    if not await _write(out, request_id, ch=ch):
                        failed += 1
                report.widening.append(out)
                if superseded_by:
                    superseded[record.record_id] = None
                if reverses:
                    reversals[(record.record_id, reverses)] = None
                if record.kind in _DIRECTORY:
                    _count_directory(scim, record, row.entry)
                where = f"{record.kind} {record.record_id}#{row.place}"
                print(f"  {where}: not re-applied, event {out.event}")
    finally:
        # What was listed, also when a fault stopped the listing.
        report.widening_by_kind = dict(Counter(w.kind for w in report.widening))
        report.superseded, report.reversals = list(superseded), list(reversals)
        report.scim = list(scim.values())
    return failed


async def _write(out: NotReapplied, request_id: str, *, ch: Any) -> bool:
    """`out`'s audit event, filed on `out.filed`: whether it was written, as `out.event`
    then says."""
    from server.erasure.app.replay import REPLAY_ACTOR
    from server.observability import audit

    org, namespace = out.filed
    try:
        await audit.emit_strict(
            EVENT,
            org=org,
            namespace=namespace,
            actor=REPLAY_ACTOR,
            subject=out.subject(),
            request_id=request_id,
            ch=ch,
        )
    except Exception as e:  # noqa: BLE001 — one event's failure must not strand the rest
        out.event = "failed"
        print(f"  failed: {error_with_code(e)}", file=sys.stderr)
        return False
    out.event = "written"
    return True


def _request_id(record: Opened) -> str:
    """The request id the change was made under, which a caller may send unchanged on
    every call: it names no one write."""
    return str(record.doc.get("change_id") or "")


def _change_of(record: Opened) -> str:
    """The governed write `record` came from: the write id its body carries, which every
    record of one write shares, and no other write's. A record whose body carries none is
    a change of its own, so a restriction of its write is never taken for its own part.
    That write's restrictive records precede its widening ones by the outbox clock
    (`governed_write`), so they show as the restriction a widening reverses. On ClickHouse
    each insert takes the clock of the replica that received it: replicas whose clocks
    differ by more than the write between them can show one as superseding the widening,
    which lists it as not to redo."""
    return f"write:{record.body.get(WRITE_ID) or record.record_id}"


def _count_directory(
    scim: dict[str, ScimSummary], record: Opened, entry: Mapping[str, Any]
) -> None:
    """A directory change counted for its org's re-provisioning: a group's added members,
    or a user."""
    summary = scim.setdefault(record.org, ScimSummary(org=record.org, groups={}, users=0))
    if record.kind == "scim_users":
        summary.users += 1
        return
    group = str((entry.get("key") or {}).get("group_id") or "")
    added = (entry.get("fields") or {}).get("members") or {}
    summary.groups[group] = summary.groups.get(group, 0) + len(added.get("added") or ())


# -- coverage ---------------------------------------------------------------------------------


def coverage(run: JournalRun, records: Iterable[journal_store.StoredRecord]) -> None:
    """The window of each governed field that joined the journal after the replay start of
    the groups holding its table, the earlier one for a moved table (`groups_holding`):
    until every replica ran the build that journals it, a change of it was in
    no record, and the recovery target is not met. `records` are the coverage records of
    the journal's stores: a store configured in place of another records each migration
    again when it starts, so a migration's first record says when its fields joined."""
    first: dict[Any, tuple[datetime, dict[str, Any]]] = {}
    for record in records:
        body = journal_store.control_body(record)
        fleet_at = journal_store.parse_time(str(body.get("fleet_at")))
        since = body.get("since")
        if since not in first or fleet_at < first[since][0]:
            first[since] = (fleet_at, body)
    for fleet_at, body in first.values():
        late = [
            (
                min(replay_start(run.points, g) for g in groups_holding(str(table))),
                f"{table}.{name or 'row'}",
            )
            for table, name in body.get("fields") or ()
        ]
        late = [(start, what) for start, what in late if start < fleet_at]
        if not late:
            continue
        start = min(s for s, _ in late)
        what = ", ".join(sorted(w for _, w in late))
        run.report.not_met(f"changes of {what} before {fleet_at.isoformat()} are in no record")
        run.report.uncovered.append(
            Uncovered(
                start=start,
                end=fleet_at,
                what=f"journalled only from {fleet_at.isoformat()}: {what}",
                checklist=[
                    f"Make again each change of {what} made from {start.isoformat()} to "
                    f"{fleet_at.isoformat()}."
                ],
            )
        )
