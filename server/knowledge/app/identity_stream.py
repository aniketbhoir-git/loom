"""What a source's identity stream writes: its users as entity records of the source's
`identity_kind` in its namespace, and, for a mirrored source, its groups' members in
`loom.knowledge_group_members`, where an access list's group entry finds them while they
are within the source's bound. The last page of every turn writes the source's over-cap
row (`group_cap`), counted over every live group the source holds, and a whole pass first
retires the groups it did not send; until a source's first count, the groups it stores
come with an over-cap row that caps every reader. Nothing here names a user in a log
line, a metric or an answer."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from server.core.errors import OverloadedError, ValidationError
from server.core.keyed_hash import EntityKeyUnavailable
from server.identity.app.namespace_ontology import entity_kind
from server.knowledge.domain.group_cap import (
    ALL_READERS,
    CAP_GROUP,
    GROUP_MEMBERS_MAX,
    member,
)
from server.knowledge.domain.sources import MIRRORED_ACCESS, KnowledgeSource
from server.knowledge.store import group_members as store
from server.memory.app import entity_key
from server.memory.app.entity_records import put_records
from server.memory.domain.entity_kinds import RecordInput, RecordRefused, record_input
from server.memory.domain.provenance import IDENTITY_STREAM_ACTOR, source_class_for
from server.observability import metrics

log = logging.getLogger(__name__)

# not a setting: bounds the groups one turn stores and the sweep at its end, which reads
# no more of the groups the turn did not send
IDENTITY_GROUPS_PER_SOURCE = 50_000
RETIRE_PAGE = 1000  # not a setting: the groups one retirement statement reads


def email(value: str) -> str:
    """`value` as a member's address: stripped and lower-cased, with one `@` and a dot in
    its domain; '' for anything else."""
    address = member(value)
    local, at, domain = address.partition("@")
    if not at or not local or "@" in domain or "." not in domain.strip("."):
        return ""
    return address


@dataclass(frozen=True)
class GroupKey:
    """A key membership rows are written under other than a source's own: the org identity
    source's org-wide ones (`server.knowledge.app.org_identity`)."""

    org: str
    mirror: str
    source_id: str
    name: str


@dataclass
class Written:
    """What one page wrote, as `put_identities` answers it."""

    users_status: str = "ok"
    users_written: int = 0
    users_unchanged: int = 0
    # Users sent without a verified email, whatever was written for them.
    users_unverified: int = 0
    users_refused: int = 0
    groups_written: int = 0
    groups_incomplete: int = 0
    groups_skipped: int = 0
    groups_retired: int = 0


class _User(Protocol):
    """The fields of one sent user this module reads."""

    id: str
    name: str
    email: str
    email_verified: bool


class _Group(Protocol):
    """The fields of one sent group this module reads."""

    id: str
    members: list[str]
    complete: bool


def origin(src: KnowledgeSource) -> str:
    """The origin a source's identity stream writes its records as."""
    return f"stream:{src.name}"


async def write_users(src: KnowledgeSource, users: Sequence[_User], out: Written) -> set[int]:
    """Record `users` as entity records of the source's identity kind in its namespace.
    Only an address the upstream verified becomes the record's contact match value. A
    namespace with no such kind records nobody (`kind_unknown`); records that cannot be
    written now (`records_pending`) are sent again by the next turn. The positions in
    `users` of the users it refused, each counted once in `users_refused`."""
    if not users:
        return set()
    verified = [email(user.email) if user.email_verified else "" for user in users]
    out.users_unverified += verified.count("")
    spec = await entity_kind(src.org, src.namespace, src.identity_kind)
    if spec is None:
        out.users_status = "kind_unknown"
        return set()
    try:
        # A contact is kept only as its keyed hashes, which the key must be loaded for.
        await entity_key.ensure()
    except EntityKeyUnavailable:
        out.users_status = "records_pending"
        return set()
    contact = next((key.name for key in spec.match_keys if key.contact), "")
    rows: list[RecordInput] = []
    sent: list[int] = []  # each row's position in `users`
    refused: set[int] = set()
    for at, (user, address) in enumerate(zip(users, verified, strict=True)):
        try:
            rows.append(
                record_input(
                    src.org,
                    src.identity_kind,
                    spec,
                    key=user.id,
                    names=[user.name] if user.name else [],
                    match_values={contact: [address]} if contact and address else None,
                )
            )
            sent.append(at)
        except RecordRefused:
            refused.add(at)
    out.users_refused += len(refused)
    if not rows:
        return refused
    try:
        result = await put_records(
            src.org,
            src.namespace,
            src.identity_kind,
            origin(src),
            rows,
            actor=IDENTITY_STREAM_ACTOR,
            source_class=source_class_for(default="external"),
        )
    except OverloadedError:
        # A rollout in progress, another write of the kind, or a keep-out list that
        # cannot be read: nothing was written.
        out.users_status = "records_pending"
        return refused
    except ValidationError as e:
        if e.extra.get("reason") != "kind_unknown":
            raise
        out.users_status = "kind_unknown"
        return refused
    out.users_written += result.written
    out.users_unchanged += result.unchanged
    # Every reason counts as one, a person an erasure keeps out among them, so the answer
    # never says which user that is.
    out.users_refused += sum(result.refused.values())
    return refused | {sent[row] for row in result.refused_rows}


def mirrored(src: KnowledgeSource) -> bool:
    """Whether the source's group memberships are stored: only access lists read them."""
    return src.access == MIRRORED_ACCESS and bool(src.mirror)


async def write_groups(
    src: KnowledgeSource,
    groups: Sequence[_Group],
    read_at: datetime,
    out: Written,
    *,
    room: int,
) -> bool:
    """Store `groups` as the source's memberships read at `read_at`, at most `room` of
    them; False when some did not fit, so the turn cannot end whole. A group sent
    incomplete is stored with no member: it admits nobody until a pass reads it whole.
    The input bounds a group's members to what one row holds. A group past `room`, one
    whose id is blank, and a repeat of an id the page already sent are not stored. A
    source with no live over-cap row gets one that caps every reader in the insert that
    stores its first groups, so no group admits a reader past the cap before the turn's
    last page counts them."""
    if not groups:
        return True
    if not mirrored(src):
        out.groups_skipped += len(groups)
        return True
    # A group's members, or None for one stored with no member.
    found: dict[str, list[str] | None] = {}
    for group in groups:
        name = member(group.id)
        if not name or name in found:
            continue
        members = sorted({email(one) for one in group.members} - {""})
        found[name] = members if group.complete else None
    kept = sorted(found)[: max(0, room)]
    # Each group stored with no member, or not stored, counts once.
    stored_empty = sum(found[name] is None for name in kept)
    out.groups_incomplete += len(groups) - len(kept) + stored_empty
    if not kept:
        return not found
    version = await store.version_for(src.org, src.mirror, src.source_id)
    rows = [store.membership_row(src, name, found[name] or [], read_at, version) for name in kept]
    if not await store.holds_cap(src.org, src.mirror, src.source_id):
        rows.append(store.membership_row(src, CAP_GROUP, [ALL_READERS], read_at, version))
    await store.insert(rows)
    out.groups_written += len(kept)
    return len(kept) == len(found)


async def write_keyed(
    key: store.Keyed,
    groups: Mapping[str, Sequence[str] | None],
    read_at: datetime,
    *,
    capped: bool,
) -> int:
    """Store `groups` (a group's members, None for one stored with no member) under `key`,
    read at `read_at`, in one insert; how many. With `capped`, a key with no live over-cap
    row gets one that caps every reader in that insert, as `write_groups` does, so no group
    admits a reader past the cap before the key's next count."""
    if not groups:
        return 0
    version = await store.version_for(key.org, key.mirror, key.source_id)
    rows = [
        store.membership_row(key, name, members or [], read_at, version)
        for name, members in sorted(groups.items())
    ]
    if capped and not await store.holds_cap(key.org, key.mirror, key.source_id):
        rows.append(store.membership_row(key, CAP_GROUP, [ALL_READERS], read_at, version))
    await store.insert(rows)
    return len(groups)


def never_spent() -> bool:
    """The budget of a retirement that runs to its end (`retire_keyed`'s `spent`)."""
    return False


async def retire_groups(src: KnowledgeSource, *, before: datetime) -> int:
    """Tombstone the source's groups read before `before`, the start of the complete
    turn that did not send them, in pages, IDENTITY_GROUPS_PER_SOURCE at most; never the
    over-cap row. How many were retired."""
    if not mirrored(src):
        return 0
    return await retire_keyed(src, before=before, bound=IDENTITY_GROUPS_PER_SOURCE)


async def retire_keyed(
    key: store.Keyed,
    *,
    before: datetime,
    bound: int | None,
    spent: Callable[[], bool] = never_spent,
) -> int:
    """`retire_groups` of the rows under `key`, whatever source owns them, at most `bound`
    (None: every one), stopping after the page that `spent` answers true for."""
    retired = 0
    while bound is None or retired < bound:
        limit = RETIRE_PAGE if bound is None else min(RETIRE_PAGE, bound - retired)
        names = await store.older_than(key.org, key.mirror, key.source_id, before, limit=limit)
        if not names:
            break
        version = await store.version_for(key.org, key.mirror, key.source_id)
        await store.insert(
            [store.membership_row(key, name, [], before, version, deleted=True) for name in names]
        )
        retired += len(names)
        if len(names) < limit or spent():
            break
    return retired


async def write_cap(src: KnowledgeSource, *, read_at: datetime, cap: int) -> bool:
    """Write the source's over-cap row as read at `read_at`: the members of more than
    `cap` of its live groups, or every reader when more than GROUP_MEMBERS_MAX are or the
    count cannot be read, so no group entry of the source admits a reader past the cap.
    Live groups a turn did not send are counted too, which only caps more readers. A row
    that names a reader counts `exceeded`, an unread count `unreadable`. False when the
    count could not be read."""
    if not mirrored(src):
        return True
    return await write_cap_keyed(src, read_at=read_at, cap=cap)


async def write_cap_keyed(key: store.Keyed, *, read_at: datetime, cap: int) -> bool:
    """`write_cap` of the rows under `key`, whatever source owns them."""
    try:
        over = await store.over_cap_members(
            key.org, key.mirror, key.source_id, cap=cap, bound=GROUP_MEMBERS_MAX + 1
        )
    except Exception as e:  # noqa: BLE001 — an unread count caps every reader under the key
        log.warning("knowledge.identity: the over-cap count failed: %s", type(e).__name__)
        metrics.record_group_cap("unreadable")
        over, read = [ALL_READERS], False
    else:
        read = True
        if over:
            metrics.record_group_cap("exceeded")
        if len(over) > GROUP_MEMBERS_MAX:
            over = [ALL_READERS]
    version = await store.version_for(key.org, key.mirror, key.source_id)
    await store.insert([store.membership_row(key, CAP_GROUP, over, read_at, version)])
    return read


__all__ = [
    "IDENTITY_GROUPS_PER_SOURCE",
    "RETIRE_PAGE",
    "GroupKey",
    "Written",
    "email",
    "mirrored",
    "never_spent",
    "origin",
    "retire_groups",
    "retire_keyed",
    "write_cap",
    "write_cap_keyed",
    "write_groups",
    "write_keyed",
    "write_users",
]
