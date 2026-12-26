"""A served source's exclusion rules (`loom.knowledge_source_rules`;
docs/architecture/source-governance.md). Every write runs under the namespace's sources
lease and passes a version past the key's newest row; a removal writes the row again with
`state = 'removed'` and its value, keys and note blanked."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from itertools import batched
from typing import Any

from server.core import ch_params, governance_journal
from server.core.datetimes import utc_now
from server.core.repo_base import _CHClient, _default_client
from server.core.versions import next_version
from server.knowledge.domain.facet_counts import DeclaredField
from server.knowledge.domain.source_controls import utc_instant
from server.knowledge.domain.source_profile import (
    FACET_KIND,
    PROFILE_KIND,
    PROFILE_ROW_ID,
    PROFILE_ROWS_MAX,
    PROFILE_RULE_KINDS,
    facet_row_id,
)
from server.knowledge.domain.source_rules import MAX_RULES, Rule
from server.knowledge.domain.sources import KnowledgeSource

TABLE = "loom.knowledge_source_rules"
NIL_SOURCE_ID = "00000000-0000-0000-0000-000000000000"
# Counts exclusion rules only: a `with_profile` read also returns profile rows, which no
# cap bounds.
_READ = 10_000  # not a setting: MAX_RULES per source, so 100 sources a statement
# not a setting: one row per ruled source of the deployment, or per source of an org
# whose profile declares a key kind
_FLEET_READ = 100_000
# The sources one profile read takes, so a page of sources takes few reads. A source
# name is at most 32 characters, so the list fits a parameter.
_PROFILE_NAMES = 64  # not a setting
# The rows that read takes: as many as its sources may hold (PROFILE_ROWS_MAX each, each
# extractor and facet rule a row; most hold a few), so no profile is cut short, which
# would decode a partial one.
_PROFILE_READ = _PROFILE_NAMES * PROFILE_ROWS_MAX
_COLUMNS = (
    "source_name, rule_id, toString(source_id) AS source_id, kind, value, match_keys, note, "
    "state, created_by, created_at, reason, requester, version"
)
# Profile rows share the table and never exclude an item: every exclusion reader skips
# them here, so they neither use up a read limit nor move the rules version.
_NOT_PROFILE = "kind NOT IN {profile_kinds:Array(String)}"
_PROFILE_PARAMS = {"profile_kinds": list(PROFILE_RULE_KINDS)}


async def read_active(
    org: str,
    namespace: str,
    names: Sequence[str],
    *,
    with_profile: bool = False,
    ch: _CHClient | None = None,
) -> list[dict[str, Any]]:
    """The active exclusion rule rows of the sources among `names`, every column a rule
    needs and the version it was read at. `with_profile` adds the profile rows: a
    removed source's are blanked with its rules."""
    client = ch or _default_client()
    kind_filter, filter_params = (
        ("", {}) if with_profile else (f" AND {_NOT_PROFILE}", _PROFILE_PARAMS)
    )
    out: list[dict[str, Any]] = []
    for part in ch_params.chunks(sorted(set(names))):
        rows = await client.query_all(
            f"SELECT {_COLUMNS} FROM {TABLE} FINAL "
            "WHERE org = {org:String} AND namespace = {ns:String} "
            f"AND source_name IN {{names:Array(String)}} AND state = 'active'{kind_filter} "
            f"ORDER BY source_name, rule_id LIMIT {_READ}",
            params={"org": org, "ns": namespace, "names": part, **filter_params},
        )
        out += [dict(r) for r in rows]
    return out


async def profile_rows(
    org: str,
    namespace: str,
    names: Sequence[str],
    kinds: Sequence[str],
    *,
    ch: _CHClient | None = None,
) -> list[dict[str, Any]]:
    """The live profile rows of `kinds` of the sources among `names` in `namespace`, each
    with the source id that wrote it (`org_profile_rows`)."""
    return await org_profile_rows(org, [(namespace, n) for n in names], kinds, ch=ch)


async def org_profile_rows(
    org: str,
    pairs: Sequence[tuple[str, str]],
    kinds: Sequence[str],
    *,
    ch: _CHClient | None = None,
) -> list[dict[str, Any]]:
    """The live profile rows of `kinds` of the sources among `pairs` (registration
    namespace, name) across the org's namespaces, each with its namespace and the source
    id that wrote it: one statement for each _PROFILE_NAMES of them, over the table key's
    (org, namespace, source_name) prefix."""
    client = ch or _default_client()
    out: list[dict[str, Any]] = []
    for part in batched(sorted(set(pairs)), _PROFILE_NAMES):
        rows = await client.query_all(
            "SELECT namespace, source_name, toString(source_id) AS source_id, kind, rule_id, "
            f"value, state, version, created_by, created_at FROM {TABLE} FINAL "
            "WHERE org = {org:String} "
            "AND (namespace, source_name) IN {pairs:Array(Tuple(String, String))} "
            "AND kind IN {kinds:Array(String)} AND state = 'active' "
            f"ORDER BY namespace, source_name, rule_id LIMIT {_PROFILE_READ}",
            params={"org": org, "pairs": list(part), "kinds": list(kinds)},
        )
        out += [dict(r) for r in rows]
    return out


async def declared_key_kinds(
    org: str, *, ch: _CHClient | None = None
) -> list[tuple[str, str, str, list[str]]]:
    """(namespace, name, source_id, key kinds) of each source of the org whose live
    profile row declares a key kind (`key_kinds`), with the source id that wrote the row:
    one statement over the org's range of the table's `(org, namespace, source_name,
    rule_id)` key under FINAL, which reads every rule row of the org's sources (exclusion,
    trust and extractor rows among them) and returns one row per source that declares a
    key kind, at most `_FLEET_READ`."""
    rows = await (ch or _default_client()).query_all(
        "SELECT namespace, source_name, toString(source_id) AS source_id, "
        "JSONExtract(value, 'key_kinds', 'Array(String)') AS key_kinds "
        f"FROM {TABLE} FINAL WHERE org = {{org:String}} "
        "AND kind = {kind:String} AND rule_id = {rule_id:String} AND state = 'active' "
        f"AND notEmpty(key_kinds) LIMIT {_FLEET_READ}",
        params={"org": org, "kind": PROFILE_KIND, "rule_id": PROFILE_ROW_ID},
    )
    return [
        (str(r["namespace"]), str(r["source_name"]), str(r["source_id"]), list(r["key_kinds"]))
        for r in rows
    ]


# not a setting: the fields one statement of `declared_facets` returns
DECLARED_ROWS_MAX = 10_000


async def declared_facets(
    org: str, sources: Sequence[tuple[str, str, str]], *, ch: _CHClient | None = None
) -> tuple[dict[str, DeclaredField], bool]:
    """{field: its value types and an enum's values} the active facet rules of `sources`
    (namespace, name, source id) declare, read from the rule rows' own `field`, `type`
    and `values` keys without decoding a rule, and whether a statement returned
    DECLARED_ROWS_MAX fields, so that some may be missing: one statement for each list of
    sources a parameter carries, over the table key's (org, namespace, source_name)
    prefix."""
    client = ch or _default_client()
    out: dict[str, DeclaredField] = {}
    cut = False
    for part in ch_params.chunks(sorted(set(sources))):
        rows = await client.query_all(
            "SELECT JSONExtractString(value, 'field') AS field, "
            "groupUniqArray(JSONExtractString(value, 'type')) AS types, "
            "groupUniqArrayArrayIf(JSONExtract(value, 'values', 'Array(String)'), "
            "JSONExtractString(value, 'type') = 'enum') AS enum_values "
            f"FROM {TABLE} FINAL WHERE org = {{org:String}} "
            "AND (namespace, source_name) IN {pairs:Array(Tuple(String, String))} "
            "AND (namespace, source_name, toString(source_id)) "
            "IN {srcs:Array(Tuple(String, String, String))} "
            "AND kind = {kind:String} AND state = 'active' "
            "GROUP BY field HAVING field != '' ORDER BY field LIMIT {limit:UInt32}",
            params={
                "org": org,
                "pairs": sorted({(ns, name) for ns, name, _ in part}),
                "srcs": part,
                "kind": FACET_KIND,
                "limit": DECLARED_ROWS_MAX,
            },
        )
        cut = cut or len(rows) >= DECLARED_ROWS_MAX
        for r in rows:
            field = str(r["field"])
            held = out.get(field, DeclaredField(frozenset()))
            out[field] = DeclaredField(
                held.types | {str(t) for t in r["types"] if t},
                held.enum_values | {str(v) for v in r["enum_values"]},
            )
    return out, cut


async def facet_rule_keys(
    org: str, sources: Sequence[tuple[str, str, str]], *, ch: _CHClient | None = None
) -> dict[tuple[str, str, str], tuple[frozenset[str], frozenset[str]]]:
    """{(namespace, name, source id): (rule ids, fields)} of the active facet rules of each
    of `sources` that has one, each read from its row without decoding the rule, a rule
    of a kind this build does not read included: one statement for each list of sources
    a parameter carries, one row a source, over the table key's (org, namespace,
    source_name) prefix."""
    client = ch or _default_client()
    prefix = facet_row_id("")
    out: dict[tuple[str, str, str], tuple[frozenset[str], frozenset[str]]] = {}
    for part in ch_params.chunks(sorted(set(sources))):
        rows = await client.query_all(
            "SELECT namespace, source_name, toString(source_id) AS source_id, "
            "groupArray(rule_id) AS rule_ids, "
            "groupArray(JSONExtractString(value, 'field')) AS fields "
            f"FROM {TABLE} FINAL WHERE org = {{org:String}} "
            "AND (namespace, source_name) IN {pairs:Array(Tuple(String, String))} "
            "AND (namespace, source_name, toString(source_id)) "
            "IN {srcs:Array(Tuple(String, String, String))} "
            "AND kind = {kind:String} AND state = 'active' "
            "GROUP BY namespace, source_name, source_id LIMIT {limit:UInt32}",
            params={
                "org": org,
                "pairs": sorted({(ns, name) for ns, name, _ in part}),
                "srcs": part,
                "kind": FACET_KIND,
                "limit": len(part),
            },
        )
        for r in rows:
            key = (str(r["namespace"]), str(r["source_name"]), str(r["source_id"]))
            out[key] = (
                frozenset(str(i).removeprefix(prefix) for i in r["rule_ids"]),
                frozenset(str(f) for f in r["fields"] if f),
            )
    return out


async def active_rule_ids(
    org: str, keys: Sequence[tuple[str, str]], *, ch: _CHClient | None = None
) -> set[tuple[str, str, str, str]]:
    """(namespace, name, source_id, rule_id) of the active exclusion rules of the sources
    among `keys` (namespace, name), over any number of namespaces: one keys-only statement
    for each list of keys a parameter carries."""
    client = ch or _default_client()
    out: set[tuple[str, str, str, str]] = set()
    for part in ch_params.chunks(sorted(set(keys))):
        rows = await client.query_all(
            "SELECT namespace, source_name, toString(source_id) AS source_id, rule_id "
            f"FROM {TABLE} FINAL WHERE org = {{org:String}} "
            "AND (namespace, source_name) IN {keys:Array(Tuple(String, String))} "
            f"AND state = 'active' AND {_NOT_PROFILE} LIMIT {{limit:UInt32}}",
            params={"org": org, "keys": part, "limit": len(part) * MAX_RULES, **_PROFILE_PARAMS},
        )
        out |= {
            (str(r["namespace"]), str(r["source_name"]), str(r["source_id"]), str(r["rule_id"]))
            for r in rows
        }
    return out


async def rules_version(org: str, namespace: str, name: str, *, ch: _CHClient | None = None) -> int:
    """The newest version of the source's exclusion rule rows (0 with none): one point
    read. No FINAL: every add, removal or blanking writes a version past the key's newest,
    so the maximum moves whenever the source's rules do, and a merge never drops the
    newest. A profile row's write does not move it; a rule id keeps its kind, so the
    filter needs no FINAL either."""
    row = await (ch or _default_client()).query_one(
        f"SELECT max(version) AS v FROM {TABLE} "
        "WHERE org = {org:String} AND namespace = {ns:String} AND source_name = {name:String} "
        f"AND {_NOT_PROFILE}",
        params={"org": org, "ns": namespace, "name": name, **_PROFILE_PARAMS},
    )
    return int((row or {}).get("v") or 0)


async def ruled_sources(*, ch: _CHClient | None = None) -> set[tuple[str, str, str, str]]:
    """(org, namespace, name, source_id) of every source with an active exclusion rule:
    one keys-only statement over the deployment. A source with profile rows alone is not
    ruled."""
    rows = await (ch or _default_client()).query_all(
        "SELECT DISTINCT org, namespace, source_name, toString(source_id) AS source_id "
        f"FROM {TABLE} FINAL WHERE state = 'active' AND {_NOT_PROFILE} LIMIT {_FLEET_READ}",
        params=_PROFILE_PARAMS,
    )
    return {
        (str(r["org"]), str(r["namespace"]), str(r["source_name"]), str(r["source_id"]))
        for r in rows
    }


async def document_notes(
    org: str, namespace: str, *, ch: _CHClient | None = None
) -> list[dict[str, Any]]:
    """The active `document` rules of the namespace that carry a note, every column
    `rule_row` writes: what a speaker erasure's retitle reads."""
    rows = await (ch or _default_client()).query_all(
        f"SELECT {_COLUMNS} FROM {TABLE} FINAL "
        "WHERE org = {org:String} AND namespace = {ns:String} "
        "AND kind = 'document' AND state = 'active' AND note != '' "
        f"ORDER BY source_name, rule_id LIMIT {_READ}",
        params={"org": org, "ns": namespace},
    )
    return [dict(r) for r in rows]


async def write_notes(
    org: str,
    namespace: str,
    rows: Sequence[tuple[Mapping[str, Any], str]],
    *,
    ch: _CHClient | None = None,
) -> None:
    """Each read row again with its new note, every other column as read, at one version
    past every source's newest row of the namespace: each touched source's
    `rules_version` moves. The caller holds the sources lease."""
    if not rows:
        return
    client = ch or _default_client()
    version = await next_version(client, TABLE, {"org": org, "namespace": namespace})
    written = [
        {**_stored(org, namespace, row), "note": note, "version": version} for row, note in rows
    ]
    await governance_journal.governed_write(TABLE, written, lambda: client.insert(TABLE, written))


def _stored(org: str, namespace: str, row: Mapping[str, Any]) -> dict[str, Any]:
    """A read active row as written again."""
    created = row.get("created_at")
    return {
        "org": org,
        "namespace": namespace,
        "source_name": str(row["source_name"]),
        "rule_id": str(row["rule_id"]),
        "source_id": str(row.get("source_id") or NIL_SOURCE_ID),
        "agent": "-",
        "user_id": "-",
        "session_id": "-",
        "kind": str(row["kind"]),
        "value": str(row["value"]),
        "match_keys": [str(k) for k in row.get("match_keys") or ()],
        "note": str(row.get("note") or ""),
        "state": "active",
        "created_by": str(row.get("created_by") or ""),
        "created_at": utc_instant(created) if isinstance(created, datetime) else utc_now(),
        "removed_by": "",
        "removed_at": None,
        "reason": str(row.get("reason") or ""),
        "requester": str(row.get("requester") or ""),
    }


async def next_rule_no(org: str, namespace: str, name: str, *, ch: _CHClient | None = None) -> int:
    """1 + the largest `n` of the source's `r_<n>` rows (set_rules also numbers past the
    ids its changes name, which a failed rule insert leaves without a row). The maximum
    over every version is the same, so no FINAL. It reads every row, profile rows
    included, so no number is reused."""
    row = await (ch or _default_client()).query_one(
        "SELECT max(toUInt32OrZero(substring(rule_id, 3))) AS n "
        f"FROM {TABLE} WHERE org = {{org:String}} AND namespace = {{ns:String}} "
        "AND source_name = {name:String}",
        params={"org": org, "ns": namespace, "name": name},
    )
    return int((row or {}).get("n") or 0) + 1


def _row(
    src: KnowledgeSource,
    rule_id: str,
    kind: str,
    value: str,
    *,
    created_by: str,
    created_at: datetime,
    version: int,
    match_keys: Sequence[str] = (),
    note: str = "",
    reason: str = "",
    requester: str = "",
) -> dict[str, Any]:
    """An active row of the source, every column; what the caller does not name is blank.
    `rule_row`, `profile_row` and `removed_row` build on it."""
    return {
        "org": src.org,
        "namespace": src.namespace,
        "source_name": src.name,
        "rule_id": rule_id,
        "source_id": src.source_id or NIL_SOURCE_ID,
        "agent": "-",
        "user_id": "-",
        "session_id": "-",
        "kind": kind,
        "value": value,
        "match_keys": list(match_keys),
        "note": note,
        "state": "active",
        "created_by": created_by,
        "created_at": created_at,
        "removed_by": "",
        "removed_at": None,
        "reason": reason,
        "requester": requester,
        "version": version,
    }


def rule_row(src: KnowledgeSource, rule: Rule, *, actor: str, version: int) -> dict[str, Any]:
    """An added rule's row, every column."""
    return _row(
        src,
        rule.rule_id,
        rule.kind,
        json.dumps(dict(rule.value), sort_keys=True),
        created_by=actor,
        created_at=rule.created_at,
        version=version,
        match_keys=rule.match_keys,
        note=rule.note,
        reason=rule.reason,
        requester=rule.requester,
    )


def profile_row(
    src: KnowledgeSource,
    kind: str,
    rule_id: str,
    value: Mapping[str, Any],
    *,
    created_by: str,
    created_at: datetime,
    version: int,
) -> dict[str, Any]:
    """A profile row (`source_profile.encode`), every column: no match keys, note, reason
    or requester, the value as sorted JSON."""
    return _row(
        src,
        rule_id,
        kind,
        json.dumps(dict(value), sort_keys=True),
        created_by=created_by,
        created_at=utc_instant(created_at),
        version=version,
    )


def removed_row(
    src: KnowledgeSource,
    rule_id: str,
    kind: str,
    *,
    created_by: str,
    created_at: datetime,
    actor: str,
    version: int,
) -> dict[str, Any]:
    """A removed rule's row: value, keys, note, reason and requester blanked, so no
    removed rule keeps a participant's identifier, a title or who asked."""
    blank = _row(
        src,
        rule_id,
        kind,
        "{}",
        created_by=created_by,
        created_at=utc_instant(created_at),
        version=version,
    )
    return blank | {"state": "removed", "removed_by": actor, "removed_at": utc_now()}


def removed_from_read(
    src: KnowledgeSource, row: Mapping[str, Any], *, actor: str, version: int
) -> dict[str, Any]:
    """A read row written removed and blanked from its readable columns: an unreadable
    rule, and a retired source's."""
    created = row.get("created_at")
    return removed_row(
        src,
        str(row.get("rule_id") or ""),
        str(row.get("kind") or ""),
        created_by=str(row.get("created_by") or ""),
        created_at=created if isinstance(created, datetime) else utc_now(),
        actor=actor,
        version=version,
    )


async def rules_next_version(
    org: str, namespace: str, name: str = "", *, ch: _CHClient | None = None
) -> int:
    """A version past the newest rule row of the source, or of every source of the
    namespace when `name` is '', profile rows included: a removed source's blanking takes
    its version here, so it is never older than a profile row it replaces."""
    key = {"org": org, "namespace": namespace, **({"source_name": name} if name else {})}
    return await next_version(ch or _default_client(), TABLE, key)


async def insert(rows: Sequence[dict[str, Any]], *, ch: _CHClient | None = None) -> None:
    """The caller holds the sources lease and gave each row its version."""
    if rows:
        client = ch or _default_client()
        await governance_journal.governed_write(
            TABLE, rows, lambda: client.insert(TABLE, list(rows))
        )


async def delete_namespaces(
    org: str, namespaces: Sequence[str], *, ch: _CHClient | None = None
) -> None:
    """Every rule row of `namespaces`: the namespace erasure step's alone, which waits for
    the delete."""
    await (ch or _default_client()).execute(
        f"DELETE FROM {TABLE} "
        "WHERE org = {org:String} AND namespace IN {namespaces:Array(String)} "
        "SETTINGS lightweight_deletes_sync = 2",
        params={"org": org, "namespaces": sorted(set(namespaces))},
    )
