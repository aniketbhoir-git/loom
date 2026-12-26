"""knowledge.suites.decision_sample: a namespace's deployment decision stratum
(docs/features/memory/decision-strata.md).

A namespace admin, the measurement owner, draws one task at a time by a stated rule,
recorded with the task: per origin, a precision sample of mined decisions and a labelling
sample of documents, each origin by its own first rows in the seeded hash order, so a
small origin is never crowded out by a large one. The documents are drawn from the
documents alone, never from what the miner made of them, so the sample is fixed before
any miner output is shown. A sampled document of the namespace itself takes up to
`LINKED_MAX` documents linked to it into its set; a document read through its own list
(a mirror's) is drawn alone. A rolling source's items are never drawn: they expire within
its window, and so would their labels (`drawn_from`).

Both samples are drawn from what the caller's own read serves: a document the caller's
label condition leaves out, or a copy a read withholds (`copy_freshness`), is not drawn,
nor is a decision first said in one or whose record the caller's read does not return. A
reply names an item by reference and only when the reader's own read admits it: an item
of the namespace when the reader's label condition admits its document, a per-item item
when the reader's access list admits its copy now, the exact-address check a get of a
mirrored copy runs, whose proof the reply's publication checks again, and a decision
also when the reader's read returns its record. The rest are counted in
`hidden_items`. A per-item item reads as the namespace with `access:
per_item`, never as its mirror.

Every write waits until every live process runs `DECISION_STRATA_MIGRATION`: an older
process's erasure and privacy purge have no step for the table.
"""

from __future__ import annotations

import asyncio
import json
import secrets
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from typing import Any, Final

from server.auth import machines
from server.auth.context import current_auth
from server.core import ch_params, leases
from server.core.ch import get_client
from server.core.datetimes import naive_utc_now_seconds, to_naive_utc
from server.core.decision_origins import STRATUM_ORIGINS
from server.core.errors import (
    NotFoundError,
    OverloadedError,
    PreconditionFailedError,
    ValidationError,
)
from server.knowledge.api.models_decision_strata import (
    DecisionSampleInput,
    DecisionSampleOutput,
    OriginProgress,
    SampledItemOut,
    SampleRuleIn,
)
from server.knowledge.app import copy_freshness
from server.knowledge.app.document_reads import known_documents
from server.knowledge.domain import addresses, rolling
from server.knowledge.domain import sources as source_rules
from server.knowledge.domain.decision_strata import (
    DECISION_STRATA_MIGRATION,
    LINKED_MAX,
    ORIGIN_KEYS,
    SEED_MAX,
    TASK_DAYS,
    WINDOW_DAYS_DEFAULT,
    WINDOW_DAYS_MAX,
    SampleRule,
    progress_counts,
    rule_from_json,
    rule_text,
    rule_to_json,
    sampled_id,
)
from server.knowledge.domain.sources import KnowledgeSource
from server.knowledge.store import decision_strata as store
from server.knowledge.store import documents
from server.knowledge.store.mirrors import mirrors_of
from server.knowledge.store.sources import list_sources
from server.memory.app import decision_sample
from server.memory.app.provenance import writer_actor
from server.memory.domain.lineage import origin_of
from server.memory.domain.provenance import source_class_for

# not a setting: the links read per sampled document, of which the first LINKED_MAX live
# documents of mining sources not drawn already join its set
LINKS_READ: Final = 32
# not a setting: how long one draw's reads and insert may take under its namespace's
# claim, whose TTL is sized for it (`leases.claim_ttl_s`); each statement is bound to
# `leases.statement_bound` of that TTL
DRAW_WORK_S: Final = 48.0


async def require_fleet() -> None:
    """503 `rollout_incomplete` until every live replica runs `DECISION_STRATA_MIGRATION`:
    an older replica's erasure and privacy purge have no step for loom.decision_strata."""
    await machines.require_fleet(get_client(), DECISION_STRATA_MIGRATION)


async def handle_decision_sample(input: DecisionSampleInput) -> DecisionSampleOutput:
    if input.action == "draw":
        return await draw(input)
    row = await (close(input) if input.action == "close" else _named_task(input))
    if row is None:
        return DecisionSampleOutput(state="none")
    return await get(input, row)


def sample_audit_subject(input: DecisionSampleInput, response: dict[str, Any]) -> dict[str, Any]:
    """What the audit row records: the action, the task and its state, never an item."""
    return {
        "org": input.org,
        "namespace": input.namespace,
        "action": input.action,
        "task_id": str(response.get("task_id") or ""),
        "state": str(response.get("state") or ""),
    }


async def _named_task(input: DecisionSampleInput) -> dict[str, Any] | None:
    """The task `task_id` names, '' the latest; None when the namespace has none. A named
    task of another namespace, or of none, is missing (404)."""
    if not input.task_id:
        return await store.latest_task(input.org, input.namespace)
    row = await store.task(input.org, input.namespace, input.task_id)
    if row is None:
        raise NotFoundError("no decision sample task with this id in the namespace")
    return row


# --- draw -----------------------------------------------------------------------------------


async def draw(input: DecisionSampleInput) -> DecisionSampleOutput:
    """Draw a new task by `input.rule` and answer it as `get` does. 409 `task_open` while
    a task is open, 503 `draw_busy` while another draw of the namespace holds its claim."""
    await require_fleet()
    org, namespace = input.org, input.namespace
    claim = "decision-strata:" + json.dumps([org, namespace])
    async with leases.holding(claim, ttl_s=leases.claim_ttl_s(DRAW_WORK_S)) as held:
        if not held:
            raise OverloadedError(
                "another draw of this namespace is running; retry shortly",
                retry_after_s=5,
                reason="draw_busy",
            )
        latest = await store.latest_task(org, namespace)
        if latest is not None and latest["state"] == "open":
            raise PreconditionFailedError(
                "a decision sample task is open in this namespace; close it before drawing another",
                reason="task_open",
                task_id=latest["task_id"],
            )
        sources = await list_sources(org, namespace)
        rule = resolve_rule(input.rule or SampleRuleIn(), [s.name for s in sources])
        mining = [
            s.name
            for s in sources
            if drawn_from(s) and (not rule.sources or s.name in rule.sources)
        ]
        mirrors = await mirrors_of(org, [namespace], live_only=True)
        rows = await _drawn_rows(org, namespace, rule, mining, mirrors)
        await store.insert_rows(rows)
    return await get(input, rows[0])


def drawn_from(src: KnowledgeSource) -> bool:
    """A source whose items a stratum draws, as `rule_text` states it: one that is not
    rolling (`rolling.rolling_of`), and either the miner mines it (`sources.mines`) or it
    is mirrored, so the per-item documents a mirror holds are measured too. A rolling
    copy's expiry would take its labels with it."""
    return rolling.rolling_of(src) is None and (
        source_rules.mines(src) or src.access == source_rules.MIRRORED_ACCESS
    )


def resolve_rule(asked: SampleRuleIn, names: Sequence[str]) -> SampleRule:
    """`asked` with every default filled in: all five origins, the 90 days before now, a
    fresh seed. 422 `window` for an empty window or one wider than `WINDOW_DAYS_MAX`
    days, `unknown_source` naming a source the namespace does not hold."""
    until = asked.until.astimezone(UTC) if asked.until else datetime.now(UTC)
    since = asked.since.astimezone(UTC) if asked.since else until - timedelta(WINDOW_DAYS_DEFAULT)
    if not since < until <= since + timedelta(WINDOW_DAYS_MAX):
        raise ValidationError(
            f"since must be before until, at most {WINDOW_DAYS_MAX} days before it",
            reason="window",
        )
    unknown = next((s for s in asked.sources if s not in names), None)
    if unknown is not None:
        raise ValidationError(
            "the namespace holds no source of this name", reason="unknown_source", source=unknown
        )
    return SampleRule(
        origins=tuple(o for o in STRATUM_ORIGINS if not asked.origins or o in asked.origins),
        precision_per_origin=asked.precision_per_origin,
        documents_per_origin=asked.documents_per_origin,
        linked=asked.linked,
        since=since,
        until=until,
        sources=tuple(dict.fromkeys(asked.sources)),
        seed=secrets.randbelow(SEED_MAX + 1) if asked.seed is None else asked.seed,
    )


def written_by(*, default: str) -> dict[str, Any]:
    """Who writes a row, from the request alone: its actor, its source class (`default`
    unless the request declares a downgrade), and the user the token reads as."""
    auth = current_auth()
    return {
        "actor": writer_actor(),
        "source_class": source_class_for(default=default),
        "agent": "-",
        "user_id": (auth.read_user_id if auth is not None else "") or "-",
        "session_id": "-",
    }


class _Draw:
    """The rows of one draw: its task row first, then one row per item. `exclude` is the
    term that leaves out the copies a read of the drawn namespaces withholds
    (`copy_freshness.Withheld.sql`), which every document read of the draw takes."""

    def __init__(
        self, org: str, namespace: str, rule: SampleRule, exclude: Callable[[dict[str, Any]], str]
    ) -> None:
        self.org, self.namespace, self.rule, self.exclude = org, namespace, rule, exclude
        self.task_id = secrets.token_hex(16)
        self.common = {
            **store.BLANK,
            "org": org,
            "namespace": namespace,
            "task_id": self.task_id,
            **written_by(default="observed"),
            "expires_at": naive_utc_now_seconds() + timedelta(days=TASK_DAYS),
        }
        self.rows: list[dict[str, Any]] = [
            {**self.common, "row_kind": "task", "body": rule_to_json(rule), "state": "open"}
        ]
        self.drawn: set[tuple[str, str]] = set()  # (item_namespace, source_uri) of documents

    def item(
        self, kind: str, key_namespace: str, key: str, set_id: str = "", **columns: Any
    ) -> str:
        """Add an item row keyed by `key` (a decision's key or a document's address) in
        `key_namespace`; its set is `set_id`, else its own. Answers its id."""
        item_id = sampled_id(self.task_id, kind, key_namespace, key)
        self.rows.append(
            {
                **self.common,
                "row_kind": "item",
                "item_id": item_id,
                "item_kind": kind,
                "set_id": set_id or item_id,
                **columns,
            }
        )
        return item_id


async def _drawn_rows(
    org: str,
    namespace: str,
    rule: SampleRule,
    mining: Sequence[str],
    mirrors: Mapping[str, str],
) -> list[dict[str, Any]]:
    namespaces = [namespace, *mirrors]
    held = await copy_freshness.withheld(org, namespaces)
    out = _Draw(org, namespace, rule, held.sql)
    await _precision(out, namespaces, mining, mirrors)
    sampled = await _labelling(out, namespaces, mining, mirrors)
    if rule.linked and sampled:
        await _linked(out, sampled, mining)
    return out.rows


async def _precision(
    out: _Draw, namespaces: list[str], mining: Sequence[str], mirrors: Mapping[str, str]
) -> None:
    """Each origin's first mined decisions in the hash order whose first item the caller's
    read serves, by that item, with the people fields its mined version states. A decision
    whose active record the caller's read does not return is left out, and its origin
    reads short: a draw records what a record states only for a record its caller reads."""
    rule = out.rule
    found = await decision_sample.mined_candidates(
        out.org,
        namespaces,
        origins=rule.origins,
        per_origin=rule.precision_per_origin,
        seed=rule.seed,
        since=to_naive_utc(rule.since),
        until=to_naive_utc(rule.until),
        sources=mining,
        exclude=out.exclude,
    )
    stated = await decision_sample.people_stated(
        out.org, [(r["namespace"], r["memory_key"]) for r in found]
    )
    for r in found:
        people = stated.get((r["namespace"], r["memory_key"]))
        if people is None:
            continue
        out.item(
            "precision",
            r["namespace"],
            r["memory_key"],
            origin=r["origin"],
            item_namespace=r["doc_namespace"],
            source_uri=r["source_uri"],
            revision=int(r["doc_revision"]),
            source_name=r["source_name"],
            per_item=int(r["doc_namespace"] in mirrors),
            memory_id=r["memory_id"],
            memory_key=r["memory_key"],
            body=json.dumps(people),
        )


def _origin(row: Mapping[str, Any]) -> str:
    """A candidate document's origin, read from its origin keys alone."""
    return origin_of({k: row[k] for k in ORIGIN_KEYS if row[k]})


def _in_hash_order(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda r: (int(r["h"]), r["namespace"], r["source_uri"]))


async def _labelling(
    out: _Draw, namespaces: list[str], mining: Sequence[str], mirrors: Mapping[str, str]
) -> list[tuple[str, str]]:
    """Each origin's first documents in the hash order, with the revision live now; one
    no longer live is left out, and the origin reads short. Answers the sampled documents
    of the namespace itself, as (item id, address), in the hash order."""
    rule = out.rule
    if rule.documents_per_origin <= 0:
        return []
    found = await store.document_candidates(
        out.org,
        namespaces,
        mining,
        seed=rule.seed,
        per=rule.documents_per_origin,
        since=to_naive_utc(rule.since),
        until=to_naive_utc(rule.until),
        exclude=out.exclude,
    )
    taken: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in _in_hash_order(found):
        origin = _origin(r)
        if origin in rule.origins and len(taken[origin]) < rule.documents_per_origin:
            taken[origin].append(r)
    kept = _in_hash_order(r for rows in taken.values() for r in rows)
    heads = await live_heads(out.org, kept)
    sampled: list[tuple[str, str]] = []
    for r in kept:
        head = heads.get((r["namespace"], r["source_uri"]))
        if head is None:
            continue
        item_id = out.item(
            "labelling",
            r["namespace"],
            r["source_uri"],
            origin=_origin(r),
            item_namespace=r["namespace"],
            source_uri=r["source_uri"],
            revision=head.revision,
            source_name=r["source_name"],
            per_item=int(r["namespace"] in mirrors),
        )
        out.drawn.add((r["namespace"], r["source_uri"]))
        if r["namespace"] == out.namespace:
            sampled.append((item_id, r["source_uri"]))
    return sampled


async def _live_heads(
    org: str, namespace: str, uris: Iterable[str]
) -> dict[str, documents.RevisionHead]:
    """`documents.revision_heads` of the `uris` a read of `namespace` serves, a withheld
    copy read as no document (`copy_freshness.served`), a form field's worth of addresses
    a read (`ch_params.chunks`): a task's addresses outgrow one bound list."""
    out: dict[str, documents.RevisionHead] = {}
    served = await copy_freshness.served(org, namespace, sorted(set(uris)))
    for part in ch_params.chunks(served):
        out |= await documents.revision_heads(org, namespace, part)
    return out


async def live_heads(
    org: str, rows: Iterable[Mapping[str, Any]]
) -> dict[tuple[str, str], documents.RevisionHead]:
    """The live head of each row's address, read per namespace under either authority, the
    namespaces read together."""
    by_namespace: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        by_namespace[r["namespace"]].append(r["source_uri"])
    found = await asyncio.gather(*(_live_heads(org, ns, uris) for ns, uris in by_namespace.items()))
    return {
        (ns, uri): head
        for ns, heads in zip(by_namespace, found, strict=True)
        for uri, head in heads.items()
    }


def _key(org: str, uri: str) -> int:
    """The address key of `uri`; 0, which no key is, for an address no link can name."""
    try:
        return addresses.key(org, uri)
    except ValueError:
        return 0


async def _linked(out: _Draw, sampled: list[tuple[str, str]], mining: Sequence[str]) -> None:
    """Into each sampled document's set, in the hash order, up to `LINKED_MAX` live
    documents of the namespace's mining sources that one of its links names and no set
    holds yet. The links and the documents they name are read under the caller's label
    condition (`store.linked_addresses`, `store.documents_at`)."""
    keys: dict[int, list[str]] = defaultdict(list)  # address key -> sampled item ids
    for item_id, uri in sampled:
        if k := _key(out.org, uri):
            keys[k].append(item_id)
    links = await store.linked_addresses(
        out.org, out.namespace, list(keys), seed=out.rule.seed, per=LINKS_READ
    )
    if not links:
        return
    named: dict[str, list[int]] = defaultdict(list)  # sampled item id -> linked address keys
    for r in links:
        for item_id in keys[int(r["end_key"])]:
            named[item_id].append(int(r["other_key"]))
    found = await _named_documents(out, links, mining)
    for set_id, _uri in sampled:
        joined = 0
        for k in named.get(set_id, ()):
            if joined == LINKED_MAX:
                break
            if k not in found:
                continue
            r, head = found[k]
            if (out.namespace, r["source_uri"]) in out.drawn:
                continue
            out.item(
                "labelling",
                out.namespace,
                r["source_uri"],
                set_id,
                origin=_origin(r),
                item_namespace=out.namespace,
                source_uri=r["source_uri"],
                revision=head.revision,
                source_name=r["source_name"],
                per_item=0,
            )
            out.drawn.add((out.namespace, r["source_uri"]))
            joined += 1


async def _named_documents(
    out: _Draw, links: Sequence[Mapping[str, Any]], mining: Sequence[str]
) -> dict[int, tuple[dict[str, Any], documents.RevisionHead]]:
    """The live document of the namespace's mining sources at each address key `links`
    name. A link holds the canonical address, so a document is matched by its address
    key, whatever spelling it is stored at; of two spellings stored apart, the first."""
    wanted = {int(r["other_key"]) for r in links}
    found = await store.documents_at(
        out.org,
        out.namespace,
        mining,
        sorted({r["other_address"] for r in links}),
        exclude=out.exclude,
    )
    keyed = sorted(
        ((k, r) for r in found if (k := _key(out.org, r["source_uri"])) in wanted),
        key=lambda kr: kr[1]["source_uri"],
    )
    heads = await live_heads(out.org, (r for _, r in keyed))
    named: dict[int, tuple[dict[str, Any], documents.RevisionHead]] = {}
    for k, r in keyed:
        if (head := heads.get((r["namespace"], r["source_uri"]))) is not None:
            named.setdefault(k, (r, head))
    return named


# --- get and close --------------------------------------------------------------------------


async def close(input: DecisionSampleInput) -> dict[str, Any] | None:
    """Close the task `input` names: the fleet gate first, before any statement, then a
    newer task row with `state = 'closed'` that copies every column of the one it
    replaces. A closed task is answered unchanged; a namespace with no task answers None
    and nothing is written."""
    await require_fleet()
    row = await _named_task(input)
    if row is None or row["state"] == "closed":
        return row
    closed = {**row, "org": input.org, "namespace": input.namespace, "state": "closed"}
    await store.insert_rows([closed])
    return closed


def _drawn_at(row: Mapping[str, Any]) -> datetime:
    """When the task was drawn: its rows expire `TASK_DAYS` after it (UTC)."""
    expires: datetime = row["expires_at"]
    expires = expires.replace(tzinfo=UTC) if expires.tzinfo is None else expires
    return expires - timedelta(days=TASK_DAYS)


def wire_rule(rule: SampleRule) -> SampleRuleIn:
    """`rule` as a reply names it, every field `SampleRuleIn` names filled in."""
    return SampleRuleIn.model_validate(asdict(rule))


async def get(input: DecisionSampleInput, row: dict[str, Any]) -> DecisionSampleOutput:
    """The task `row` reads, its progress per origin and, with `include_items`, a page of
    the items the caller's own read admits."""
    rule = rule_from_json(row["body"])
    task_id = str(row["task_id"])
    out = DecisionSampleOutput(
        task_id=task_id,
        state=row["state"],
        rule=wire_rule(rule),
        rule_text=rule_text(rule),
        drawn_at=_drawn_at(row),
        origins=await _progress(input.org, input.namespace, task_id, rule),
    )
    if not input.include_items:
        return out
    page = await store.items_page(
        input.org, input.namespace, task_id, after=input.cursor, limit=input.limit + 1
    )
    more = len(page) > input.limit
    page = page[: input.limit]
    shown = await admitted(input.org, input.namespace, page)
    out.items = [item_out(input.namespace, r) for r in page if r["item_id"] in shown]
    out.hidden_items = len(page) - len(out.items)
    out.next_cursor = page[-1]["item_id"] if more else ""
    return out


async def _progress(
    org: str, namespace: str, task_id: str, rule: SampleRule
) -> dict[str, OriginProgress]:
    """Per origin of the rule: what was drawn, what the draw found short of the rule, how
    far labelling got, and the items whose address holds no live document now, by head
    reads per namespace."""
    rows, marks = await asyncio.gather(
        store.progress(org, namespace, task_id), store.marks(org, namespace, task_id)
    )
    by_namespace: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        by_namespace[r["item_namespace"]].update(r["uris"])
    live = {
        (ns, uri) for ns, uris in by_namespace.items() for uri in await _live_heads(org, ns, uris)
    }
    out: dict[str, OriginProgress] = {origin: OriginProgress() for origin in rule.origins}
    for r in rows:
        p = out.setdefault(r["origin"], OriginProgress())
        p.precision_drawn += int(r["precision_drawn"])
        p.documents_drawn += int(r["documents_drawn"])
        p.linked_drawn += int(r["linked_drawn"])
        p.left += sum((r["item_namespace"], uri) not in live for uri in r["uris"])
    for origin, (claimed, twice, adjudicated) in progress_counts(marks).items():
        p = out.setdefault(origin, OriginProgress())
        p.claimed, p.labelled_twice, p.adjudicated = claimed, twice, adjudicated
    for origin, p in out.items():
        if origin in rule.origins:
            p.short = max(0, rule.precision_per_origin - p.precision_drawn) + max(
                0, rule.documents_per_origin - p.documents_drawn
            )
    return out


def _copy_of(row: Mapping[str, Any]) -> tuple[str, str]:
    """A per-item item's stored address as the item address a read serves it at and the
    source id of its copy: the text before and after its last `#`."""
    address, _, source = str(row["source_uri"]).rpartition("#")
    return address, source


def item_out(namespace: str, row: Mapping[str, Any]) -> SampledItemOut:
    return SampledItemOut(
        item_id=row["item_id"],
        item_kind=row["item_kind"],
        origin=row["origin"],
        namespace=namespace,
        access="per_item" if row["per_item"] else "namespace",
        source_uri=_copy_of(row)[0] if row["per_item"] else row["source_uri"],
        revision=int(row["revision"]),
        set_id=row["set_id"],
        memory_id=row["memory_id"],
        memory_key=row["memory_key"],
    )


async def admitted(org: str, namespace: str, items: Sequence[Mapping[str, Any]]) -> set[str]:
    """The ids of `items` the caller's own read admits. An item of the namespace: when the
    reader's label condition admits its document, live or deleted, as every knowledge
    read of the namespace does (`documents.admitted_at`), and no read withholds its copy
    (`copy_freshness.kept_at`). A per-item item: when the reader's access list admits
    its copy now, the exact-address check a get of a mirrored copy runs
    (`known_documents`), whose proof is retained, so the reply is sent only once it holds
    again. A decision, also only when the reader's read returns its active record: its
    lineage, the key and the document it names, is served only with it, and its record's
    label is not its first document's alone. No token writes a mirror, so a mined
    decision is the namespace's."""
    decisions = sorted({str(r["memory_key"]) for r in items if r["item_kind"] == "precision"})
    read = await decision_sample.records_read(org, namespace, decisions)
    # Item ids by their document's (namespace, address), and by their copy as
    # `known_documents` names it: (the item address, '<mirror>/<source id>').
    own: dict[tuple[str, str], list[str]] = defaultdict(list)
    copies: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in items:
        item_id = str(r["item_id"])
        if r["item_kind"] == "precision" and r["memory_key"] not in read:
            continue
        if r["per_item"]:
            address, source = _copy_of(r)
            copies[(address, f"{r['item_namespace']}/{source}")].append(item_id)
        else:
            own[(str(r["item_namespace"]), str(r["source_uri"]))].append(item_id)
    shown = await documents.admitted_at(org, await copy_freshness.kept_at(org, own))
    out = {i for key in shown for i in own[key]}
    if copies:
        known = await known_documents(org, namespace, list(copies), publish=True)
        out.update(i for key in known for i in copies[key])
    return out
