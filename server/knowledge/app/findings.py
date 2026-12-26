"""Agent findings as links (docs/features/memory/writing.md#findings-as-links).

A record schema that declares `link` makes each of its active records one lead link from
the item its address field names to the record, `record:<namespace>/<schema>/<key>`,
asserted by the writing agent and owned by the record. A namespace admin's confirmation
adds that person's decided assertion of the same link. Both writers hold one lease per
finding and read the record's head and the owner's links under it with sequential
consistency: a record write asserts its link only while its record is the key's newest,
so the newest record's own write leaves the links, under its own writer, and a
confirmation never outlives the rewrite that moved its link or gave the key another
user's record. A links read resolves a finding to its record (`resolve_records`), titled
with the record's own text.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator, Collection, Iterable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Final

from server.auth import machines
from server.core import label_scope, leases
from server.core.ch import decision_reads, get_client, own_write_reads, query_tag
from server.core.errors import (
    NotFoundError,
    OverloadedError,
    PreconditionFailedError,
    ValidationError,
)
from server.core.ifc import copied_class
from server.identity.app.namespace_ontology import load_relations
from server.identity.app.request_scope import request_narrowed
from server.identity.domain import relations
from server.identity.domain.relations import RelationIndex
from server.knowledge.api.models_findings import (
    KnowledgeLinksConfirmInput,
    KnowledgeLinksConfirmOutput,
)
from server.knowledge.app import document_rules
from server.knowledge.app import item_links_write as links_write
from server.knowledge.domain import mark_notes
from server.knowledge.domain.addresses import ADDRESS_CHARS_MAX
from server.knowledge.domain.findings import (
    FINDINGS_MIGRATION,
    FieldSpec,
    FindingRef,
    SchemaLink,
    dropped,
    finding_address,
    finding_title,
    link_relation,
    loads_link,
    parse_finding_address,
    parse_link,
    relation_sentence,
    same_triple,
)
from server.knowledge.domain.item_links import (
    Authority,
    Basis,
    ItemRef,
    LinkAssertion,
    Writer,
    agent_asserter,
    person_asserter,
    stored_address,
)
from server.knowledge.store import item_links as links_store
from server.memory.api.models_records import (
    FindingLink,
    MemoryRecordWriteInput,
    SchemaFieldInput,
    SchemaLinkInput,
)
from server.memory.app import records as memory_records
from server.memory.app.decisions import parse_record_json
from server.memory.app.log_once import LogOnce
from server.memory.app.provenance import writer_actor
from server.memory.app.records import RecordHead
from server.memory.domain.provenance import fenced_class, source_class_for
from server.memory.domain.record_kinds import KINDS
from server.observability import degradations, metrics
from server.observability.budget_shape import note_budget_shape

log = logging.getLogger(__name__)

OWNER_LEASE_TTL_S: Final = 30  # not a setting: one owner's assert, a few statements
OWNER_LEASE_WAIT_S: Final = 5  # not a setting: how long a writer waits for the other
# The asserter class a record write replaces: a finding lists its latest writing agent.
AGENT_ASSERTERS: Final = "agent:"
# The schemas of the built-in record kinds, whose records never declare a link.
KIND_SCHEMAS: Final = frozenset(spec.schema for spec in KINDS.values())
# An address names its scheme first.
_SCHEME: Final = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*:")
_MISSING: Final = "No such finding in this namespace."
# The refusals of a record write whose record is stored, each text saying so.
_STORED_REFUSALS: Final = frozenset({"finding_busy", "finding_unlinked"})
_UNREADABLE = LogOnce()


@dataclass(frozen=True, slots=True)
class Finding:
    """The link one record write asserts: the record, its owner item, the agent's
    assertion and the writer identity it carries (the record's)."""

    ref: FindingRef
    item: ItemRef
    assertion: LinkAssertion
    writer: Writer


@dataclass(frozen=True, slots=True)
class RecordNode:
    """A finding's record as a links read shows it: its namespace, its title and the
    class of that text (`imported` or `external` for a copied record, '' for Loom's)."""

    namespace: str
    title: str
    source_class: str


# ---- declaring a link ----


async def check_link(
    org: str,
    namespace: str,
    schema_name: str,
    link: SchemaLinkInput,
    fields: Sequence[SchemaFieldInput],
) -> SchemaLink:
    """The link a schema registered with `fields` declares, its title field chosen: 422
    with the first refusal (`parse_link`), then 503 `rollout_incomplete` until every live
    replica stores it."""
    out = parse_link(
        link.relation,
        link.address_field,
        link.title_field,
        [FieldSpec(f.name, f.type, f.identity, f.required) for f in fields],
        await load_relations(org, namespace),
        schema_name=schema_name,
        kind_schemas=KIND_SCHEMAS,
    )
    if not isinstance(out, SchemaLink):
        raise ValidationError(out.message, reason=out.reason, field=out.field)
    await machines.require_fleet(get_client(), FINDINGS_MIGRATION)
    return out


# ---- a record write's link ----


def _item_address(value: object) -> str | None:
    """The item address a finding's address field holds, as a link stores it; None for a
    value that names no scheme or is no address."""
    if not isinstance(value, str) or not _SCHEME.match(value.strip()):
        return None
    try:
        return stored_address(value)[0]
    except ValueError:
        return None


async def _finding_of(
    org: str, ref: FindingRef, link: SchemaLink, value: object, writer: Writer
) -> Finding:
    """The finding of record `ref` whose address field holds `value`; 422 when it links
    nothing: no item address, a key too long to address, or a relation the namespace
    refuses now (`link_relation`)."""
    address = _item_address(value)
    if address is None:
        raise ValidationError(
            f"Not stored: {link.address_field} holds no item address (scheme:rest, such as "
            "issue://example/app/2).",
            reason="invalid_address",
            field=f"fields.{link.address_field}",
        )
    owner = finding_address(ref.namespace, ref.schema, ref.memory_key)
    if len(owner) > ADDRESS_CHARS_MAX:
        raise ValidationError(
            "Not stored: this record's key makes an address over 2,048 characters; use a "
            "shorter key.",
            reason="invalid_address",
            field="memory_key",
        )
    n = link_relation(await load_relations(org, ref.namespace), link.relation, address, owner)
    if isinstance(n, relations.Refusal):
        raise ValidationError(
            f"Not stored: schema {ref.schema} links by relation {link.relation}: "
            f"{relation_sentence(n.reason)}; a namespace admin registers the schema again with "
            "another relation.",
            reason=n.reason,
            field="link.relation",
        )
    authority = relations.settle_authority(n.definition, policy_matched=False, basis=Basis.INFERRED)
    assertion = LinkAssertion(
        n.relation,
        n.from_address,
        n.to_address,
        Basis.INFERRED,
        Authority(authority),
        agent_asserter(writer.actor or "unknown"),
    )
    return Finding(ref, ItemRef(org, ref.namespace, owner, 0), assertion, writer)


async def prepare(input: MemoryRecordWriteInput, link_json: str, memory_key: str) -> Finding | None:
    """The finding a record write asserts once its record is stored, checked before the
    record is written, so a refusal stores nothing: 503 `rollout_incomplete` before every
    live replica writes links, 422 `invalid_address` or the relation's refusal. None for a
    link this build cannot read, which asserts nothing and is logged once per schema."""
    link = loads_link(link_json)
    if link is None:
        if _UNREADABLE.first((input.org, input.namespace, input.schema_name)):
            log.warning(
                "record schema %s/%s declares a link this build cannot read; its records "
                "assert no link",
                input.namespace,
                input.schema_name,
            )
        return None
    if not await links_write.links_open():
        raise links_write.not_ready()
    note_budget_shape("finding")
    field = input.fields.get(link.address_field)
    actor = writer_actor(fallback=input.agent)
    writer = Writer(
        actor=actor,
        source_class=source_class_for(default="asserted", requested=input.source_class),
        agent=input.agent or "-",
        user_id=input.user_id or "-",
        session_id=input.session_id or "-",
    )
    ref = FindingRef(input.namespace, input.schema_name, memory_key)
    return await _finding_of(input.org, ref, link, None if field is None else field.value, writer)


@asynccontextmanager
async def _owner_lease(org: str, owner: str, *, busy: str) -> AsyncIterator[None]:
    """The finding's lease, which both of its writers hold; 503 `finding_busy` with the
    caller's text (`busy`) when another write keeps it past the wait. LeaseUnavailable
    propagates: a lease nobody confirmed is not held."""
    async with leases.holding(
        f"finding:{org}:{owner}",
        ttl_s=OWNER_LEASE_TTL_S,
        wait_s=OWNER_LEASE_WAIT_S,
        settle_writes=True,
    ) as mine:
        if not mine:
            raise OverloadedError(
                mark_notes.refusal_text(busy), retry_after_s=1, reason="finding_busy"
            )
        yield


async def record_written(f: Finding, *, record_id: str) -> FindingLink | None:
    """Assert the finding of the record `record_id` just stored, under its lease, while
    that record is the key's newest: the link as the class of agent assertions, then the
    retraction of each person's confirmation of another link or of another user's record.
    The link asserted; None, asserting nothing, when the key's newest active record is
    another (a later write of the key, which links it under its own writer) or none (an
    erasure or a status change since the store). 503 `finding_unlinked` when the link
    store refuses the link (a relation retired since `prepare`, the item's cap), and 503
    `finding_busy` while the other writer holds the lease; raises as `assert_links` does."""
    org = f.item.org
    with query_tag("findings.assert"):
        async with _owner_lease(org, f.item.owner_uri, busy="finding_busy_stored"):
            # This call or the lease's last holder wrote the head and the links, maybe on a
            # replica a plain read does not reach, and what the read finds is asserted.
            with own_write_reads(), decision_reads():
                head = (await memory_records.key_heads(org, [f.ref.key])).get(f.ref.key)
                if head is None or head.record_id != record_id:
                    return None
                counts = await links_write.assert_links(
                    f.item, [f.assertion], asserters=AGENT_ASSERTERS, writer=f.writer
                )
                owned = await links_store.live_owned(org, f.item.namespace, [f.item.owner_uri])
                # A confirmation carries the user of the record it confirmed, and a user
                # erasure finds it by that user: a record of another user does not keep it.
                stale = [
                    k
                    for k, r in owned.get(f.item.owner_uri, {}).items()
                    if not r.removed
                    and r.asserter.startswith("person:")
                    and (r.user_id != f.writer.user_id or not same_triple(r, f.assertion))
                ]
                if stale:
                    await links_write.assert_exact(f.item, (), retract=stale, writer=f.writer)
    if dropped(counts) is not None:
        raise _unlinked()
    metrics.record_finding("written", f.assertion.relation)
    return FindingLink(
        relation=f.assertion.relation,
        from_address=f.assertion.from_address,
        to_address=f.assertion.to_address,
    )


def _unlinked() -> OverloadedError:
    return OverloadedError(
        mark_notes.refusal_text("finding_unlinked"), retry_after_s=1, reason="finding_unlinked"
    )


def unlinked(e: Exception) -> Exception:
    """What a record write answers when its record is stored and its link is not: a
    refusal of `record_written` itself, whose text says so, else 503 `finding_unlinked`."""
    if isinstance(e, OverloadedError) and e.extra.get("reason") in _STORED_REFUSALS:
        return e
    return _unlinked()


# ---- a person's confirmation ----


def _missing() -> NotFoundError:
    """The one answer of every finding the caller cannot confirm because it is not there
    for them: another namespace's included, so reach is never confirmed."""
    return NotFoundError(_MISSING)


def _refused(error: ValidationError | PreconditionFailedError, relation: str) -> Exception:
    metrics.record_finding("refused", relation)
    return error


def _confirmed_link(
    link: SchemaLink,
    ref: FindingRef,
    owner: str,
    head: RecordHead,
    from_address: str,
    ix: RelationIndex,
) -> relations.Normalised:
    """The link the record `head` of the finding `owner` asserts, normalised, when it
    still names the item the caller saw at `from_address`; 422 `not_a_finding` for a
    record that names no item, 409 `finding_changed` for one that names another, 422 for
    a relation refused now (`link_relation`)."""
    current = _item_address(parse_record_json(head.record_json).get(link.address_field))
    if current is None:
        raise _refused(_not_a_finding(), "")
    if current != _item_address(from_address):
        raise _refused(
            PreconditionFailedError(
                f"The finding now names {current}, not {from_address}; nothing was confirmed. "
                "Read the links again and confirm what they show.",
                reason="finding_changed",
                current_address=current,
            ),
            link.relation,
        )
    n = link_relation(ix, link.relation, current, owner)
    if isinstance(n, relations.Refusal):
        raise _relation_refused(ref, link, n.reason)
    return n


def _relation_refused(ref: FindingRef, link: SchemaLink, reason: str) -> Exception:
    return _refused(
        ValidationError(
            f"Nothing was confirmed: schema {ref.schema} links by relation "
            f"{link.relation}: {relation_sentence(reason)}.",
            reason=reason,
            field="link.relation",
        ),
        link.relation,
    )


def _not_a_finding() -> ValidationError:
    return ValidationError(
        "This record's schema declares no link, so it is no finding; nothing was confirmed.",
        reason="not_a_finding",
    )


async def handle_knowledge_links_confirm(
    input: KnowledgeLinksConfirmInput,
) -> KnowledgeLinksConfirmOutput:
    """`knowledge.links.confirm`: a person who administers the namespace adds their
    decided assertion of a finding's link, carrying the record's identity tuple, so the
    erasure of the record's user removes it too, and a write of the key by another user
    retracts it (`record_written`). A finding outside the namespace, of a namespace whose
    rows the caller's label scope may leave out, or with no active schema or record,
    answers 404 as a missing one; the record is read under the finding's lease, so a
    rewrite that moved the link answers 409 `finding_changed`; a link the link store
    refuses (a relation retired meanwhile) answers 422 with its reason."""
    with query_tag("knowledge.links.confirm"):
        document_rules.require_person("link_confirm")
        org, ns = input.org, input.namespace
        ref = parse_finding_address(input.finding)
        if ref is None or ref.namespace != ns:
            raise _missing()
        # A record's own label columns are not read: a namespace whose rows the caller's
        # label scope may leave out shows none of its findings, as the links read.
        if (await label_scope.scope(org, [ns])).leaves_out(ns):
            raise _missing()
        schema = await memory_records.schema_row(org, ns, ref.schema)
        if schema is None or str(schema.get("status")) != "active":
            raise _missing()
        link = loads_link(str(schema.get("link_json") or ""))
        if link is None:
            raise _refused(_not_a_finding(), "")
        ix = await load_relations(org, ns)
        item = ItemRef(org, ns, input.finding, 0)
        async with _owner_lease(org, input.finding, busy="finding_busy_confirm"):
            with own_write_reads(), decision_reads():
                head = (await memory_records.key_heads(org, [ref.key])).get(ref.key)
                if head is None:
                    raise _missing()
                n = _confirmed_link(link, ref, item.owner_uri, head, input.from_address, ix)
                actor = writer_actor()
                authority = relations.settle_authority(
                    n.definition, policy_matched=True, basis=Basis.DECIDED
                )
                a = LinkAssertion(
                    n.relation,
                    n.from_address,
                    n.to_address,
                    Basis.DECIDED,
                    Authority(authority),
                    person_asserter(actor),
                )
                writer = Writer(
                    actor=actor,
                    source_class=source_class_for(default="asserted"),
                    agent=head.agent or "-",
                    user_id=head.user_id or "-",
                    session_id=head.session_id or "-",
                )
                counts = await links_write.assert_exact(item, [a], writer=writer)
                if (reason := dropped(counts)) is not None:
                    raise _relation_refused(ref, link, reason)
                owned = await links_store.live_owned(org, ns, [input.finding])
        asserters = sorted(
            r.asserter
            for r in owned.get(input.finding, {}).values()
            if not r.removed and same_triple(r, a)
        )
    written = counts.written > 0
    if written:  # a repeat that writes nothing confirms nothing new
        metrics.record_finding("confirmed", n.relation)
    return KnowledgeLinksConfirmOutput(
        finding=input.finding,
        relation=n.relation,
        from_address=n.from_address,
        to_address=n.to_address,
        authority=authority,
        asserters=asserters,
        written=written,
    )


# ---- reading findings ----


async def resolve_records(
    org: str, namespaces: Collection[str], addresses: Iterable[str]
) -> dict[str, RecordNode | None]:
    """Each finding address of `addresses`, by address: the record it names, titled with
    the record's own text, or None when the reader sees none. A record is seen only in
    `namespaces`, the reader's own (a mirror or a shadow holds no record), only by a
    request that reads whole namespaces, since records are keyed with no user, and only
    while it is active; none is seen when the records cannot be read, and a links read
    then drops their links, still answers and names `knowledge: finding_records_unread` in
    `degraded`. One keyed head read and one schema read per distinct schema, gathered; none
    without a finding address."""
    refs = {a: r for a in addresses if (r := parse_finding_address(a)) is not None}
    out: dict[str, RecordNode | None] = dict.fromkeys(refs)
    readable = {a: r for a, r in refs.items() if r.namespace in namespaces}
    if not readable or request_narrowed():
        return out
    schemas = sorted({(r.namespace, r.schema) for r in readable.values()})
    try:
        heads, *rows = await asyncio.gather(
            memory_records.key_heads(org, [r.key for r in readable.values()]),
            *(memory_records.schema_row(org, ns, name) for ns, name in schemas),
        )
    except Exception as e:  # noqa: BLE001 — a links read answers without the findings it cannot read
        log.warning("finding records unread, their links dropped: %s", type(e).__name__)
        degradations.partial("knowledge", "finding_records_unread", e)
        return out
    links = {
        pair: loads_link(str(row.get("link_json") or "")) if row else None
        for pair, row in zip(schemas, rows, strict=True)
    }
    for a, r in readable.items():
        if (head := heads.get(r.key)) is not None:
            link = links[(r.namespace, r.schema)]
            title = finding_title(parse_record_json(head.record_json), link, r.schema, r.memory_key)
            out[a] = RecordNode(r.namespace, title, copied_class(fenced_class(head.source_class)))
    return out
