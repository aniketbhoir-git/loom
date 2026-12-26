"""What a deployment decision stratum reads of mined decisions
(`server.knowledge.app.decision_strata`): each origin's sampled decisions and which people
fields each mined version states when it draws, which sampled decisions a reader's read
returns when a reply names them, and each sampled decision's standing review by a person
once it is drawn."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Final, Literal

from server.core.hashing import served_content_sha256
from server.memory.app.decision_trust import row_facts
from server.memory.app.decisions import parse_record_json
from server.memory.domain.decision_people import read_people
from server.memory.domain.lineage import EXTRACTOR_AGENT
from server.memory.domain.review_state import adopted, derive_confirmation, standing_reject
from server.memory.store import decision_reviews, records
from server.memory.store.decision_sample import mined_candidates as mined_candidates
from server.memory.store.reads import heads_by_ids
from server.memory.store.rows import MemoryRow

# The bases under which the miner states a people field itself: said in the item, or read
# from an upstream field. An asserted, reviewed or self basis is no statement of the miner.
STATED_BASES: Final = frozenset({"stated", "field"})
# A sampled decision's standing review by a person: confirmed or corrected at its current
# content, marked wrong, or neither yet.
ReviewOutcome = Literal["correct", "wrong", "pending"]


async def people_stated(
    org: str, refs: Iterable[tuple[str, str]]
) -> dict[tuple[str, str], dict[str, bool]]:
    """For each `(namespace, memory_key)` of `refs` whose active record the request reads,
    whether the extractor's record states its decision maker, owner and due date (`maker`,
    `owner`, `due`). A field a record does not hold, or holds under another basis, reads
    False; so does every field of a key whose active record another writer holds. A key
    with no active record the request's label condition keeps is absent."""
    by_namespace: dict[str, list[str]] = defaultdict(list)
    for namespace, key in refs:
        by_namespace[namespace].append(key)
    out: dict[tuple[str, str], dict[str, bool]] = {}
    for namespace, keys in by_namespace.items():
        for r in await records.active_decision_records(org, namespace, keys):
            if r.identity[0] != EXTRACTOR_AGENT:
                out[(namespace, r.memory_key)] = {"maker": False, "owner": False, "due": False}
                continue
            people = read_people(parse_record_json(r.record_json), writer_agent=EXTRACTOR_AGENT)
            out[(namespace, r.memory_key)] = {
                "maker": people.decision_maker_basis in STATED_BASES,
                "owner": people.owner_basis in STATED_BASES,
                "due": people.due_basis in STATED_BASES,
            }
    return out


async def records_read(org: str, namespace: str, keys: Sequence[str]) -> set[str]:
    """The `keys` of `namespace` whose active decision record the request's label
    condition keeps: a sampled decision's lineage is named only with its record read under
    the reader's scope. No key, no read."""
    if not keys:
        return set()
    return {r.memory_key for r in await records.active_decision_records(org, namespace, list(keys))}


async def review_outcomes(
    org: str, refs: Iterable[tuple[str, str]]
) -> dict[tuple[str, str], ReviewOutcome]:
    """For each `(namespace, memory_id)` of `refs`, the decision's standing review by a
    person, whoever made it, folded from its review records and its attestation as every
    read folds them (`review_state.adopted`): `wrong` while a mark stands, `correct` while
    a person's confirm or correction stands at its current content, else `pending`. A
    decision deleted or no longer the head of its key in the namespace (`heads_by_ids`),
    or one past the record limit, is `pending`. The records are one read, beside the
    heads' reads of each namespace."""
    pairs = list(refs)
    by_namespace: dict[str, list[str]] = defaultdict(list)
    for namespace, memory_id in pairs:
        by_namespace[namespace].append(memory_id)
    read, heads = await asyncio.gather(
        decision_reviews.records_of(org, pairs),
        asyncio.gather(*(heads_by_ids(org, ns, ids) for ns, ids in by_namespace.items())),
    )
    out: dict[tuple[str, str], ReviewOutcome] = {}
    for (namespace, ids), found in zip(by_namespace.items(), heads, strict=True):
        for memory_id in ids:
            head = found.get(memory_id)
            out[(namespace, memory_id)] = "pending" if head is None else _outcome(head, read)
    return out


def _outcome(head: MemoryRow, read: decision_reviews.RecordsRead) -> ReviewOutcome:
    sha = served_content_sha256(head.value)
    facts = row_facts(head, current_sha256=sha)
    try:
        folded = adopted(read.get(str(head.memory_id)), facts)
    except decision_reviews.RecordsTooMany:
        return "pending"
    if standing_reject(folded) is not None:
        return "wrong"
    confirmation = derive_confirmation(folded, current_sha256=sha, head_actor=facts.head_actor)
    return "pending" if confirmation.state == "unconfirmed" else "correct"


__all__ = [
    "STATED_BASES",
    "ReviewOutcome",
    "mined_candidates",
    "people_stated",
    "records_read",
    "review_outcomes",
]
