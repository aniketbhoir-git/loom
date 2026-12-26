"""namespace.validate — one read-only conformance report for a namespace.

The integrity gauges in `server/observability/otel_probes.py` tell an OPERATOR that
something is wrong somewhere in the cluster. Nothing told the AGENT that
just finished writing whether it left its own namespace consistent. This
handler is that call: the same class of invariants, scoped to one
(org, namespace), returned with samples the caller can act on.

Twenty-two checks, each a read over existing tables (the four `code_unlinked_*` share
one; `ontology_warnings` and `types_over_offer` read the namespace's cached vocabulary).
No mutation, no new storage. A check that fails to run is reported in `skipped` and the
rest still return — the report closes a task, it must never fail one. A `keys` list too
long for one bound parameter, or one UTF-8 cannot encode, is refused before any check:
every check but `event_stale` binds the list whole. Under Postgres the checks start once
ClickHouse holds what the namespace committed (`pg_validation.published_reads`; as for a
search, the wait may publish another writer's lapsed deliveries); a wait that runs out, or
a Postgres that does not answer, is reported as `projection` in `skipped` and `coverage`.

Severity is fixed per check, not per row:

  error   — a storage invariant is violated (two tables disagree about one
            fact; a vector with no memory; a memory with no vector past the
            worker's grace). Readers see different truths depending on which
            table they hit.
  warning — a lifecycle state that nothing will resolve on its own (a
            conflict nobody reviewed, a duplicate whose canonical is gone, a
            fact whose stated validity has ended but is still active, an
            attestation the content has outrun).
  info    — a quality signal (an unsourced, low-confidence row: the agent's
            own inference stored as if it were observed).
"""

from __future__ import annotations

import asyncio
import functools
import logging
from collections import Counter
from collections.abc import Awaitable, Callable
from typing import Any

from server.core import ch_params, label_scope
from server.core.ch import CHClient, get_client
from server.core.datetimes import naive_utc_now_seconds
from server.core.errors import ValidationError
from server.identity.api.models_namespace_catalog import (
    NamespaceValidateInput,
    NamespaceValidateOutput,
    _NamespaceValidateFinding,
)
from server.identity.app import namespace_ontology
from server.identity.app.report_rules import RuleContract, RuleLog, attach_evidence
from server.identity.domain.ontology_layers import section_warnings, term_warnings
from server.identity.domain.ontology_offer import OFFERED_ONTOLOGY_NAMES
from server.memory.app import code_unlinked, dedup, event_ref_reads
from server.memory.app.search import pg_validation
from server.memory.domain.delete_marks import TRACE_BODY_SQL
from server.memory.domain.trust import STALE_SQL

log = logging.getLogger(__name__)


# Full tenancy identity. Joining loom.memory to loom.memory_embeddings on
# anything coarser produces a cross product (the gauge measured 16x
# inflation on (org, namespace, memory_key) alone).
_IDENT = "org, namespace, agent, user_id, session_id, memory_key"
_IDENT_JOIN = (
    "a.org = b.org AND a.namespace = b.namespace AND a.agent = b.agent "
    "AND a.user_id = b.user_id AND a.session_id = b.session_id "
    "AND a.memory_key = b.memory_key"
)

# Every sample query returns `total` (count() OVER (), computed before LIMIT)
# alongside up to `lim` sample rows. One round-trip per check.
# A report scoped to the keys one session wrote. With no keys the predicate is a constant
# `empty([])` ClickHouse folds away, so the unscoped report costs nothing extra; with keys,
# `memory_key IN` is a secondary-key filter inside the namespace. Every check that reads
# loom.memory or loom.memory_embeddings carries it.
_KEYS = "(empty({keys:Array(String)}) OR memory_key IN {keys:Array(String)})"
# Where a check names its namespaces: the whole label condition of the request
# (`/*label*/`) where versions are resolved, the names alone (`/*key*/`) before an argMax
# that tests the condition in its HAVING, which selects the label columns it tests at
# `/*newest_label*/`. `_validate` fills each place into each statement
# (`label_scope.fill`).
# `_LIVE_ANY_KEY` reads past `keys`: a duplicate's canonical may be a key the caller did not name.
_LIVE_ANY_KEY = (
    "FROM loom.memory FINAL WHERE org = {org:String} AND /*label*/ AND tombstoned_at IS NULL"
)
_LIVE = f"{_LIVE_ANY_KEY} AND {_KEYS}"

# Time cues a fact's text can carry without the extractor having resolved an
# event date for it. Deliberately narrow (relative phrases, month names,
# four-digit years): a broad list would report every "then" as a finding.
_TIME_CUE_RE = (
    r"\b(yesterday|tomorrow|tonight|recently|last (week|month|year|weekend|night|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)|next (week|month|year)|"
    r"\d+ (days?|weeks?|months?|years?) ago|(in|since|by|on) (january|february|march|"
    r"april|may|june|july|august|september|october|november|december)\b|"
    r"\b(19|20)\d\d)\b"
)

_CHECKS: dict[str, tuple[str, str, str]] = {
    # name: (severity, detail, sql)
    "divergent_entities": (
        "error",
        "loom.memory and loom.memory_embeddings disagree about a row's entities; "
        "the graph leg and the vector leg see different facts. Re-emit the row "
        "(memory.update_by_id) so both tables carry the same entity list.",
        f"""
        SELECT count() OVER () AS total, a.memory_key AS memory_key,
               toString(a.memory_id) AS memory_id,
               a.ents AS memory_entities, b.ents AS embedding_entities
        FROM (SELECT {_IDENT}, memory_id, arraySort(entities) AS ents {_LIVE}) AS a
        INNER JOIN (SELECT {_IDENT}, arraySort(entities) AS ents
                    FROM loom.memory_embeddings FINAL
                    WHERE org = {{org:String}} AND /*label*/
                      AND tombstoned_at IS NULL AND {_KEYS}) AS b
          ON {_IDENT_JOIN}
        WHERE a.ents != b.ents
        ORDER BY memory_key
        LIMIT {{lim:UInt32}}
        """,
    ),
    "divergent_status": (
        "error",
        "loom.memory and loom.memory_embeddings disagree about a row's status "
        "under the SAME identity (a fact superseded or conflicted in memory "
        "but still active in the pool memory.search reads, or the reverse): "
        "the reader is handed a retired fact as current. Run "
        "`loom reconcile-status --org … --namespace …` to re-emit the mirror rows, "
        "or memory.reindex to rebuild the embedding table from loom.memory.",
        f"""
        WITH m AS (
            SELECT {_IDENT}, argMax(status, version) AS ms,
                   argMax(memory_id, version) AS mid/*newest_label*/
            FROM loom.memory
            WHERE org = {{org:String}} AND /*key*/ AND tombstoned_at IS NULL
              AND {_KEYS}
            GROUP BY {_IDENT}
            HAVING /*label*/),
        e AS (
            SELECT {_IDENT}, argMax(status, version) AS es/*newest_label*/
            FROM loom.memory_embeddings
            WHERE org = {{org:String}} AND /*key*/ AND tombstoned_at IS NULL
              AND {_KEYS}
            GROUP BY {_IDENT}
            HAVING /*label*/)
        SELECT count() OVER () AS total, m.memory_key AS memory_key,
               toString(m.mid) AS memory_id, m.session_id AS session_id, m.ms AS memory_status,
               e.es AS embedding_status
        FROM m INNER JOIN e USING ({_IDENT})
        WHERE m.ms != e.es
        ORDER BY memory_key, session_id
        LIMIT {{lim:UInt32}}
        """,
    ),
    "orphan_vectors": (
        "error",
        "A vector whose memory row is gone: search can return a hit that "
        "resolves to nothing. memory.reindex rebuilds the embedding table "
        "from loom.memory.",
        f"""
        SELECT count() OVER () AS total, a.memory_key AS memory_key,
               a.created_at AS created_at
        FROM (SELECT {_IDENT}, created_at FROM loom.memory_embeddings FINAL
              WHERE org = {{org:String}} AND /*label*/
                AND tombstoned_at IS NULL AND embedding_dim > 0 AND {_KEYS}) AS a
        LEFT ANTI JOIN (SELECT {_IDENT} {_LIVE}) AS b
          ON {_IDENT_JOIN}
        ORDER BY memory_key
        LIMIT {{lim:UInt32}}
        """,
    ),
    "unembedded": (
        "error",
        "A live memory with no vector past the embedding worker's grace "
        "window: it is invisible to semantic search. Check the worker "
        "(embed_last_error on the embedding row) or call memory.reindex.",
        f"""
        SELECT count() OVER () AS total, a.memory_key AS memory_key,
               toString(a.memory_id) AS memory_id,
               dateDiff('second', a.created_at, now()) AS age_seconds
        FROM (SELECT {_IDENT}, memory_id, created_at {_LIVE}
              -- a high row is never embedded, by design
              AND sensitivity != 'high'
              AND created_at < now() - INTERVAL {{grace:UInt32}} SECOND) AS a
        LEFT ANTI JOIN (SELECT {_IDENT} FROM loom.memory_embeddings FINAL
                        WHERE org = {{org:String}} AND /*label*/
                          AND tombstoned_at IS NULL AND embedding_dim > 0 AND {_KEYS}) AS b
          ON {_IDENT_JOIN}
        ORDER BY age_seconds DESC
        LIMIT {{lim:UInt32}}
        """,
    ),
    "conflicted_aging": (
        "warning",
        "A write flagged as semantically colliding with an existing fact, "
        "still unresolved past conflict_age_seconds. Resolve it with "
        "conflicts.resolve (revise / contract / allow) or in the dashboard's Review queue.",
        f"""
        SELECT count() OVER () AS total, memory_key,
               toString(memory_id) AS memory_id,
               dateDiff('day', updated_at, now()) AS age_days,
               length(conflict_with) AS peers
        {_LIVE} AND status = 'conflicted'
          AND updated_at < now() - INTERVAL {{age:UInt32}} SECOND
        ORDER BY updated_at ASC
        LIMIT {{lim:UInt32}}
        """,
    ),
    "orphan_duplicates": (
        "warning",
        "A row marked duplicate whose canonical is deleted, superseded or was never "
        "stored, or leads back to the row itself: it defers to nothing and never "
        "surfaces. memory.resolve_orphan_duplicates re-activates these.",
        f"""
        SELECT count() OVER () AS total, memory_key,
               toString(memory_id) AS memory_id, duplicate_of
        {_LIVE} AND status = 'duplicate'
          AND (/*in_ring*/
               OR duplicate_of NOT IN (
                   SELECT toString(memory_id) {_LIVE_ANY_KEY}
                     AND status IN ('active', 'conflicted', 'duplicate')))
        ORDER BY memory_key
        LIMIT {{lim:UInt32}}
        """,
    ),
    "superseded_dangling": (
        "warning",
        "A superseded row whose successor is empty or no longer live: the "
        "supersession chain is broken and knowledge_time replay cannot follow "
        "it. memory.restore reactivates the row if the successor is gone for good.",
        f"""
        SELECT count() OVER () AS total, a.memory_key AS memory_key,
               toString(a.memory_id) AS memory_id, a.superseded_by AS superseded_by
        FROM (SELECT memory_key, memory_id, superseded_by {_LIVE}
              AND status = 'superseded') AS a
        LEFT ANTI JOIN (SELECT toString(memory_id) AS mid {_LIVE}
                        AND status = 'active') AS b
          ON a.superseded_by = b.mid
        ORDER BY memory_key
        LIMIT {{lim:UInt32}}
        """,
    ),
    "stale_valid_to": (
        "warning",
        "An active fact whose own stated validity (valid_to) has ended. It "
        "is still ranked as current. Write the successor fact, or tombstone "
        "it, so as-of reads and live reads agree.",
        f"""
        SELECT count() OVER () AS total, memory_key,
               toString(memory_id) AS memory_id, valid_to,
               dateDiff('day', valid_to, now()) AS days_past
        {_LIVE} AND status = 'active' AND valid_to IS NOT NULL AND valid_to < now()
        ORDER BY valid_to ASC
        LIMIT {{lim:UInt32}}
        """,
    ),
    "expired_live": (
        "warning",
        "A row past its expires_at that has not been tombstoned. The "
        "retention sweep has not run for this namespace, or it is off.",
        f"""
        SELECT count() OVER () AS total, memory_key,
               toString(memory_id) AS memory_id, expires_at
        {_LIVE} AND expires_at IS NOT NULL AND expires_at < now()
        ORDER BY expires_at ASC
        LIMIT {{lim:UInt32}}
        """,
    ),
    "stale_verification": (
        "warning",
        "A row someone attested to (verified_by) whose content has changed since "
        "— or whose attested hash cannot be matched to the row's stored hash. The "
        "badge no longer holds. Re-verify the current content with memory.verify, "
        "or revoke it, so readers stop seeing an attestation that is not live.",
        f"""
        SELECT count() OVER () AS total, memory_key,
               toString(memory_id) AS memory_id, verified_by, verified_at, confirmed_at,
               dateDiff('day', verified_at, now()) AS attested_days_ago
        {_LIVE} AND {STALE_SQL}
        ORDER BY verified_at ASC
        LIMIT {{lim:UInt32}}
        """,
    ),
    "unsourced_low_confidence": (
        "info",
        "A live row below confidence_floor with neither source_trace nor "
        "source_resource_id: an inference stored with nothing behind it. "
        "Either attach the source it came from or let it expire.",
        f"""
        SELECT count() OVER () AS total, memory_key,
               toString(memory_id) AS memory_id, confidence, agent
        {_LIVE} AND status = 'active' AND confidence < {{floor:Float32}}
          AND {TRACE_BODY_SQL} = '' AND source_resource_id = ''
        ORDER BY confidence ASC, memory_key
        LIMIT {{lim:UInt32}}
        """,
    ),
    "unanchored_time_cue": (
        "info",
        "A live fact whose text carries a time cue ('last week', 'recently', "
        "'in 2019', a month name) but no resolved event date (temporal_anchor): "
        "every date read against it — timelines, 'how long' intervals — uses the "
        "session it was said in, and date reads can only report a bound. "
        "Re-anchor it: memory.update_by_id with valid_at set to the event date, "
        "or re-ingest with observation_date so the extractor resolves the cue.",
        f"""
        SELECT count() OVER () AS total, memory_key,
               toString(memory_id) AS memory_id, toString(valid_at) AS said_on,
               substring(JSONExtractString(value), 1, 160) AS text
        {_LIVE} AND status = 'active' AND temporal_anchor IS NULL
          -- a high row's text is readable by key only: never quoted or matched here
          AND sensitivity != 'high'
          AND memory_type IN ('semantic', 'episodic', 'preference')
          AND match(lower(JSONExtractString(value)), {{cue:String}})
        ORDER BY valid_at DESC, memory_key
        LIMIT {{lim:UInt32}}
        """,
    ),
    "unresolved_evidence": (
        "warning",
        "Active facts whose extractor-supplied evidence quote does not occur "
        "in the turns it cites (grounding = 'unresolved'): the "
        "quote is a paraphrase, so the fact's tie to its source is the model's "
        "word alone. A rising share means the extraction prompt is producing "
        "paraphrase where it promises verbatim. Review the sample in the dashboard; "
        "memory.update_by_id the fact with the real quote, or tombstone it "
        "via memory.delete when the source does not support it.",
        f"""
        SELECT count() OVER () AS total, memory_key,
               toString(memory_id) AS memory_id, agent, evidence
        {_LIVE} AND status = 'active' AND grounding = 'unresolved'
          -- the evidence quote is the high row's own text
          AND sensitivity != 'high'
        ORDER BY created_at DESC, memory_key
        LIMIT {{lim:UInt32}}
        """,
    ),
}


# What every `code_unlinked_*` check reads (`code_unlinked.unlinked`).
_UNLINKED_READ = (
    f"Only the {code_unlinked.SCANNED} served memories last written are read (of those "
    "under `keys` when given), and only in an org that indexes a repository. A raw tool "
    "observation is never linked and is not read; a word of the prose counts as a name "
    "only beside `files`."
)

# Each check's contract (`RuleContract`). The version goes up when the
# check's predicate or built-in threshold changes; a request input it reads is not.
_CONTRACT: dict[str, RuleContract] = {
    "divergent_entities": RuleContract("contract_violation", 1),
    "divergent_status": RuleContract("contract_violation", 1),
    "orphan_vectors": RuleContract("contract_violation", 1),
    "unembedded": RuleContract(
        "contract_violation",
        1,
        exceptions=(
            "High-sensitivity rows are never embedded and are not checked; a row younger than "
            "embed_grace_seconds is the worker's normal lag and is not counted."
        ),
        uncertainty=(
            "With the embedding worker stopped or backlogged, every new row ages into this check."
        ),
    ),
    "conflicted_aging": RuleContract(
        "usage_heuristic",
        1,
        exceptions="A conflict younger than conflict_age_seconds is not counted.",
        uncertainty="The age threshold is a review expectation, not a stored contract.",
    ),
    # Its predicate is the repair's (`store.dedup.find_orphan_duplicates`): a change there
    # raises this version too.
    "orphan_duplicates": RuleContract("contract_violation", 2),
    "superseded_dangling": RuleContract("contract_violation", 1),
    "stale_valid_to": RuleContract("contract_violation", 1),
    "expired_live": RuleContract(
        "contract_violation",
        1,
        uncertainty=(
            "A row the retention sweep has not reached yet is counted until the sweep runs."
        ),
    ),
    "stale_verification": RuleContract("contract_violation", 1),
    "unsourced_low_confidence": RuleContract(
        "usage_heuristic",
        1,
        exceptions="Only active rows below confidence_floor are checked.",
        uncertainty=(
            "A low-confidence inference kept on purpose, with its reasoning in the text, "
            "matches too."
        ),
    ),
    "unanchored_time_cue": RuleContract(
        "usage_heuristic",
        1,
        exceptions=(
            "High-sensitivity rows and types other than semantic, episodic and preference are "
            "not checked."
        ),
        uncertainty="The cue list is a pattern match: 'in May' can name a person, not a date.",
    ),
    "unresolved_evidence": RuleContract(
        "usage_heuristic",
        1,
        exceptions="High-sensitivity rows are not checked.",
        uncertainty="A faithful paraphrase of the cited turns is still counted.",
    ),
    # Its predicate is the code-link store's (`stale_of_served`): a change there raises this
    # version too.
    "code_links_stale": RuleContract(
        "usage_heuristic",
        2,
        exceptions=(
            "Only repositories the caller may read, and links made from the current revision."
        ),
        uncertainty=(
            "A memory that still holds after its code changed is counted until someone checks it."
        ),
    ),
    # Its predicate is the planner's (`code_rename.plan`) and the names the link pass
    # reads as code (`anchor.code_spans`): a change to either raises this version.
    "code_rename_edits": RuleContract(
        "usage_heuristic",
        1,
        exceptions=(
            f"Only the {code_unlinked.SCANNED} memories whose `moved` link was last checked "
            "are read (of those under `keys` when given), only in repositories the caller may "
            "read, and no high-sensitivity memory. A link whose code also changed is "
            "`code_links_stale`'s."
        ),
        uncertainty=(
            "An edit is offered on the spelling and the index alone: whether the sentence "
            "still holds once the name is swapped is for whoever applies it to read, and "
            "the link worker applies it unread to a memory of the repository's code "
            "namespace that nobody holds. The words that mark a sentence as being about "
            "the name are English."
        ),
    ),
    # Its predicate is `event_refs.marks` and its cue list `event_refs.CUE_CLASSES`: a
    # change to either raises this version.
    "event_stale": RuleContract(
        "usage_heuristic",
        3,
        exceptions=(
            "Only repositories the caller may read; only references made from the memory as "
            "it is now; an issue closed as a duplicate is not counted."
        ),
        uncertainty=(
            "The cue list is fixed English and a citation in in-flight wording is counted; a "
            "memory written in another language is not."
        ),
    ),
    "ontology_warnings": RuleContract(
        "contract_violation",
        1,
        exceptions=(
            "Not run under `keys`: the vocabulary is the namespace's. Read from the "
            "vocabulary this server holds, which trails a register on another server by at "
            "most namespace_ontology_cardinality_ttl_s."
        ),
    ),
    "types_over_offer": RuleContract(
        "usage_heuristic",
        1,
        exceptions=(
            "Not run under `keys`: the vocabulary is the namespace's. Read from the "
            "vocabulary this server holds, which trails a register on another server by at "
            "most namespace_ontology_cardinality_ttl_s."
        ),
        uncertainty=(
            "An input is offered the types it names first, so a namespace whose inputs name "
            "the types they need gets them whatever the count."
        ),
    ),
    "code_unlinked_no_repository": RuleContract(
        "usage_heuristic",
        1,
        exceptions=_UNLINKED_READ,
        uncertainty="A memory about code no indexed repository holds needs no link.",
    ),
    "code_unlinked_file_not_indexed": RuleContract(
        "usage_heuristic",
        1,
        exceptions=_UNLINKED_READ,
        uncertainty=(
            "A file on a branch that has not merged is counted until it merges and the "
            "memory is written again."
        ),
    ),
    "code_unlinked_name_unresolved": RuleContract(
        "usage_heuristic",
        1,
        exceptions=_UNLINKED_READ,
        uncertainty="A name written like code that is not code (a product, a flag) is counted.",
    ),
    "code_unlinked_pending": RuleContract(
        "system_state",
        1,
        exceptions=_UNLINKED_READ,
        uncertainty=(
            "While the link pass backfills earlier writes, a memory it has not reached is "
            "counted here even when nothing of it will resolve. A write queued after the "
            "pass's position with an earlier write time (an insert in flight, a writer "
            "clock behind ClickHouse's) is counted under its cause until the next pass."
        ),
    ),
}


def _sample_rows(rows: list[dict[str, Any]], limit: int) -> tuple[int, list[dict[str, Any]]]:
    """Split the `count() OVER ()` column off the sample rows."""
    if not rows:
        return 0, []
    total = int(rows[0].get("total") or 0)
    out: list[dict[str, Any]] = []
    for r in rows[:limit]:
        clean = {k: v for k, v in r.items() if k != "total"}
        # Datetimes and arrays serialise as-is through Pydantic; UUID-ish
        # strings already came back as str. Keep the sample flat.
        out.append(clean)
    return total, out


async def _orphan_duplicates(
    ch: CHClient, sql: str, params: dict[str, Any], label: label_scope.LabelScope
) -> list[dict[str, Any]]:
    """`orphan_duplicates`'s rows: its statement with the ids of every ring bound at
    `/*in_ring*/`, in as many parameters as they take."""
    rings = await dedup.duplicate_rings(params["org"], label, ch=ch)
    in_ring, bound = ch_params.one_of("memory_id", rings, "rings")
    return await ch.query_all(sql.replace("/*in_ring*/", in_ring), params={**params, **bound})


# Read from the code links rather than with SQL of its own: the links decide what is
# stale and which repositories the caller may read.
_CODE_LINKS_STALE = (
    "warning",
    "A memory whose linked code changed after it was written, was renamed or removed "
    "without a clear successor, or is gone (search "
    "leaves out one whose code is all gone, unless the namespace's code_change_policy "
    "is `flag` or a person holds it). Check it against the code and memory.update it, "
    "memory.verify it when it still holds, or memory.delete it when it no longer holds. "
    "Only repositories you may read are counted, and only links made from the memory as "
    "it is now.",
)


async def _code_links_stale(params: dict[str, Any]) -> list[dict[str, Any]]:
    """`code_links_stale`'s rows, newest check first, in the shape the SQL checks give."""
    from server.memory.app.code_link_reads import stale_links

    links = await stale_links(
        params["org"], params["ns"], params["keys"] or None, limit=params["lim"]
    )
    return [
        {
            "total": a["total"],
            "memory_key": a["memory_key"],
            "memory_id": a["memory_id"],
            "symbol": a["qualified_name"],
            "path": a["path"],
            "state": a["state"],
            "since": a["changed_since"],
        }
        for a in links
    ]


# Planned by the code links rather than with SQL: the same links, and the index, decide
# which name may be swapped.
_CODE_RENAME_EDITS = (
    "info",
    "A memory whose linked code was renamed or moved and followed there: the link is at "
    "the new name or path and the memory's text still says the old one. Each sample "
    "carries either `edits` (replace `old` with `new` at `start`..`end` of the text, "
    "counted in Unicode code points; apply none unless that slice reads `old`) "
    "with the `content_sha256` they are of, or the `reason` no edit is offered; `totals` "
    "counts the memories by `edits` and by reason. The link worker applies the edits "
    "itself to a memory held in its repository's code namespace that nobody pinned, "
    "locked or verified, where the repository is indexed on one branch and the revised "
    "text is close to no other memory's, so a sample with `edits` is one it leaves or "
    "has not reached. The report writes nothing: to apply, read the edited sentence, "
    "then memory.update the key with the revised text and `if_match_sha256` set to the "
    "sample's `content_sha256`. Only repositories you may read are counted.",
)


class _RenameEdits:
    """`code_rename_edits`'s rows in the shape the SQL checks give, and their totals by
    outcome once they are read."""

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params
        self.totals: dict[str, int] = {}

    async def rows(self) -> list[dict[str, Any]]:
        from server.memory.app import code_renames

        params = self.params
        found = await code_renames.planned(params["org"], params["ns"], params["keys"] or None)
        counts = Counter(str(m.get("reason") or code_renames.OFFERED) for m in found)
        self.totals = dict(sorted(counts.items()))
        return [{"total": len(found), **m} for m in found[: params["lim"]]]


# Read from the event refs rather than with SQL of its own: the refs, the PR-history
# mirror and the caller's grants decide which memory is out of date.
_EVENT_STALE = (
    "warning",
    'A memory that calls a PR or issue unfinished ("until #4127 lands") whose item merged or '
    "closed after the memory was written. Ask its writer whether to update, delete or keep "
    "it (memory.verify after the event keeps it); never change someone else's memory on "
    "your own judgement. Only repositories you may read are counted, and only references "
    "made from the memory as it is now.",
)

# Read from the namespace's ontology snapshot rather than with SQL of its own: the warnings
# namespace.list_ontology serves on its terms.
_ONTOLOGY_WARNINGS = (
    "info",
    "A vocabulary term namespace.list_ontology serves with a warning: relation verbs whose "
    "spellings memory facts would store as one verb (relation_lemma_collision), entity "
    "types that share an alias (alias_ambiguous), or an entity type whose chain of parent "
    "types is cut (parent_type_chain_broken). Each sample's `text` says what to change "
    "with namespace.register_ontology; an admin of the namespace changes it.",
)


async def _ontology_warnings(params: dict[str, Any]) -> list[dict[str, Any]]:
    """`ontology_warnings`' rows, by kind and name, in the shape the SQL checks give."""
    snapshot = await namespace_ontology.load_snapshot(params["org"], params["ns"])
    found = [
        {"kind": kind, "name": name, "code": code, "text": text}
        for (kind, name), warned in sorted(term_warnings(snapshot).items())
        for code, text in warned
    ]
    return [{"total": len(found), **w} for w in found[: params["lim"]]]


# Read from the namespace's ontology snapshot, as `ontology_warnings` is: the section
# warning namespace.list_ontology serves.
_TYPES_OVER_OFFER = (
    "warning",
    f"The namespace accepts more entity types than extraction offers per input "
    f"({OFFERED_ONTOLOGY_NAMES}): an input is offered the types it names first, then their "
    "parent types, then the rest by name, so a type no input names may never be offered. "
    "An admin of the namespace retires the types it doesn't need, or adds aliases that "
    "inputs use, with namespace.register_ontology.",
)


async def _types_over_offer(params: dict[str, Any]) -> list[dict[str, Any]]:
    """`types_over_offer`'s one row while the namespace accepts more entity types than an
    input is offered, in the shape the SQL checks give."""
    snapshot = await namespace_ontology.load_snapshot(params["org"], params["ns"])
    return [
        {
            "total": 1,
            "types_accepted": len(snapshot.types.accepted),
            "offered_per_input": OFFERED_ONTOLOGY_NAMES,
            "text": text,
        }
        for code, text in section_warnings(snapshot, params["ns"])
        if code == "types_over_offer"
    ]


# The out-of-date memories `event_stale` counts.
_EVENT_STALE_COUNTED = 1000


async def _event_stale(params: dict[str, Any]) -> list[dict[str, Any]]:
    """`event_stale`'s rows, newest event first, in the shape the SQL checks give."""
    marked, _more = await event_ref_reads.marked_memories(
        params["org"], params["ns"], keys=params["keys"], limit=_EVENT_STALE_COUNTED
    )
    return [
        {"total": len(marked), **event_ref_reads.sample_of(m).model_dump(exclude={"phrase"})}
        for m in marked[: params["lim"]]
    ]


# A served memory that names code and holds no link, by cause: a read shows it exactly
# as one whose code is current. One read (`code_unlinked.unlinked`) answers the four.
_CODE_UNLINKED: dict[str, tuple[str, str]] = {
    # check: (the cause it counts, detail)
    "code_unlinked_no_repository": (
        code_unlinked.NO_REPOSITORY,
        "A memory that names code (a backticked or qualified name, a call, or `files`) "
        "and no repository Loom indexes that you may read: it is never linked, so no read "
        "says when its code changes. Write it with the repository's `repo:<id>` tag, as "
        "the coding plugins do, or in the repository's code namespace.",
    ),
    "code_unlinked_file_not_indexed": (
        code_unlinked.FILE_NOT_INDEXED,
        "A memory that lists `files` of an indexed repository and holds no link: none "
        "of them is a path on the indexed trunk (not merged yet, outside the index, or a "
        "bare filename two files share) and no name in it is one definition. Write it "
        "again with the repository-relative path once the file is on trunk.",
    ),
    "code_unlinked_name_unresolved": (
        code_unlinked.NAME_UNRESOLVED,
        "A memory that names code of an indexed repository, lists no `files` and holds "
        "no link: each name is defined nowhere on trunk or more than once. Qualify the "
        "name (`Class.method`, `ns::fn`) or add the file to `files`.",
    ),
    "code_unlinked_pending": (
        code_unlinked.PENDING,
        "A memory that names code and waits for its link; each sample says what it "
        "`waits_for`: `link_pass` (the memory_code_links worker has not read this write "
        "yet), `index` (its repository has no index yet, or a file it names does not "
        "parse) or `trunk` (a qualified name trunk does not define yet). Nothing to do: "
        "a `link_pass` count that stays means the worker is behind or off.",
    ),
}


def _code_unlinked(params: dict[str, Any]) -> Callable[[str], Awaitable[list[dict[str, Any]]]]:
    """The rows of one `code_unlinked_*` cause, in the shape the SQL checks give; the
    read behind them runs once, when the first cause is asked for."""
    read: asyncio.Future[dict[str, list[dict[str, str]]]] | None = None

    async def rows(cause: str) -> list[dict[str, Any]]:
        nonlocal read
        if read is None:
            read = asyncio.ensure_future(
                code_unlinked.unlinked(params["org"], params["ns"], params["keys"] or None)
            )
        found = (await read)[cause]
        return [{"total": len(found), **m} for m in found[: params["lim"]]]

    return rows


def meaning(check: str) -> str:
    """The detail sentence of a check; '' for a check this build does not know."""
    if check in _CHECKS:
        return _CHECKS[check][1]
    if check in _CODE_UNLINKED:
        return _CODE_UNLINKED[check][1]
    return {
        "code_links_stale": _CODE_LINKS_STALE[1],
        "code_rename_edits": _CODE_RENAME_EDITS[1],
        "event_stale": _EVENT_STALE[1],
        "ontology_warnings": _ONTOLOGY_WARNINGS[1],
        "types_over_offer": _TYPES_OVER_OFFER[1],
    }.get(check, "")


_KEYS_TOO_LONG = "keys is too long for one read; send fewer or shorter keys"


def _require_one_parameter(keys: list[str]) -> None:
    """Refuse `keys` that one bound parameter cannot carry. Every check but `event_stale`
    binds the list whole, and a check whose parameter is refused lands in `skipped` while
    the report still reads `healthy`."""
    # The rendering is never shorter than the characters it renders, so a list whose
    # characters alone pass the bound is refused unrendered: a list as long as a request
    # may be takes seconds to render.
    if sum(map(len, keys)) > ch_params.FIELD_BYTES:
        raise ValidationError(_KEYS_TOO_LONG, field="keys")
    # `fits` encodes the list to measure it, so a key UTF-8 cannot encode is refused first.
    if not ch_params.encodes(keys):
        raise ValidationError(
            "`keys` holds a lone surrogate (half of a UTF-16 pair), which UTF-8 cannot encode",
            field="keys",
        )
    # The keys travel as one bound parameter, which ClickHouse refuses past its field limit.
    if not ch_params.fits(keys):
        raise ValidationError(_KEYS_TOO_LONG, field="keys")


async def handle_namespace_validate(input: NamespaceValidateInput) -> NamespaceValidateOutput:
    _require_one_parameter(input.keys)
    rules = RuleLog()
    published = pg_validation.published_reads(
        input.org, [input.namespace], lambda reason: rules.skip(pg_validation.PROJECTION, reason)
    )
    async with published:
        return await _validate(input, rules)


async def _validate(input: NamespaceValidateInput, rules: RuleLog) -> NamespaceValidateOutput:
    # Taken before the reads, to the second as updated_at is: a cited row updated at or
    # after it may have been revised mid-report.
    checked_at = naive_utc_now_seconds()
    ch = get_client()
    params: dict[str, Any] = {
        "org": input.org,
        "ns": input.namespace,
        # LIMIT 0 would return no rows, and each check's total rides its sample rows: read
        # at least one and trim the samples to what was asked for.
        "lim": max(1, int(input.sample_limit)),
        "age": int(input.conflict_age_seconds),
        "grace": int(input.embed_grace_seconds),
        "floor": float(input.confidence_floor),
        "cue": _TIME_CUE_RE,
        "keys": [str(k) for k in input.keys],
    }

    findings: list[_NamespaceValidateFinding] = []

    async def run(
        name: str,
        severity: str,
        detail: str,
        query: Callable[[], Awaitable[list[dict[str, Any]]]],
        totals: Callable[[], dict[str, int]] = dict,
    ) -> None:
        try:
            rows = await query()
        except Exception as exc:  # noqa: BLE001 — advisory report; one failed check must not sink the rest
            log.warning("namespace.validate %s skipped: %s", name, exc)
            rules.skip(name, type(exc).__name__)
            return
        rules.ran(name)
        total, samples = _sample_rows(rows, input.sample_limit)
        rule = _CONTRACT[name]
        findings.append(
            _NamespaceValidateFinding(
                check=name,
                severity=severity,  # type: ignore[arg-type]
                count=total,
                samples=samples,
                detail=detail,
                kind=rule.kind,
                rule_version=rule.version,
                source_op="namespace.validate",
                sample_limit=int(input.sample_limit),
                samples_complete=total <= len(samples),
                exceptions=rule.exceptions,
                uncertainty=rule.uncertainty,
                totals=totals(),
            )
        )

    # The checks over the memory tables read what the request's label scope admits.
    label = await label_scope.scope(input.org, [input.namespace])
    # CH client is per-call; checks run sequentially like namespace.summary.
    for name, (severity, detail, sql) in _CHECKS.items():
        sql = label_scope.fill(sql, label, params)
        query = functools.partial(ch.query_all, sql, params=params)
        if name == "orphan_duplicates":
            query = functools.partial(_orphan_duplicates, ch, sql, params, label)
        await run(name, severity, detail, query)
    await run("code_links_stale", *_CODE_LINKS_STALE, functools.partial(_code_links_stale, params))
    # Named in `skipped`, not counted as zero, where no ref can mark: a report of nothing
    # found would read as nothing out of date. The rule does not apply there, so the report
    # stays complete; a failed read of the cause (RegistryUnread while the code registry
    # is unread) makes it incomplete. The cause reads the code registry outside `run`.
    try:
        cause = await event_ref_reads.event_stale_skip_cause(input.org, input.namespace)
    except Exception as exc:  # noqa: BLE001 — advisory report; one failed check must not sink the rest
        log.warning("namespace.validate event_stale skipped: %s", exc)
        rules.skip("event_stale", type(exc).__name__)
    else:
        if cause:
            rules.not_applicable("event_stale", cause)
        else:
            await run("event_stale", *_EVENT_STALE, functools.partial(_event_stale, params))
    renames = _RenameEdits(params)
    await run("code_rename_edits", *_CODE_RENAME_EDITS, renames.rows, lambda: renames.totals)
    unlinked = _code_unlinked(params)
    for name, (cause, detail) in _CODE_UNLINKED.items():
        await run(name, "info", detail, functools.partial(unlinked, cause))
    # A report scoped to a session's keys is about its memories: the vocabulary, which an
    # admin changes, is the whole-namespace report's. Named in `skipped` as `event_stale`
    # is where it does not apply, so the keyed report says it left the check out.
    if input.keys:
        rules.not_applicable("ontology_warnings", "keys_scoped")
        rules.not_applicable("types_over_offer", "keys_scoped")
    else:
        await run(
            "ontology_warnings", *_ONTOLOGY_WARNINGS, functools.partial(_ontology_warnings, params)
        )
        await run(
            "types_over_offer", *_TYPES_OVER_OFFER, functools.partial(_types_over_offer, params)
        )
    await attach_evidence(input.org, input.namespace, findings, rules, ch=ch)

    errors = sum(f.count for f in findings if f.severity == "error")
    warnings = sum(f.count for f in findings if f.severity == "warning")
    infos = sum(f.count for f in findings if f.severity == "info")
    healthy = errors == 0 and (not input.strict or warnings == 0)

    return NamespaceValidateOutput(
        org=input.org,
        namespace=input.namespace,
        healthy=healthy,
        errors=errors,
        warnings=warnings,
        infos=infos,
        findings=findings,
        skipped=rules.skipped,
        keys_scoped=len(input.keys),
        coverage=rules.coverage,
        checked_at=checked_at,
    )
