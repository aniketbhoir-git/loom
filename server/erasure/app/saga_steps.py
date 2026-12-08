"""The saga's steps: the ordered (step name, store function) tables of the
user and namespace sagas, the few steps with logic of their own (the code
index purge, the documents and their blobs), and the residue census that ends
every saga. `server.erasure.app.saga` runs them in order and checkpoints
each."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from server.auth.grant_claims import account_change, collections_change, group_change
from server.code.app.index import erasing
from server.code.app.index.retire import code_tables_keyed_by_namespace, refresh_code_views
from server.core import grant_cache
from server.core.ch import sequential_reads
from server.core.errors import caller_text
from server.core.naming import is_mirror_name
from server.core.principals import personal_name
from server.core.repo_base import _CHClient
from server.erasure.store import census as erasure_census
from server.erasure.store import refusals as refusal_steps
from server.erasure.store import steps_chunk_vectors as chunk_vector_steps
from server.erasure.store import steps_graph as graph_steps
from server.erasure.store import steps_ledgers as ledger_steps
from server.erasure.store import steps_memory as memory_steps
from server.erasure.store import steps_pg as pg_steps
from server.erasure.store import steps_principals as principal_steps
from server.erasure.store.mutations import current_saga, namespaces_of, purge_scope, recorded
from server.knowledge.app import mirrors as knowledge_mirrors
from server.knowledge.app import vector_index_state
from server.knowledge.app.sources import retire_sources_of
from server.knowledge.domain.vector_index import DROP_DONE, DROP_PENDING, RESET_ERASURE
from server.memory.app import run_feedback
from server.memory.app.code_links import queue_lease
from server.workers.registry import DEADLINE_CAP_SECONDS

log = logging.getLogger(__name__)

_NS = str | Sequence[str]


class ErasureResidueError(RuntimeError):
    """The post-erasure census found live rows in scope. Raised inside the
    verify step so the step is NOT recorded as completed: the recovery
    worker re-runs the incomplete steps and verifies again."""

    def __init__(self, per_table: dict[str, int]) -> None:
        self.per_table = per_table
        self.count = sum(per_table.values())
        residue = {t: n for t, n in per_table.items() if n}
        super().__init__(f"residue after erasure: {residue}")


class ErasureStepError(RuntimeError):
    """A saga step failed. Names the step and `caller_text` of the cause, which the
    ledger's `failure_reason` and the `erasure.failed` audit event carry to the
    requester. A backend's text (a statement, an address, a remote's response) stays
    in the log; a residue failure keeps its census counts, since they name what is left."""

    def __init__(self, step: str, cause: BaseException) -> None:
        self.step = step
        self.cause = cause
        detail = caller_text(cause)
        if isinstance(cause, ErasureResidueError) and (counts := str(cause).strip()):
            detail = f"{type(cause).__name__}: {counts}"
        super().__init__(f"{step}: {detail}")


async def _step_verify_residue(
    org: str, scope_type: str, scope_value: str | Sequence[str], holder: dict[str, Any]
) -> int:
    """Verified forgetting: count what is still live in scope across every
    substrate the read paths touch. Fills `holder` for the terminal
    checkpoint; zero is the only pass."""
    spellings = await census_spellings(org, scope_type, scope_value)
    per_table = await erasure_census.residue_census(
        org, scope_type, scope_value, spellings=spellings
    )
    if scope_type == "namespace":  # and the scope's objects left in the document bucket
        per_table[erasure_census.OBJECT_RESIDUE] = await erasure_census.object_residue(
            org, scope_value
        )
    holder["per_table"] = per_table
    holder["count"] = sum(per_table.values())
    holder["verified_at"] = datetime.now(UTC).replace(tzinfo=None)
    if holder["count"]:
        raise ErasureResidueError(per_table)
    return 0


async def _step_purge_code_index_by_ns(org: str, namespace: _NS) -> int:
    """A code namespace's repository index — every
    loom.code_* table keyed by (org, namespace) — leaves with the namespace, once no
    work begun before the erasure was recorded may still write it."""
    await erasing.refuse_while_in_use(org, namespaces_of(namespace), recorded())
    return await memory_steps.purge_code_index_by_namespace(
        org,
        namespace,
        code_tables=code_tables_keyed_by_namespace,
        refresh_views=refresh_code_views,
    )


# how long a code-link erasure waits for a linking pass to give up the queue lease: longer
# than the link worker's pass deadline (a test holds it so)
_LINK_PASS_WAIT_S = DEADLINE_CAP_SECONDS
_SOURCE_RETIRE_WAIT_S = 30.0  # not a setting: well inside a request and the recovery pass


async def census_spellings(org: str, scope_type: str, scope_value: object) -> list[str]:
    """The spellings a census of the scope counts misses under: the user's, for a user
    scope (`folded_spellings`), and none for any other."""
    if scope_type != "user_id":
        return []
    return await folded_spellings(org, str(scope_value))


async def folded_spellings(org: str, user_id: str) -> list[str]:
    """Every spelling the directory ties to the user (`aliases.spellings`, unverified
    ties included, as a revocation reaches), so a miss stored under any of them, folded
    when the tie stood differently, is found. A failed directory read raises: the step
    fails closed and the saga retries it."""
    from server.auth.aliases import spellings

    # Lower-cased, as MISS_ASKER compares them; spellings includes the user id.
    return sorted({s.lower() for s in await spellings(org, user_id)})


async def _step_delete_search_misses_by_user(org: str, user_id: str) -> int:
    """The user's misses, and first the gap builds of the namespaces they asked in, found
    through those misses: derived rows the next pass rebuilds without the user."""
    spellings = await folded_spellings(org, user_id)
    n = await ledger_steps.delete_knowledge_gaps_by_user(org, spellings)
    return n + await ledger_steps.delete_search_misses_by_user(org, spellings)


async def _step_delete_knowledge_reports_by_user(org: str, user_id: str) -> int:
    """The reports the user filed, and the user's name on the reports they took."""
    return await ledger_steps.delete_knowledge_reports_by_user(
        org, await folded_spellings(org, user_id)
    )


async def _step_delete_corrections_by_user(org: str, user_id: str) -> int:
    """The corrections that rest on the user, and the user's name on those they decided."""
    return await ledger_steps.delete_corrections_by_user(org, await folded_spellings(org, user_id))


async def _step_delete_read_receipts_by_user(org: str, user_id: str) -> int:
    """The receipts of the user's reads: as the end user, or as the token's subject under
    any spelling the directory ties to the user."""
    return await ledger_steps.delete_read_receipts_by_user(
        org, await folded_spellings(org, user_id)
    )


async def _step_delete_code_links_by_user(org: str, user_id: str) -> int:
    """The user's code links, erased under the link worker's queue lease, which every
    cursor write is under: no pass then publishes a cursor it read before the erasure."""
    async with queue_lease(wait_s=_LINK_PASS_WAIT_S):
        return await memory_steps.delete_code_links_by_user(org, user_id)


async def _step_delete_code_links_by_ns(org: str, namespace: _NS) -> int:
    """The namespace's code links, as `_step_delete_code_links_by_user`."""
    async with queue_lease(wait_s=_LINK_PASS_WAIT_S):
        return await memory_steps.delete_code_links_by_namespace(org, namespace)


async def _step_tombstone_documents_by_ns(org: str, namespace: _NS) -> int:
    """Erase the namespace's uploaded originals, then supersede its
    whole-document rows (a purge deletes them). The originals go first, while
    the rows their erasure is stamped on still exist. One step owns both, so
    the census rows for loom.documents and loom.document_blobs re-open it."""
    await _step_erase_blobs_by_ns(org, namespace)
    await memory_steps.delete_ingestions_by_namespace(org, namespace)
    return await memory_steps.tombstone_documents_by_namespace(org, namespace)


async def _step_delete_usage_events_by_ns(org: str, namespace: _NS) -> int:
    """The namespace's usage events, under its credit-retraction claim, which a
    retraction holds until its compensation can no longer land: none lands after this."""
    saga, _ = current_saga()
    async with run_feedback.retractions_held(org, namespaces_of(namespace), saga=saga):
        return await ledger_steps.delete_usage_events_by_namespace(org, namespace)


async def _step_scrub_usage_labels_by_user(org: str, user_id: str) -> int:
    """The usage labels the user posted, under every spelling of their principal, in the
    namespaces that held one when read, each under its credit-retraction claim as for a
    namespace. A label posted in another namespace after the read is left alone: the
    census counts the user's labels across the org, so the saga runs the step again, and
    the rerun claims that namespace."""
    spellings = await folded_spellings(org, user_id)
    namespaces = await ledger_steps.usage_label_namespaces(org, spellings)
    if not namespaces:
        return 0
    saga, _ = current_saga()
    async with run_feedback.retractions_held(org, namespaces, saga=saga):
        return await ledger_steps.scrub_usage_labels_by_user(org, spellings, namespaces)


async def _step_scrub_stewardship_by_user(org: str, user_id: str) -> int:
    """The user as a steward and as the principal that assigned or reviewed, under every
    spelling the directory ties to them. The items stay, unassigned."""
    return await ledger_steps.scrub_stewardship_by_user(org, await folded_spellings(org, user_id))


async def _step_delete_reminder_tasks_by_user(org: str, user_id: str) -> int:
    """The reminder tasks whose brief names the user, under every spelling the directory
    ties to them."""
    return await ledger_steps.delete_reminder_tasks_by_user(
        org, await folded_spellings(org, user_id)
    )


async def _step_revoke_grants_by_user(org: str, user_id: str) -> int:
    """Every grant naming the user as a principal, `user:<user_id>`, revoked
    (which moves the watermark) and then deleted; then the user's id off the
    grants they gave others and the invitations they made. Returns the grants revoked."""
    from server.identity.app.grants import forget_granter, revoke_subject
    from server.identity.app.invites import forget_maker
    from server.memory.app.provenance import writer_actor

    principal = "user:" + user_id
    revoked = await revoke_subject(org, principal, actor=writer_actor("-"))
    await forget_granter(org, principal)
    await forget_maker(org, principal)
    await principal_steps.delete_grant_rows_of_user(org, user_id)
    return revoked


async def _step_remove_from_groups_by_user(org: str, user_id: str) -> int:
    """Each group under the claim a SCIM change of it holds, so a PATCH that
    read the group first cannot put the user back."""
    removed = 0
    groups = await principal_steps.groups_of_user(org, user_id)
    if not groups:
        return 0
    async with grant_cache.announced(org, kind=grant_cache.GROUPS):
        for group_id in groups:
            async with group_change(org, group_id):
                removed += await principal_steps.remove_from_group(org, group_id, user_id)
    return removed


async def _step_retire_personal_collection_by_user(org: str, user_id: str) -> int:
    """Under its directory row's claim, which `namespace.delete` holds too."""
    from server.auth.authz import identity_write

    async with account_change(org, personal_name(org, "user:" + user_id)):
        with identity_write():
            return await principal_steps.retire_personal_collection_by_user(org, user_id)


async def _step_retire_knowledge_sources_by_ns(org: str, namespace: _NS) -> int:
    """First of all, so no source writes back what the later steps erase."""
    return await retire_sources_of(org, namespaces_of(namespace), wait_s=_SOURCE_RETIRE_WAIT_S)


async def _mirrors_of(
    org: str, namespace: _NS, *, live_only: bool = False, ch: _CHClient | None = None
) -> dict[str, str]:
    """The named namespaces' mirrors (`knowledge_mirrors.mirrors_of`), read from every
    replica's writes; a mirror has none of its own."""
    if not (named := [ns for ns in namespaces_of(namespace) if not is_mirror_name(ns)]):
        return {}
    with sequential_reads():
        return await knowledge_mirrors.mirrors_of(org, named, live_only=live_only, ch=ch)


@asynccontextmanager
async def erased_scope(
    org: str, scope_type: str, scope_value: _NS, *, ch: _CHClient | None = None
) -> AsyncIterator[_NS]:
    """The scope a namespace step erases and a census counts: when it holds a mirror,
    every named namespace and every mirror they have had, as a purge."""
    names = namespaces_of(scope_value) if scope_type == "namespace" else []
    mirrors = list(await _mirrors_of(org, names, ch=ch))
    if not mirrors and not any(is_mirror_name(ns) for ns in names):
        yield scope_value
        return
    with purge_scope(True):
        # A scope that names one of its own mirrors lists it once.
        yield list(dict.fromkeys([*names, *mirrors]))


async def _step_forget_mirrors_by_ns(org: str, namespace: _NS) -> int:
    """After every Loom step that erases a mirror's rows, before the backends and the
    census: writes the named namespaces' live mirrors `deleted`, so the name registered
    again gets a new one; a scope of only mirrors forgets none."""
    found = await _mirrors_of(org, namespace, live_only=True)
    await knowledge_mirrors.forget_mirrors(org, found)
    return len(found)


async def _step_forget_collection_owner_by_user(org: str, user_id: str) -> int:
    """Under each directory row's claim, then the tree's, so neither a
    `namespace.delete` nor a move that lands meanwhile writes back what it read."""
    from server.auth.authz import identity_write

    async with AsyncExitStack() as held:
        for namespace in await principal_steps.collections_created_by(org, user_id):
            await held.enter_async_context(account_change(org, namespace))
        await held.enter_async_context(collections_change(org))
        # The tree cache holds parents; the person memo also reads these owners.
        with identity_write():
            return await principal_steps.forget_collection_owner_by_user(org, user_id)


async def _step_tombstone_documents_by_user(org: str, user_id: str) -> int:
    """The user's originals first, as `_step_tombstone_documents_by_ns`, then
    the documents they wrote."""
    await memory_steps.erase_blobs_by_user(org, user_id)
    await memory_steps.delete_ingestions_by_user(org, user_id)
    return await memory_steps.tombstone_documents_by_user(org, user_id)


async def _step_erase_blobs_by_ns(org: str, namespace: _NS) -> int:
    """Delete the uploaded originals of the namespace(s), stamp
    `blob_erased_at` on their documents, then delete the record of who
    uploaded them. Returns the originals deleted."""
    n = await memory_steps.delete_document_blobs_by_namespace(org, namespace)
    await memory_steps.stamp_blobs_erased(org, namespace)
    await memory_steps.delete_blob_uploads_by_namespace(org, namespace)
    return n


_INDEX_RESET_ACTOR = "process:erasure"
_Sleep = Callable[[float], Awaitable[None]]


async def _wait_out_fill(org: str, namespaces: Sequence[str], sleep: _Sleep) -> None:
    """Wait until no fill statement of these namespaces' index builds can still commit:
    one that read a chunk before `chunks.supersede` ended would write its vector back
    after the drop. Nothing, unless a build filled inside the statement's time limit."""
    wait_s = await vector_index_state.fill_wait_seconds(org, namespaces)
    if wait_s > 0:
        await sleep(wait_s)


async def _step_drop_chunk_vectors_by_user(
    org: str, user_id: str, *, sleep: _Sleep = asyncio.sleep
) -> int:
    """The whole index of every namespace that holds a vector of the user, asked to be
    built again before the drop and after it. The first request stops the build's
    fill and marks the drop as to come; the second makes a build that overlapped the
    drop one no search may use. A saga that stopped between the two finds its
    namespaces by the first request when it resumes."""
    namespaces = sorted(
        {
            *await chunk_vector_steps.namespaces_of_user(org, user_id),
            *await vector_index_state.pending_drops(org),
        }
    )
    if not namespaces:
        return 0
    await vector_index_state.request_reset(
        org, namespaces, RESET_ERASURE, actor=_INDEX_RESET_ACTOR, drop=DROP_PENDING
    )
    await _wait_out_fill(org, namespaces, sleep)
    dropped = await chunk_vector_steps.drop_partitions_by_namespace(org, namespaces)
    await vector_index_state.request_reset(
        org, namespaces, RESET_ERASURE, actor=_INDEX_RESET_ACTOR, drop=DROP_DONE
    )
    return dropped


async def _step_drop_chunk_vectors_by_ns(
    org: str, namespace: _NS, *, sleep: _Sleep = asyncio.sleep
) -> int:
    """The namespace's whole index, after the same wait, then its index state: no
    method row is left to say the erased namespace has an index."""
    await _wait_out_fill(org, namespaces_of(namespace), sleep)
    dropped = await chunk_vector_steps.drop_partitions_by_namespace(org, namespace)
    await ledger_steps.delete_chunk_vector_state_by_namespace(org, namespace)
    return dropped


async def drop_chunk_vectors_without_index(org: str, namespace: str) -> int:
    """The index rows of a namespace that has no index: what a write left that put its
    rows in after the step above, or under a method that was turned off since. No
    search reads them and no build fills them, so there is no wait, and no reset
    unless the caller finds the method turned on once the drop is done."""
    return await chunk_vector_steps.drop_partitions_by_namespace(org, namespace)


UserStep = tuple[str, Callable[[str, str], Awaitable[int]]]
NamespaceStep = tuple[str, Callable[[str, _NS], Awaitable[int]]]


async def _step_forget_copy_by_ns(org: str, namespace: _NS) -> int:
    """The namespace's rows out of a `loom authority migrate` pre-copy, if one exists."""
    from server.core import authority_copy

    if (copy := await authority_copy.deployment()) is None:
        return 0
    return await authority_copy.forget(
        copy, org, [namespace] if isinstance(namespace, str) else namespace
    )


async def _step_forget_copy_by_user(org: str, user_id: str) -> int:
    """The user's namespaces out of a `loom authority migrate` pre-copy, if one exists."""
    from server.core import authority_copy

    if (copy := await authority_copy.deployment()) is None:
        return 0
    return await authority_copy.forget_user(copy, org, user_id)


# The steps that run after the memory steps; each deletes or tombstones its own tables.
_LATE_STEPS_NS: tuple[NamespaceStep, ...] = (
    ("conversations.tombstone", ledger_steps.tombstone_conversations_by_namespace),
    ("context_blobs.tombstone", ledger_steps.tombstone_context_blobs_by_namespace),
    ("session_briefs.delete", ledger_steps.delete_session_briefs_by_namespace),
    ("memory_exposures.delete", ledger_steps.delete_memory_exposures_by_namespace),
    ("read_receipts.delete", ledger_steps.delete_read_receipts_by_namespace),
    ("memory_usage_events.delete", _step_delete_usage_events_by_ns),
    ("search_trace_log.delete", ledger_steps.delete_search_trace_log_by_namespace),
    ("code_search_trace.delete", ledger_steps.delete_code_search_trace_by_namespace),
    ("search_misses.delete", ledger_steps.delete_search_misses_by_namespace),
    ("knowledge_gaps.delete", ledger_steps.delete_knowledge_gaps_by_namespace),
    ("knowledge_reports.delete", ledger_steps.delete_knowledge_reports_by_namespace),
    ("corrections.delete", ledger_steps.delete_corrections_by_namespace),
    ("events.delete", ledger_steps.delete_events_by_namespace),
    ("memory_drops.delete", ledger_steps.delete_memory_drops_by_namespace),
    ("delete_version_checks.delete", ledger_steps.delete_delete_version_checks_by_namespace),
    ("memory_webhook_outbox.delete", ledger_steps.delete_memory_webhook_outbox_by_namespace),
    ("learnings_queue.delete", ledger_steps.delete_learnings_queue_by_namespace),
    ("namespace_guides.delete", ledger_steps.delete_namespace_guides_by_namespace),
    ("stewardship.delete", ledger_steps.delete_stewardship_by_namespace),
    ("skills.delete", ledger_steps.delete_skills_by_namespace),
    ("knowledge_suites.delete", ledger_steps.delete_knowledge_suites_by_namespace),
    ("tasks.delete", ledger_steps.delete_tasks_by_namespace),
    ("agent_runs.delete", ledger_steps.delete_agent_runs_by_namespace),
    ("curation.tombstone", ledger_steps.tombstone_curation_by_namespace),
    ("consolidation_runs.delete", ledger_steps.delete_consolidation_runs_by_namespace),
    ("projection_failures.delete", ledger_steps.delete_projection_failures_by_namespace),
    ("idempotency.delete", ledger_steps.delete_idempotency_by_namespace),
    ("instance_transfers.drop", ledger_steps.drop_instance_transfers),
    ("code_index.purge", _step_purge_code_index_by_ns),
)
_LATE_STEPS_USER: tuple[UserStep, ...] = (
    ("tasks.delete", ledger_steps.delete_task_events_by_user),
    ("conversations.tombstone", ledger_steps.tombstone_conversations_by_user),
    ("context_blobs.tombstone", ledger_steps.tombstone_context_blobs_by_user),
    ("session_briefs.delete", ledger_steps.delete_session_briefs_by_user),
    ("memory_exposures.delete", ledger_steps.delete_memory_exposures_by_user),
    ("read_receipts.delete", _step_delete_read_receipts_by_user),
    ("code_search_trace.delete", ledger_steps.delete_code_search_trace_by_user),
    ("search_misses.delete", _step_delete_search_misses_by_user),
    ("knowledge_reports.delete", _step_delete_knowledge_reports_by_user),
    ("corrections.delete", _step_delete_corrections_by_user),
    ("events.delete", ledger_steps.delete_events_by_user),
    ("delete_version_checks.delete", ledger_steps.delete_delete_version_checks_by_user),
    ("memory_webhook_outbox.delete", ledger_steps.delete_memory_webhook_outbox_by_user),
    ("agent_runs.delete", ledger_steps.delete_agent_runs_by_user),
    ("learnings_queue.delete", ledger_steps.delete_learnings_queue_by_user),
    ("consolidation_runs.delete", ledger_steps.delete_consolidation_runs_by_user),
    ("projection_failures.delete", ledger_steps.delete_projection_failures_by_user),
    # Org-wide, not by the stamped subject: a replay a service account stored
    # while acting for the user carries the user's text under the account's
    # subject. A cache, so deleting more costs only misses.
    ("idempotency.delete", ledger_steps.delete_idempotency_by_user),
    # Org-wide: a stored bundle holds the user's rows among the org's others.
    ("instance_transfers.drop", ledger_steps.drop_instance_transfers),
)


# Steps a ClickHouse-authority saga never runs.
PG_ONLY_STEPS = frozenset({"pg_memory.delete", "pg_knowledge.delete"})


def authority_steps[StepT: tuple[str, Any]](steps: tuple[StepT, ...]) -> list[StepT]:
    """The steps a saga runs: the Postgres authority's step only under that authority."""
    from server.core import pg

    return [s for s in steps if pg.enabled() or s[0] not in PG_ONLY_STEPS]


# The loom-side steps of a user erasure over (org, user_id), in saga order.
# The step names are stored in the ledger's `steps_completed`: renaming one
# makes a resumed saga run it again.
USER_STEPS: tuple[UserStep, ...] = (
    ("memory.refusals", refusal_steps.capture_user),
    # First: the authority's copy, then the wait for its publishers, so every
    # ClickHouse copy the steps below look for has landed.
    ("pg_memory.delete", pg_steps.delete_pg_memory_by_user),
    ("pg_knowledge.delete", pg_steps.delete_pg_knowledge_by_user),
    ("memory.tombstone", memory_steps.tombstone_memory_by_user),
    ("memory_embeddings.tombstone", memory_steps.tombstone_embeddings_by_user),
    # The summaries built from the user's memories, under another identity: retired
    # with the user's rows, before the steps that remove what was derived from either.
    ("consolidated.tombstone", graph_steps.tombstone_consolidated_dependents_by_user),
    ("code_links.delete", _step_delete_code_links_by_user),
    ("working_memory.tombstone", memory_steps.tombstone_working_memory_by_user),
    # The search rows first: they are found through the shared rows, which a purge deletes.
    ("shared_embeddings.tombstone", memory_steps.tombstone_shared_embeddings_by_user),
    ("shared.tombstone", memory_steps.tombstone_shared_by_user),
    ("agent_events.scrub", memory_steps.scrub_events_by_user),
    ("memory_usage_events.scrub", _step_scrub_usage_labels_by_user),
    ("derived_facts.delete", memory_steps.delete_derived_facts_by_user),
    ("memory_reinforcement.delete", memory_steps.delete_memory_reinforcement_by_user),
    ("raw_evidence.delete", memory_steps.delete_raw_evidence_by_user),
    ("memory_chunks.tombstone", memory_steps.tombstone_memory_chunks_by_user),
    ("source_links.tombstone", graph_steps.tombstone_source_links_by_user),
    ("entity_vectors.delete", graph_steps.delete_entity_vectors_by_user),
    # With the links, the triples, edges and community rows only this user's memories (or
    # summaries of them) carried, read from the links first.
    ("graph_links.delete", graph_steps.delete_graph_links_by_user),
    # The answer text that quoted the user's memories or a summary of them: the
    # exact-prompt cache, the precedents and code.ask's answer cache, by the keys each
    # row was shown. After the summaries' tombstone, so no new answer can quote one.
    ("llm_response_cache.delete", graph_steps.delete_llm_response_cache_by_user),
    ("ask_precedents.delete", graph_steps.delete_ask_precedents_by_user),
    ("code_answers.delete", graph_steps.delete_code_answers_by_user),
    # After the cache steps, which read a summary's history.
    ("memory_versions.delete", memory_steps.delete_memory_versions_by_user),
    ("summaries.tombstone", graph_steps.tombstone_summaries_by_user),
    ("records.tombstone", graph_steps.tombstone_records_by_user),
    ("session_outcomes.delete", memory_steps.delete_session_outcomes_by_user),
    # Last of the steps that find rows by the user's memory keys: a purge deletes
    # the memory rows here, not in `memory.tombstone`, so those steps can read them.
    ("memory.retire", graph_steps.retire_memory_by_user),
    # The knowledge the user wrote, in any namespace of the org; chunks first, as for a
    # namespace.
    ("chunks.supersede", memory_steps.supersede_chunks_by_user),
    # The index table's partitions of every namespace that holds a row of the user,
    # after the chunks they are copies of.
    ("chunk_vectors.drop", _step_drop_chunk_vectors_by_user),
    ("documents.tombstone", _step_tombstone_documents_by_user),
    # The user as a principal (`user:<user_id>`): what a grant, a group or the
    # tree still says about them.
    ("grants.revoke", _step_revoke_grants_by_user),
    # An assignment made after the step can name the user again: the census counts that
    # row, and a resumed saga runs the step again.
    ("stewardship.scrub", _step_scrub_stewardship_by_user),
    # The reminder tasks whose brief names the user. A transition a person makes after
    # the step can write a row version that still holds the brief: the census counts it,
    # and a resumed saga runs the step again.
    ("tasks.reminder_delete", _step_delete_reminder_tasks_by_user),
    ("groups.remove_member", _step_remove_from_groups_by_user),
    ("personal.retire", _step_retire_personal_collection_by_user),
    ("collections.forget_owner", _step_forget_collection_owner_by_user),
    # Last of the counted steps, after the scrub: a refresh of the table that
    # read the ledger before the scrub landed has most likely finished by now.
    # That is a bound in time, not an order: one still running could write the
    # row back, and the user's later calls write a new one.
    ("subject_last_seen.delete", memory_steps.delete_last_seen_by_user),
    *_LATE_STEPS_USER,
    # After every step that removes memory content: the pre-copy's next pass copies the
    # user's namespaces again from what they left.
    ("authority_copy.forget", _step_forget_copy_by_user),
)

# The loom-side steps of a namespace erasure over (org, namespace or list), in
# saga order. Names as for USER_STEPS.
NAMESPACE_STEPS: tuple[NamespaceStep, ...] = (
    ("memory.refusals", refusal_steps.capture_namespace),
    ("knowledge_sources.retire", _step_retire_knowledge_sources_by_ns),
    ("knowledge_source_push.delete", ledger_steps.delete_source_push_by_namespace),
    ("pg_memory.delete", pg_steps.delete_pg_memory_by_namespace),
    ("pg_knowledge.delete", pg_steps.delete_pg_knowledge_by_namespace),
    ("query_history_sources.delete", ledger_steps.delete_query_history_by_namespace),
    ("memory.tombstone", memory_steps.tombstone_memory_by_namespace),
    ("memory_embeddings.tombstone", memory_steps.tombstone_embeddings_by_namespace),
    ("shared.tombstone", memory_steps.tombstone_shared_by_namespace),
    ("memory_versions.delete", memory_steps.delete_memory_versions_by_namespace),
    ("code_links.delete", _step_delete_code_links_by_ns),
    ("working_memory.tombstone", memory_steps.tombstone_working_memory_by_namespace),
    (
        "entity_canonical_map.tombstone",
        memory_steps.tombstone_entity_canonical_map_by_namespace,
    ),
    ("derived_facts.delete", memory_steps.delete_derived_facts_by_namespace),
    ("memory_reinforcement.delete", memory_steps.delete_memory_reinforcement_by_namespace),
    ("raw_evidence.delete", memory_steps.delete_raw_evidence_by_namespace),
    ("memory_chunks.tombstone", memory_steps.tombstone_memory_chunks_by_namespace),
    ("source_links.tombstone", graph_steps.tombstone_source_links_by_namespace),
    ("graph_links.delete", graph_steps.delete_graph_links_by_namespace),
    ("entity_graph.delete", graph_steps.delete_entity_graph_by_namespace),
    ("entity_vectors.delete", graph_steps.delete_entity_vectors_by_namespace),
    ("summaries.tombstone", graph_steps.tombstone_summaries_by_namespace),
    ("records.tombstone", graph_steps.tombstone_records_by_namespace),
    ("entity_communities.delete", graph_steps.delete_entity_communities_by_namespace),
    ("ask_precedents.delete", graph_steps.delete_ask_precedents_by_namespace),
    ("llm_response_cache.delete", graph_steps.delete_llm_response_cache_by_namespace),
    ("code_answers.delete", graph_steps.delete_code_answers_by_namespace),
    ("procedure_runs.delete", memory_steps.delete_procedure_runs_by_namespace),
    ("query_nodes.delete", memory_steps.delete_query_nodes_by_namespace),
    ("session_outcomes.delete", memory_steps.delete_session_outcomes_by_namespace),
    ("term_aggregates.delete", memory_steps.delete_term_aggregates_by_namespace),
    # The chunk supersede hides the RAG-projected text; documents.tombstone then
    # deletes the original blob bytes and tombstones the whole-document rows.
    ("chunks.supersede", memory_steps.supersede_chunks_by_namespace),
    ("chunk_vectors.drop", _step_drop_chunk_vectors_by_ns),
    ("documents.tombstone", _step_tombstone_documents_by_ns),
    *_LATE_STEPS_NS,
    # After every step that removes memory content: the pre-copy's next pass copies the
    # namespace again from what they left.
    ("authority_copy.forget", _step_forget_copy_by_ns),
    ("knowledge_source_listings.delete", ledger_steps.delete_source_listings_by_namespace),
    ("knowledge_group_members.delete", ledger_steps.delete_group_members_by_namespace),
    ("knowledge_mirrors.forget", _step_forget_mirrors_by_ns),
    # Last: a rule saved while the saga ran is deleted by it.
    ("copy_rules.delete", ledger_steps.delete_copy_rules_by_namespace),
)
