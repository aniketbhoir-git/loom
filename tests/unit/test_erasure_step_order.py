"""The erasure sagas' step order and what each step issues, pinned.

Each saga runs end to end against a recording ClickHouse stub that reports
one live row for every count, so every step reaches its mutation. The trace
is the ordered step names with the statements each one submitted, reduced to
(kind, table): `UPDATE` / `DELETE` / `DROP PARTITION` for an `ALTER TABLE`,
`LIGHTWEIGHT` for a `DELETE FROM`. A refactor of how the steps are declared or submitted must
leave the trace unchanged; a change to the trace is a change to what erasure
does. Step names are stored in the ledger's `steps_completed`, so a rename is
a resume break too. CH-free.
"""

from __future__ import annotations

from typing import Any

import pytest

from server.erasure.store import census as erasure_census
from tests.unit.erasure_saga_stub import ns_list as _ns_list
from tests.unit.erasure_saga_stub import saga_runner


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch) -> Any:
    return saga_runner(monkeypatch)


U, D, L = "UPDATE", "DELETE", "LIGHTWEIGHT"
# the index table's partitions: a drop in every mode, never a row delete. A user
# erasure writes a reset request before the drop and after it; a namespace erasure
# deletes the namespace's index state after the drop, lightweight under a purge too.
_DROP = ("DROP PARTITION", "loom.chunk_vectors")
_CHUNK_VECTORS_USER = ("chunk_vectors.drop", (("OTHER", "INSERT"), _DROP, ("OTHER", "INSERT")))
_CHUNK_VECTORS_NS = ("chunk_vectors.drop", (_DROP, (L, "loom.chunk_vector_state")))
USER_BACKENDS = ["langfuse.delete_user", "clickstack.delete_user"]
NS_BACKENDS = [
    "langfuse.delete_namespace",
    "clickstack.delete_namespace",
]
# The stub backends (nothing configured under the unit defaults) and the
# census (patched clean) issue no statements.
_SILENT: tuple[tuple[str, str], ...] = ()

# under the link worker's queue lease: taken first, released last
_CODE_LINKS = (
    ("OTHER", "INSERT"),
    (D, "loom.memory_code_links"),
    (D, "loom.memory_code_link_queue"),
    (D, "loom._migration_lock"),
)

# The stub answers one namespace that holds sources: its lease taken and released (every
# erased namespace's lease and the turn lease are only read, which writes nothing).
_SOURCES_RETIRE = ("knowledge_sources.retire", (("OTHER", "INSERT"), (D, "loom._migration_lock")))


def _usage_events(
    step: str, write: tuple[str, str], namespaces: int = 1
) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Under each namespace's credit-retraction claim, every one taken first and released
    last; a user step's namespaces are the stub's one row."""
    takes = (("OTHER", "INSERT"),) * namespaces
    return (step, (*takes, write, *((D, "loom._migration_lock"),) * namespaces))


def _push_delete(namespaces: int) -> tuple[str, tuple[tuple[str, str], ...]]:
    return (
        "knowledge_source_push.delete",
        (("OTHER", "INSERT"), (D, "loom.knowledge_source_push"), (D, "loom._migration_lock"))
        * namespaces,
    )


USER_TRACE: list[tuple[str, tuple[tuple[str, str], ...]]] = [
    ("memory.refusals", _SILENT),
    ("memory.tombstone", ((U, "loom.memory"),)),
    ("memory_embeddings.tombstone", ((U, "loom.memory_embeddings"),)),
    (
        "consolidated.tombstone",
        ((U, "loom.memory_embeddings"), (U, "loom.memory"), (D, "loom.memory_code_links")),
    ),
    ("code_links.delete", _CODE_LINKS),
    ("working_memory.tombstone", ((U, "loom.working_memory"),)),
    ("shared_embeddings.tombstone", ((U, "loom.memory_embeddings"),)),
    ("shared.tombstone", ((U, "loom.shared"),)),
    ("agent_events.scrub", ((U, "loom.agent_events"), (U, "loom.agent_events_private"))),
    _usage_events("memory_usage_events.scrub", (U, "loom.memory_usage_events")),
    ("derived_facts.delete", ((D, "loom.derived_facts"),)),
    ("memory_reinforcement.delete", ((D, "loom.memory_reinforcement"),)),
    ("raw_evidence.delete", ((D, "loom.memory_evidence"), (D, "loom.memory_extraction_queue"))),
    ("memory_chunks.tombstone", ((U, "loom.memory_chunks"), (U, "loom.memory_chunks"))),
    (
        "source_links.tombstone",
        ((U, "loom.memory_belief_sources"), (U, "loom.memory_chunk_sources")),
    ),
    ("entity_vectors.delete", ((L, "loom.entity_vectors"), (L, "loom.entity_vectors"))),
    (
        "graph_links.delete",
        (
            # first the graph rows and communities its links alone hold
            (D, "loom.entity_triples"),
            (D, "loom.entity_edges"),
            (D, "loom.entity_communities"),
            # the user's row links, then the summaries'
            (D, "loom.entity_triple_rows"),
            (D, "loom.entity_triple_rows"),
            (D, "loom.entity_edge_rows"),
            (D, "loom.entity_edge_rows"),
            (D, "loom.entity_triple_memories"),
            (D, "loom.entity_edge_memories"),
        ),
    ),
    ("llm_response_cache.delete", ((D, "loom.llm_response_cache"),)),
    ("ask_precedents.delete", ((D, "loom.memory_ask_precedents"),)),
    ("code_answers.delete", ((L, "loom.code_answers"),)),
    ("memory_versions.delete", ((D, "loom.memory_versions"), (D, "loom.memory_versions"))),
    ("summaries.tombstone", ((U, "loom.session_summaries"), (U, "loom.entity_summaries"))),
    (
        "records.tombstone",
        (
            (U, "loom.memory_record_fields"),
            (U, "loom.memory_record_conflicts"),
            (U, "loom.memory_records"),
            (D, "loom.memory_record_versions"),
        ),
    ),
    ("session_outcomes.delete", ((D, "loom.session_outcomes_by_user"),)),
    (
        "memory.retire",
        (
            (U, "loom.memory_embeddings"),
            (U, "loom.memory"),
            (D, "loom.memory_code_links"),
            # a shared copy promoted since
            (U, "loom.memory_embeddings"),
            (U, "loom.shared"),
            (U, "loom.memory"),
            (D, "loom.llm_response_cache"),
            (D, "loom.memory_ask_precedents"),
            (L, "loom.code_answers"),
        ),
    ),
    ("chunks.supersede", ((U, "loom.chunks"),)),
    _CHUNK_VECTORS_USER,
    (
        "documents.tombstone",
        (
            (D, "loom.document_blobs"),
            (U, "loom.documents"),
            (D, "loom.blob_uploads"),
            ("OTHER", "INSERT"),  # the user's cancels on another writer's open job, kept
            (D, "loom.knowledge_uploads"),
            (D, "loom.knowledge_ingestions"),
            (D, "loom.knowledge_ingest_cancels"),
            (D, "loom.datasets"),
            (D, "loom.dataset_rows"),
            (U, "loom.documents"),
        ),
    ),
    ("grants.revoke", ((D, "loom.namespace_grants"),)),  # revoked rows of the user, deleted
    ("stewardship.scrub", ((U, "loom.stewardship_events"),)),
    (
        "tasks.reminder_delete",
        (("OTHER", "INSERT"), (D, "loom.tasks"), (D, "loom._migration_lock")),
    ),
    ("groups.remove_member", (("OTHER", "INSERT"),)),
    ("personal.retire", (("OTHER", "INSERT"),)),
    ("collections.forget_owner", (("OTHER", "INSERT"), ("OTHER", "INSERT"))),
    ("subject_last_seen.delete", ((D, "loom.subject_last_seen"),)),
    ("tasks.delete", (("OTHER", "INSERT"), (D, "loom.task_events"), (D, "loom._migration_lock"))),
    (
        "conversations.tombstone",
        (
            (U, "loom.conversations"),
            (U, "loom.conversation_threads"),
            (U, "loom.conversation_embeddings"),
        ),
    ),
    ("context_blobs.tombstone", ((U, "loom.context_blobs"),)),
    ("session_briefs.delete", ((D, "loom.session_briefs"), (D, "loom.session_brief_revisions"))),
    ("memory_exposures.delete", ((D, "loom.memory_exposures"),)),
    ("read_receipts.delete", ((L, "loom.read_receipts"),)),
    ("code_search_trace.delete", ((D, "loom.code_search_trace"),)),
    ("search_misses.delete", ((D, "loom.knowledge_gaps"), (D, "loom.search_misses"))),
    (
        "knowledge_reports.delete",
        (
            ("OTHER", "INSERT"),  # the reports' write fence
            (D, "loom.knowledge_reports"),
            (U, "loom.knowledge_reports"),
            (D, "loom._migration_lock"),
        ),
    ),
    (
        "corrections.delete",
        (
            ("OTHER", "INSERT"),  # the corrections' write fence
            (D, "loom.corrections"),
            (U, "loom.corrections"),
            (D, "loom._migration_lock"),
        ),
    ),
    ("events.delete", ((D, "loom.events"),)),
    ("delete_version_checks.delete", ((D, "loom.delete_version_checks"),)),
    ("memory_webhook_outbox.delete", ((D, "loom.memory_webhook_outbox"),)),
    ("agent_runs.delete", ((D, "loom.agent_run_claims"), (D, "loom.agent_runs"))),
    # The fake finds no candidate left without a supporter: only the user's rows go.
    ("learnings_queue.delete", ((D, "loom.learnings_supporters"),)),
    ("consolidation_runs.delete", ((D, "loom.consolidation_runs"),)),
    ("projection_failures.delete", ((D, "loom.memory_projection_failures"),)),
    ("idempotency.delete", ((D, "loom.idempotency"), (L, "loom.embedding_cache"))),
    (
        "instance_transfers.drop",
        (
            (L, "loom.instance_transfer_parts"),
            ("OTHER", "INSERT"),  # each transfer's deleted version
            (L, "loom.instance_transfers"),  # its older versions
            (D, "loom.instance_transfer_orgs"),
        ),
    ),
    ("authority_copy.forget", ()),
]

NS_TRACE: list[tuple[str, tuple[tuple[str, str], ...]]] = [
    ("memory.tombstone", ((U, "loom.memory"),)),
    ("memory_embeddings.tombstone", ((U, "loom.memory_embeddings"),)),
    ("shared.tombstone", ((U, "loom.shared"),)),
    ("memory_versions.delete", ((D, "loom.memory_versions"),)),
    ("code_links.delete", _CODE_LINKS),
    ("working_memory.tombstone", ((U, "loom.working_memory"),)),
    ("entity_canonical_map.tombstone", ((U, "loom.entity_canonical_map"),)),
    ("derived_facts.delete", ((D, "loom.derived_facts"),)),
    ("memory_reinforcement.delete", ((D, "loom.memory_reinforcement"),)),
    ("raw_evidence.delete", ((D, "loom.memory_evidence"), (D, "loom.memory_extraction_queue"))),
    ("memory_chunks.tombstone", ((U, "loom.memory_chunks"),)),
    (
        "source_links.tombstone",
        ((U, "loom.memory_belief_sources"), (U, "loom.memory_chunk_sources")),
    ),
    (
        "graph_links.delete",
        (
            (D, "loom.entity_triple_memories"),
            (D, "loom.entity_edge_memories"),
            (D, "loom.entity_triple_rows"),
            (D, "loom.entity_edge_rows"),
        ),
    ),
    (
        "entity_graph.delete",
        (
            (D, "loom.entity_edges"),
            (D, "loom.entity_triples"),
            (D, "loom.entity_degree"),
        ),
    ),
    ("entity_vectors.delete", ((L, "loom.entity_vectors"),)),
    ("summaries.tombstone", ((U, "loom.session_summaries"), (U, "loom.entity_summaries"))),
    (
        "records.tombstone",
        (
            (U, "loom.memory_records"),
            (U, "loom.memory_record_fields"),
            (U, "loom.memory_record_conflicts"),
            (D, "loom.memory_record_versions"),
        ),
    ),
    ("entity_communities.delete", ((D, "loom.entity_communities"),)),
    ("ask_precedents.delete", ((D, "loom.memory_ask_precedents"),)),
    ("llm_response_cache.delete", ((D, "loom.llm_response_cache"),)),
    ("code_answers.delete", ((L, "loom.code_answers"),)),
    ("procedure_runs.delete", ((D, "loom.procedure_runs"),)),
    ("query_nodes.delete", ((D, "loom.query_nodes"),)),
    (
        "session_outcomes.delete",
        ((D, "loom.session_outcomes_by_user"),),
    ),
    (
        "term_aggregates.delete",
        ((D, "loom.memory_term_freq"), (D, "loom.memory_doc_stats"), (D, "loom.chunk_term_freq")),
    ),
    ("chunks.supersede", ((U, "loom.chunks"),)),
    _CHUNK_VECTORS_NS,
    (
        "documents.tombstone",
        (
            (D, "loom.document_blobs"),
            (U, "loom.documents"),
            (D, "loom.blob_uploads"),
            (D, "loom.knowledge_uploads"),
            (D, "loom.knowledge_ingestions"),
            (D, "loom.knowledge_ingest_cancels"),
            (D, "loom.datasets"),
            (D, "loom.dataset_rows"),
            (U, "loom.documents"),
        ),
    ),
    (
        "conversations.tombstone",
        (
            (U, "loom.conversations"),
            (U, "loom.conversation_threads"),
            (U, "loom.conversation_embeddings"),
        ),
    ),
    ("context_blobs.tombstone", ((U, "loom.context_blobs"),)),
    ("session_briefs.delete", ((D, "loom.session_briefs"), (D, "loom.session_brief_revisions"))),
    ("memory_exposures.delete", ((D, "loom.memory_exposures"),)),
    ("read_receipts.delete", ((L, "loom.read_receipts"),)),
    _usage_events("memory_usage_events.delete", (D, "loom.memory_usage_events")),
    ("search_trace_log.delete", ((D, "loom.search_trace_log"),)),
    ("code_search_trace.delete", ((D, "loom.code_search_trace"), (D, "loom.code_search_outcome"))),
    ("search_misses.delete", ((D, "loom.search_misses"),)),
    ("knowledge_gaps.delete", ((D, "loom.knowledge_gaps"),)),
    (
        "knowledge_reports.delete",
        (("OTHER", "INSERT"), (D, "loom.knowledge_reports"), (D, "loom._migration_lock")),
    ),
    (
        "corrections.delete",
        (("OTHER", "INSERT"), (D, "loom.corrections"), (D, "loom._migration_lock")),
    ),
    ("events.delete", ((D, "loom.events"),)),
    ("memory_drops.delete", ((D, "loom.memory_drops"),)),
    ("delete_version_checks.delete", ((D, "loom.delete_version_checks"),)),
    ("memory_webhook_outbox.delete", ((D, "loom.memory_webhook_outbox"),)),
    (
        "learnings_queue.delete",
        (
            ("OTHER", "INSERT"),
            (D, "loom.learnings_supporters"),
            (D, "loom.learnings_queue"),
            (D, "loom._migration_lock"),
        ),
    ),
    ("namespace_guides.delete", ((D, "loom.namespace_guides"),)),
    ("stewardship.delete", ((D, "loom.stewardship_events"),)),
    ("skills.delete", ((D, "loom.skills"),)),
    (
        "knowledge_suites.delete",
        (
            (D, "loom.knowledge_suites"),
            (D, "loom.knowledge_suite_results"),
            (D, "loom.knowledge_suite_drafts"),
        ),
    ),
    (
        "tasks.delete",
        (
            ("OTHER", "INSERT"),
            (D, "loom.tasks"),
            (D, "loom.task_events"),
            (D, "loom._migration_lock"),
        ),
    ),
    ("agent_runs.delete", ((D, "loom.agent_run_claims"), (D, "loom.agent_runs"))),
    (
        "curation.tombstone",
        ((U, "loom.operator_edges"), (U, "loom.conflict_allowlist"), (U, "loom.memory_categories")),
    ),
    ("consolidation_runs.delete", ((D, "loom.consolidation_runs"),)),
    ("projection_failures.delete", ((D, "loom.memory_projection_failures"),)),
    ("idempotency.delete", ((D, "loom.idempotency"), (L, "loom.embedding_cache"))),
    (
        "instance_transfers.drop",
        (
            (L, "loom.instance_transfer_parts"),
            ("OTHER", "INSERT"),  # each transfer's deleted version
            (L, "loom.instance_transfers"),  # its older versions
            (D, "loom.instance_transfer_orgs"),
        ),
    ),
    ("code_index.purge", ()),
    ("authority_copy.forget", ()),
    ("knowledge_source_listings.delete", ((D, "loom.knowledge_source_listings"),)),
    ("knowledge_group_members.delete", ((D, "loom.knowledge_group_members"),)),
    ("knowledge_mirrors.forget", ()),
    ("copy_rules.delete", ((D, "loom.memory_copy_rules"),)),
]

NS_PURGE_TRACE: list[tuple[str, tuple[tuple[str, str], ...]]] = [
    ("memory.tombstone", ((D, "loom.memory"),)),
    ("memory_embeddings.tombstone", ((L, "loom.memory_embeddings"),)),
    ("shared.tombstone", ((D, "loom.shared"),)),
    ("memory_versions.delete", ((D, "loom.memory_versions"),)),
    ("code_links.delete", _CODE_LINKS),
    ("working_memory.tombstone", ((D, "loom.working_memory"),)),
    ("entity_canonical_map.tombstone", ((D, "loom.entity_canonical_map"),)),
    ("derived_facts.delete", ((D, "loom.derived_facts"),)),
    ("memory_reinforcement.delete", ((D, "loom.memory_reinforcement"),)),
    ("raw_evidence.delete", ((L, "loom.memory_evidence"), (D, "loom.memory_extraction_queue"))),
    ("memory_chunks.tombstone", ((L, "loom.memory_chunks"),)),
    (
        "source_links.tombstone",
        ((D, "loom.memory_belief_sources"), (D, "loom.memory_chunk_sources")),
    ),
    (
        "graph_links.delete",
        (
            (D, "loom.entity_triple_memories"),
            (D, "loom.entity_edge_memories"),
            (D, "loom.entity_triple_rows"),
            (D, "loom.entity_edge_rows"),
        ),
    ),
    (
        "entity_graph.delete",
        (
            (D, "loom.entity_edges"),
            (D, "loom.entity_triples"),
            (D, "loom.entity_degree"),
        ),
    ),
    ("entity_vectors.delete", ((L, "loom.entity_vectors"),)),
    ("summaries.tombstone", ((L, "loom.session_summaries"), (D, "loom.entity_summaries"))),
    (
        "records.tombstone",
        (
            (D, "loom.memory_records"),
            (D, "loom.memory_record_fields"),
            (D, "loom.memory_record_conflicts"),
            (D, "loom.memory_record_versions"),
        ),
    ),
    ("entity_communities.delete", ((D, "loom.entity_communities"),)),
    ("ask_precedents.delete", ((D, "loom.memory_ask_precedents"),)),
    ("llm_response_cache.delete", ((D, "loom.llm_response_cache"),)),
    ("code_answers.delete", ((L, "loom.code_answers"),)),
    ("procedure_runs.delete", ((D, "loom.procedure_runs"),)),
    ("query_nodes.delete", ((D, "loom.query_nodes"),)),
    (
        "session_outcomes.delete",
        ((D, "loom.session_outcomes_by_user"),),
    ),
    (
        "term_aggregates.delete",
        ((D, "loom.memory_term_freq"), (D, "loom.memory_doc_stats"), (D, "loom.chunk_term_freq")),
    ),
    ("chunks.supersede", ((L, "loom.chunks"),)),
    _CHUNK_VECTORS_NS,
    (
        "documents.tombstone",
        (
            (D, "loom.document_blobs"),
            (U, "loom.documents"),
            (D, "loom.blob_uploads"),
            (D, "loom.knowledge_uploads"),
            (D, "loom.knowledge_ingestions"),
            (D, "loom.knowledge_ingest_cancels"),
            (D, "loom.datasets"),
            (D, "loom.dataset_rows"),
            (D, "loom.documents"),
        ),
    ),
    (
        "conversations.tombstone",
        (
            (D, "loom.conversations"),
            (D, "loom.conversation_threads"),
            (L, "loom.conversation_embeddings"),
        ),
    ),
    ("context_blobs.tombstone", ((D, "loom.context_blobs"),)),
    ("session_briefs.delete", ((D, "loom.session_briefs"), (D, "loom.session_brief_revisions"))),
    ("memory_exposures.delete", ((D, "loom.memory_exposures"),)),
    ("read_receipts.delete", ((L, "loom.read_receipts"),)),
    _usage_events("memory_usage_events.delete", (D, "loom.memory_usage_events")),
    ("search_trace_log.delete", ((D, "loom.search_trace_log"),)),
    ("code_search_trace.delete", ((D, "loom.code_search_trace"), (D, "loom.code_search_outcome"))),
    ("search_misses.delete", ((D, "loom.search_misses"),)),
    ("knowledge_gaps.delete", ((D, "loom.knowledge_gaps"),)),
    (
        "knowledge_reports.delete",
        (("OTHER", "INSERT"), (D, "loom.knowledge_reports"), (D, "loom._migration_lock")),
    ),
    (
        "corrections.delete",
        (("OTHER", "INSERT"), (D, "loom.corrections"), (D, "loom._migration_lock")),
    ),
    ("events.delete", ((D, "loom.events"),)),
    ("memory_drops.delete", ((D, "loom.memory_drops"),)),
    ("delete_version_checks.delete", ((D, "loom.delete_version_checks"),)),
    ("memory_webhook_outbox.delete", ((D, "loom.memory_webhook_outbox"),)),
    (
        "learnings_queue.delete",
        (
            ("OTHER", "INSERT"),
            (D, "loom.learnings_supporters"),
            (D, "loom.learnings_queue"),
            (D, "loom._migration_lock"),
        ),
    ),
    ("namespace_guides.delete", ((D, "loom.namespace_guides"),)),
    ("stewardship.delete", ((D, "loom.stewardship_events"),)),
    ("skills.delete", ((D, "loom.skills"),)),
    (
        "knowledge_suites.delete",
        (
            (D, "loom.knowledge_suites"),
            (D, "loom.knowledge_suite_results"),
            (D, "loom.knowledge_suite_drafts"),
        ),
    ),
    (
        "tasks.delete",
        (
            ("OTHER", "INSERT"),
            (D, "loom.tasks"),
            (D, "loom.task_events"),
            (D, "loom._migration_lock"),
        ),
    ),
    ("agent_runs.delete", ((D, "loom.agent_run_claims"), (D, "loom.agent_runs"))),
    (
        "curation.tombstone",
        ((D, "loom.operator_edges"), (D, "loom.conflict_allowlist"), (D, "loom.memory_categories")),
    ),
    ("consolidation_runs.delete", ((D, "loom.consolidation_runs"),)),
    ("projection_failures.delete", ((D, "loom.memory_projection_failures"),)),
    ("idempotency.delete", ((D, "loom.idempotency"), (L, "loom.embedding_cache"))),
    (
        "instance_transfers.drop",
        (
            (L, "loom.instance_transfer_parts"),
            ("OTHER", "INSERT"),  # each transfer's deleted version
            (L, "loom.instance_transfers"),  # its older versions
            (D, "loom.instance_transfer_orgs"),
        ),
    ),
    ("code_index.purge", ()),
    ("authority_copy.forget", ()),
    ("knowledge_source_listings.delete", ((D, "loom.knowledge_source_listings"),)),
    ("knowledge_group_members.delete", ((D, "loom.knowledge_group_members"),)),
    ("knowledge_mirrors.forget", ()),
    ("copy_rules.delete", ((D, "loom.memory_copy_rules"),)),
]


# A user purge: the memory rows the later steps read the user's keys from are stamped
# first and deleted, with the summaries built from them, in `memory.retire`.
USER_PURGE_TRACE: list[tuple[str, tuple[tuple[str, str], ...]]] = [
    ("memory.refusals", _SILENT),
    ("memory.tombstone", ((U, "loom.memory"),)),
    ("memory_embeddings.tombstone", ((L, "loom.memory_embeddings"),)),
    (
        "consolidated.tombstone",
        (
            (L, "loom.memory_embeddings"),
            (U, "loom.memory"),
            (D, "loom.memory_code_links"),
        ),
    ),
    ("code_links.delete", _CODE_LINKS),
    ("working_memory.tombstone", ((D, "loom.working_memory"),)),
    ("shared_embeddings.tombstone", ((L, "loom.memory_embeddings"),)),
    ("shared.tombstone", ((D, "loom.shared"),)),
    ("agent_events.scrub", ((U, "loom.agent_events"), (U, "loom.agent_events_private"))),
    _usage_events("memory_usage_events.scrub", (U, "loom.memory_usage_events")),
    ("derived_facts.delete", ((D, "loom.derived_facts"),)),
    ("memory_reinforcement.delete", ((D, "loom.memory_reinforcement"),)),
    (
        "raw_evidence.delete",
        (
            (L, "loom.memory_evidence"),
            (D, "loom.memory_extraction_queue"),
        ),
    ),
    ("memory_chunks.tombstone", ((L, "loom.memory_chunks"), (L, "loom.memory_chunks"))),
    (
        "source_links.tombstone",
        (
            (D, "loom.memory_belief_sources"),
            (D, "loom.memory_chunk_sources"),
        ),
    ),
    ("entity_vectors.delete", ((L, "loom.entity_vectors"), (L, "loom.entity_vectors"))),
    (
        "graph_links.delete",
        (
            # first the graph rows and communities its links alone hold
            (D, "loom.entity_triples"),
            (D, "loom.entity_edges"),
            (D, "loom.entity_communities"),
            # the user's row links, then the summaries'
            (D, "loom.entity_triple_rows"),
            (D, "loom.entity_triple_rows"),
            (D, "loom.entity_edge_rows"),
            (D, "loom.entity_edge_rows"),
            (D, "loom.entity_triple_memories"),
            (D, "loom.entity_edge_memories"),
        ),
    ),
    ("llm_response_cache.delete", ((D, "loom.llm_response_cache"),)),
    ("ask_precedents.delete", ((D, "loom.memory_ask_precedents"),)),
    ("code_answers.delete", ((L, "loom.code_answers"),)),
    ("memory_versions.delete", ((D, "loom.memory_versions"), (D, "loom.memory_versions"))),
    (
        "summaries.tombstone",
        (
            (L, "loom.session_summaries"),
            (D, "loom.entity_summaries"),
        ),
    ),
    (
        "records.tombstone",
        (
            (D, "loom.memory_record_fields"),
            (D, "loom.memory_record_conflicts"),
            (D, "loom.memory_records"),
            (D, "loom.memory_record_versions"),
        ),
    ),
    ("session_outcomes.delete", ((D, "loom.session_outcomes_by_user"),)),
    (
        "memory.retire",
        (
            # the user's late rows stamped, the summaries retired, the answers that quoted
            # either, what a summary written since fed, then the rows
            (U, "loom.memory"),
            (L, "loom.memory_embeddings"),
            (U, "loom.memory"),
            (D, "loom.memory_code_links"),
            (D, "loom.llm_response_cache"),
            (D, "loom.memory_ask_precedents"),
            (L, "loom.code_answers"),
            (L, "loom.memory_embeddings"),
            (D, "loom.shared"),
            (L, "loom.memory_chunks"),
            (L, "loom.memory_chunks"),
            (L, "loom.entity_vectors"),
            (L, "loom.entity_vectors"),
            (D, "loom.entity_triples"),
            (D, "loom.entity_edges"),
            (D, "loom.entity_communities"),
            (D, "loom.entity_triple_rows"),
            (D, "loom.entity_triple_rows"),
            (D, "loom.entity_edge_rows"),
            (D, "loom.entity_edge_rows"),
            (D, "loom.entity_triple_memories"),
            (D, "loom.entity_edge_memories"),
            (D, "loom.memory_versions"),
            (D, "loom.memory_versions"),
            (D, "loom.memory"),
            (D, "loom.memory"),
        ),
    ),
    ("chunks.supersede", ((L, "loom.chunks"),)),
    _CHUNK_VECTORS_USER,
    (
        "documents.tombstone",
        (
            (D, "loom.document_blobs"),
            (U, "loom.documents"),
            (D, "loom.blob_uploads"),
            ("OTHER", "INSERT"),
            (D, "loom.knowledge_uploads"),
            (D, "loom.knowledge_ingestions"),
            (D, "loom.knowledge_ingest_cancels"),
            (D, "loom.datasets"),
            (D, "loom.dataset_rows"),
            (U, "loom.documents"),
            (D, "loom.documents"),
        ),
    ),
    ("grants.revoke", ((D, "loom.namespace_grants"),)),
    ("stewardship.scrub", ((U, "loom.stewardship_events"),)),
    (
        "tasks.reminder_delete",
        (("OTHER", "INSERT"), (D, "loom.tasks"), (D, "loom._migration_lock")),
    ),
    ("groups.remove_member", (("OTHER", "INSERT"),)),
    ("personal.retire", (("OTHER", "INSERT"),)),
    (
        "collections.forget_owner",
        (
            ("OTHER", "INSERT"),
            ("OTHER", "INSERT"),
        ),
    ),
    ("subject_last_seen.delete", ((D, "loom.subject_last_seen"),)),
    ("tasks.delete", (("OTHER", "INSERT"), (D, "loom.task_events"), (D, "loom._migration_lock"))),
    (
        "conversations.tombstone",
        (
            (D, "loom.conversations"),
            (D, "loom.conversation_threads"),
            (L, "loom.conversation_embeddings"),
        ),
    ),
    ("context_blobs.tombstone", ((D, "loom.context_blobs"),)),
    (
        "session_briefs.delete",
        (
            (D, "loom.session_briefs"),
            (D, "loom.session_brief_revisions"),
        ),
    ),
    ("memory_exposures.delete", ((D, "loom.memory_exposures"),)),
    ("read_receipts.delete", ((L, "loom.read_receipts"),)),
    ("code_search_trace.delete", ((D, "loom.code_search_trace"),)),
    ("search_misses.delete", ((D, "loom.knowledge_gaps"), (D, "loom.search_misses"))),
    (
        "knowledge_reports.delete",
        (
            ("OTHER", "INSERT"),  # the reports' write fence
            (D, "loom.knowledge_reports"),
            (U, "loom.knowledge_reports"),
            (D, "loom._migration_lock"),
        ),
    ),
    (
        "corrections.delete",
        (
            ("OTHER", "INSERT"),  # the corrections' write fence
            (D, "loom.corrections"),
            (U, "loom.corrections"),
            (D, "loom._migration_lock"),
        ),
    ),
    ("events.delete", ((D, "loom.events"),)),
    ("delete_version_checks.delete", ((D, "loom.delete_version_checks"),)),
    ("memory_webhook_outbox.delete", ((D, "loom.memory_webhook_outbox"),)),
    (
        "agent_runs.delete",
        (
            (D, "loom.agent_run_claims"),
            (D, "loom.agent_runs"),
        ),
    ),
    ("learnings_queue.delete", ((D, "loom.learnings_supporters"),)),
    ("consolidation_runs.delete", ((D, "loom.consolidation_runs"),)),
    ("projection_failures.delete", ((D, "loom.memory_projection_failures"),)),
    (
        "idempotency.delete",
        (
            (D, "loom.idempotency"),
            (L, "loom.embedding_cache"),
        ),
    ),
    (
        "instance_transfers.drop",
        (
            (L, "loom.instance_transfer_parts"),
            ("OTHER", "INSERT"),  # each transfer's deleted version
            (L, "loom.instance_transfers"),  # its older versions
            (D, "loom.instance_transfer_orgs"),
        ),
    ),
    ("authority_copy.forget", ()),
]


def _with_tail(
    trace: list[tuple[str, tuple[tuple[str, str], ...]]], backends: list[str]
) -> list[tuple[str, tuple[tuple[str, str], ...]]]:
    return trace + [(b, _SILENT) for b in backends] + [("verify.residue", _SILENT)]


def _claims(
    trace: list[tuple[str, tuple[tuple[str, str], ...]]], namespaces: int
) -> list[tuple[str, tuple[tuple[str, str], ...]]]:
    """`trace` with the usage events' delete under one claim per erased namespace."""
    step = "memory_usage_events.delete"
    usage = _usage_events(step, (D, "loom.memory_usage_events"), namespaces)
    return [usage if name == step else (name, w) for name, w in trace]


async def test_user_saga_trace(run: Any) -> None:
    assert await run("user_id", "alice") == _with_tail(USER_TRACE, USER_BACKENDS)


async def test_user_purge_saga_trace(run: Any) -> None:
    got = await run("user_id", "alice", purge=True)
    assert got == _with_tail(USER_PURGE_TRACE, USER_BACKENDS)


@pytest.mark.parametrize(
    ("scope_type", "scope_value", "backends"),
    [
        ("namespace", "a", NS_BACKENDS),
        ("namespace_list", _ns_list(purge=False, external=True), NS_BACKENDS),
        ("namespace_list", _ns_list(purge=False, external=False), []),
    ],
)
async def test_namespace_saga_trace(
    run: Any, scope_type: str, scope_value: str, backends: list[str]
) -> None:
    want = [
        ("memory.refusals", _SILENT),
        _SOURCES_RETIRE,
        _push_delete(1 if scope_type == "namespace" else 2),
        (
            "query_history_sources.delete",
            (
                ("OTHER", "INSERT"),
                (D, "loom.query_history_sources"),
                (D, "loom._migration_lock"),
            ),
        ),
        *_with_tail(_claims(NS_TRACE, 1 if scope_type == "namespace" else 2), backends),
    ]
    assert await run(scope_type, scope_value) == want


@pytest.mark.parametrize("external", [True, False])
async def test_namespace_purge_saga_trace(run: Any, external: bool) -> None:
    """Under purge every tombstone becomes a delete: the wide tables by a
    lightweight DELETE, the narrow ones by an ALTER DELETE. Same steps."""
    got = await run("namespace_list", _ns_list(purge=True, external=external))
    assert got == [
        ("memory.refusals", _SILENT),
        _SOURCES_RETIRE,
        _push_delete(2),
        (
            "query_history_sources.delete",
            (
                ("OTHER", "INSERT"),
                (D, "loom.query_history_sources"),
                (D, "loom._migration_lock"),
            ),
        ),
        *_with_tail(_claims(NS_PURGE_TRACE, 2), NS_BACKENDS if external else []),
    ]


@pytest.mark.parametrize(("scope_type", "scope_value"), [("user_id", "alice"), ("namespace", "a")])
async def test_every_census_owner_step_runs(run: Any, scope_type: str, scope_value: str) -> None:
    """A table the census counts is erased by a step the saga actually runs."""
    names = {name for name, _ in await run(scope_type, scope_value)}
    owners = set(erasure_census.step_owners(scope_type))
    assert owners <= names, sorted(owners - names)


async def test_unconfigured_backends_are_noted_as_stubs(run: Any) -> None:
    await run("namespace", "a")
    notes = {s.step: s.notes for s in run.last["out"].steps}
    assert {b: notes[b] for b in NS_BACKENDS} == dict.fromkeys(NS_BACKENDS, "stub: not configured")
    assert notes["memory.tombstone"] == ""


def test_a_code_link_erasure_waits_longer_than_a_linking_pass_runs() -> None:
    from server.erasure.app import saga_steps
    from server.workers.registry import _WORKERS, _spec_for

    (row,) = [w for w in _WORKERS if w.name == "memory_code_links"]
    assert _spec_for(row).deadline_seconds() < saga_steps._LINK_PASS_WAIT_S
