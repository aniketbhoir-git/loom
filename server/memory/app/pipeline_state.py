"""The state a memory.set_from_messages pipeline threads through its steps,
and the step types."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

from server.identity.domain.ontology_notes import Note

if TYPE_CHECKING:
    from server.identity.domain.ontology_layers import OntologySnapshot


@dataclass
class WorkflowState:
    """Shared state threaded through pipeline steps.

    Steps mutate fields in place. Fields populated upstream are
    available to downstream steps; fields a step doesn't need can
    be ignored.
    """

    # Identity + caller config (set by handler before pipeline runs)
    org: str = ""
    namespace: str = ""
    agent: str = ""
    user_id: str = "-"
    session_id: str = "-"
    run_id: str = "-"

    # Input
    messages: list[dict[str, Any]] = field(default_factory=list)
    last_messages: list[dict[str, Any]] = field(default_factory=list)
    observation_date: str | None = None
    extraction_instructions: str = ""
    # The operator's extraction policy for (org, namespace), read by the handler
    # (`extraction_policy.effective`), never from the request; "" when none is set.
    operator_policy: str = ""
    max_tokens: int = 4096
    extra_tags: list[str] = field(default_factory=list)
    # The downgrade the request declared for every extracted fact (`imported`); None
    # stores the class the fact's trace implies, `extracted`.
    source_class: str | None = None
    # Whether the extraction queue's worker replays the window (`extraction_queue.replay_row`):
    # it runs after the request that queued it, under no token and no request id.
    queued: bool = False
    # Per-call fallback for bi-temporal `valid_at`: the first stand-in start for a fact
    # the extractor gave no start, or one on a later day than its end, unless the fact
    # ended on or before it (`_stand_in_start`). None = no call default.
    valid_at: datetime | None = None

    # Populated by fetch_existing_memories step
    existing_memories: list[dict[str, str]] = field(default_factory=list)
    # Whether the capture declared that it counts user corrections (`count_user_corrections`).
    count_user_corrections: bool = False
    # Whether it is asked for them: declared, and every switch open (the fetch step
    # decides, `user_corrections.should_ask`). Only then are heads read, the corrections call
    # made and events written.
    ask_user_corrections: bool = False
    # The memory keys the session was served: the plugin's stash, then (fetch step) the run's
    # receipt keys too. Empty unless the capture counts user corrections.
    served_keys: list[str] = field(default_factory=list)
    # The heads of served keys the corrections call is shown. Never part of
    # existing_memories: the fact call and every step after it read none of them.
    served_heads: list[dict[str, str]] = field(default_factory=list)

    # Populated by fetch_namespace_categories step. Each entry:
    # {name, description, summary}. The extractor sees these so emitted
    # tags anchor to the registered taxonomy instead of inventing synonyms.
    namespace_categories: list[dict[str, str]] = field(default_factory=list)
    # The namespace's ontology, from which each extraction call is offered the entity types
    # and verbs its own messages name (`pipeline._offer_blocks`). None: unread, or a session
    # capture, whose prompt takes none.
    ontology: OntologySnapshot | None = None

    # Populated by llm_extract step
    extracted_facts: list[dict[str, Any]] = field(default_factory=list)
    # The user corrections the corrections call listed, unchecked; None when the capture
    # was not asked or the call went unanswered (the turns were not examined).
    user_corrections: list[dict[str, Any]] | None = None
    # Per-call override of the coverage sweep.
    coverage_sweep: bool | None = None
    # Per-call pin of the extractor's response cache
    # (None = the class policy, else off).
    llm_cache: bool | None = None
    # Whether assistant-turn learnings are on for this call: the deployment setting,
    # read once by the op, unless the request turned them off.
    agent_learnings: bool = False
    # The agent a filed rule is for (`agent_rules.request_rule_agent`):
    # a pinned token's signed agent, else the body's; '' files nothing.
    rule_agent: str = ""
    # Capture review, settled on the request path (`extract.handler`): every fact waits
    # for its writer's review (`proposed`).
    propose: bool = False
    # The latest offer of a review made in an earlier session (`expire_offered_before`):
    # before writing, the writer's waiting captures offered before it are expired as the
    # rule says (`capture_review.expire`), also when the batch is served.
    expire_before: datetime | None = None
    # Rules that wrote a new candidate or this session's support of one.
    learning_candidates: int = 0
    segments: int = 1
    # Facts written as time-bounded foresight.
    foresight: int = 0
    # Memories retired because the user asked to forget them.
    forgotten: int = 0
    forgotten_keys: list[str] = field(default_factory=list)
    # Keys left as they are, for only a person changes the memory they hold.
    skipped_protected: list[str] = field(default_factory=list)
    # Requests to forget read from the user's own sentences and resolved by
    # content (a window's latest MAX_FORGET_REQUESTS).
    forget_requests: int = 0
    # Rows written with `about:other` (read from the sentence's subject).
    about_other: int = 0
    # The user's facts read from the assistant's premises.
    premise_facts: int = 0
    # Which planner produced the segments: "whole" (one
    # segment) or "size" (fixed windows).
    segmenter: str = "whole"
    tokens_in: int = 0
    tokens_out: int = 0
    # Subset of tokens_in the provider served from its prompt cache:
    # the static extraction prompt, when a segment's call
    # found it already warm.
    cached_tokens_in: int = 0
    llm_provider: str = ""
    llm_model: str = ""
    # The extractor prompts' cache keys (one per segment, no
    # text) and the response cache's hit / miss counts over the extraction.
    extract_prompt_keys: list[str] = field(default_factory=list)
    llm_cache_hits: int = 0
    llm_cache_misses: int = 0

    # Populated by verify_durable step: (fact, memory_id) of each stored undecided
    # memory a user's decision adopts, one fact per memory.
    adopting: list[tuple[dict[str, Any], str]] = field(default_factory=list)

    # Populated by bulk_write step
    written: list[dict[str, Any]] = field(default_factory=list)
    # The ontology notes of the facts whose rows state them, each once, in the order first
    # noted: read before the write, kept once it stored the row.
    ontology_notes: dict[Note, None] = field(default_factory=dict)
    # Stored undecided memories revised into the decision a user turn made (adopted),
    # and (memory_key, memory_id, fact) of each, for its evidence links.
    adopted: int = 0
    adopted_links: list[tuple[str, str, dict[str, Any]]] = field(default_factory=list)
    # The facts not written: {memory_key, verdict} for each entry bulk_set refused and
    # each one skipped before it for a value its writer deleted.
    refused: list[dict[str, str]] = field(default_factory=list)
    # The keys among `written` that bulk_set stored as a proposal.
    proposed: list[str] = field(default_factory=list)

    # Pipeline metadata
    # Wall time per step (`step.<step_id>`) and, carried up from the bulk
    # write, per bulk_set phase (`bulk.<phase>`).
    stage_ms: dict[str, float] = field(default_factory=dict)
    skipped_dedup: int = 0
    skipped_recall_echo: int = 0
    skipped_activity: int = 0
    skipped_non_durable: int = 0
    skipped_unverified: int = 0
    skipped_session_echo: int = 0
    # Facts that repeat a private note of the session's person.
    dropped_private: int = 0
    # Text the session's own Loom tool calls carried.
    session_values: list[str] = field(default_factory=list)
    # The files the client found changed in the checkout when the session ended, each
    # with the time it was last written (ISO 8601) and the definitions the client named
    # in its changed lines; None when it reported none.
    changed_files: list[tuple[str, str, tuple[str, ...]]] | None = None
    # The files that are no test which a session capture's session changed
    # (`fix_records.activity_of` reads them); empty for any other capture.
    session_changes: tuple[str, ...] = ()
    errors: list[str] = field(default_factory=list)
    # Drop accounting (see memory/app/drops.py for the durable ledger):
    # fact objects the parser discarded, facts the judge graded WRONG, and
    # extracted keys that collided after sanitisation (disambiguated, not
    # dropped — but counted, since the caller's key is not what was asked).
    dropped_parse: int = 0
    dropped_judge_wrong: int = 0
    key_collisions: int = 0

    @property
    def declared(self) -> bool:
        """Whether the request declared a class for its facts (`imported` for an
        imported transcript)."""
        return self.source_class is not None

    def prompt_memories(self) -> list[dict[str, str]]:
        """The memories the corrections call is shown, in the order its indices name them:
        the nearest rows, then the served heads."""
        return [*self.existing_memories, *self.served_heads]


# A step is an async callable: (state, config) -> state (mutated in place)
StepCallable = Callable[
    [WorkflowState, dict[str, Any]],
    Awaitable[WorkflowState],
]


@dataclass
class PipelineStep:
    """One step in a workflow. `step_id` resolves to a callable via the
    registry; `config` is passed through to the step."""

    step_id: str
    config: dict[str, Any] = field(default_factory=dict)
