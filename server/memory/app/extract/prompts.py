"""The first pass's prompts: the system prompt (a coding session's own, or the
full or compact examples with their flag-gated blocks), the user prompt that
layers the date, existing memories, prior turns and the current messages, and the
namespace's entity-types block, in the system prompt or at the user prompt's end.
"""

from __future__ import annotations

from collections.abc import Sequence

from server.identity.domain.ontology_offer import Offer, OfferedType
from server.memory.app.extract.turns import _format_messages
from server.memory.domain.extraction_prompts import (
    _AGENT_LEARNINGS_PROMPT_BLOCK,
    _CODING_SESSION_FIX_PROMPT,
    _CODING_SESSION_RETRY_ADDENDUM,
    _CODING_SESSION_SYSTEM_PROMPT,
    _EXTRACTION_SYSTEM_PROMPT,
    _RETRY_PROMPT_ADDENDUM,
    _STRUCTURED_ANSWER_PROMPT_BLOCK,
    compact_extraction_prompt,
)
from server.settings import settings


def _use_compact_prompt(messages: list[dict[str, object]]) -> bool:
    """A short input is extracted with the compact system
    prompt. The size is the current messages' content, the part the examples
    must match; prior turns and existing memories are context only."""
    limit = int(settings.memory_extract_compact_prompt_max_chars)
    if limit <= 0:
        return False
    return sum(len(str(m.get("content", "") or "")) for m in messages) <= limit


def _extraction_base_prompt(
    compact: bool,
    *,
    agent_learnings: bool = False,
    coding_session: bool = False,
    fix_record: bool = False,
) -> str:
    """The extraction system prompt before the preamble: a coding session's own
    prompt at every input size, which takes no flag-gated block (`agent_learnings`
    is not read for it) and asks for a `fix_record` only when the session made a
    change its tests passed on, else the full or the compact examples plus the
    flag-gated blocks."""
    if coding_session:
        return _CODING_SESSION_FIX_PROMPT if fix_record else _CODING_SESSION_SYSTEM_PROMPT
    base_prompt = (
        compact_extraction_prompt(_EXTRACTION_SYSTEM_PROMPT)
        if compact
        else (_EXTRACTION_SYSTEM_PROMPT)
    )
    # Flag-gated: append the structured-answer block + Examples 8f/8g so a
    # long/enumerated/positional assistant answer is captured whole. A compact
    # input holds no long answer to capture.
    if settings.memory_capture_structured_answers and not compact:
        base_prompt = base_prompt + "\n\n" + _STRUCTURED_ANSWER_PROMPT_BLOCK
    # A standing rule is one short sentence, so a compact input gets the block too.
    if agent_learnings:
        base_prompt = base_prompt + "\n\n" + _AGENT_LEARNINGS_PROMPT_BLOCK
    return base_prompt


ENTITY_TYPES_HEADER = "ENTITY TYPES (THIS NAMESPACE'S TYPES)"
# What the system prompt holds of an offer that is the input's own (past the cap), whose
# block ends the user prompt instead: one fixed line, so the system prompt, whose prefix the
# provider caches, stays the same for every input of the namespace.
_OFFERED_WITH_THE_INPUT = (
    "\n\n=============================================="
    f"\n{ENTITY_TYPES_HEADER}"
    "\n=============================================="
    "\nThe entity types and verbs for this input are listed with it.\n"
)


def offer_blocks(offer: Offer) -> tuple[str, str]:
    """An extraction call's entity-types block as (system prompt part, user prompt part):
    an offer of every type and verb, in name order, sits in the system prompt; an input's
    own offer (`Offer.per_input`) ends the user prompt, and the system prompt says so in one
    fixed line. Both empty without a type."""
    block = entity_types_block(offer.types, offer.verbs)
    if not block or not offer.per_input:
        return block, ""
    return _OFFERED_WITH_THE_INPUT, block


def entity_types_block(types: Sequence[OfferedType], verbs: Sequence[str]) -> str:
    """The block that offers the namespace's accepted entity types (the snapshot cuts a
    description to 160 characters), and its verbs as preferred relation words for a
    relation the text states, read subject first. A relation the text denies, or says has
    ended without a date, keeps its own words, as the extraction prompt's `relations` rule
    has every verb; one that ended on a date keeps the listed word, and the date is the
    fact's `valid_to`, as that prompt's state-change rule has it. Empty without a type: a
    namespace with no ontology, or with verbs alone, gets the extraction prompt with no
    entity-types block."""
    if not types:
        return ""
    lines = "\n".join(offered_type_line(t) for t in types)
    block = (
        "\n\n=============================================="
        f"\n{ENTITY_TYPES_HEADER}"
        "\n=============================================="
        "\nThis namespace registers the entity types below. A fact may carry "
        "`entity_types`: an object from an entity in this fact's `entities` to one "
        "listed type. Leave an entity out unless a listed type clearly applies, and "
        "never invent a type. Example: "
        f'"entity_types": {{"<an entity of the fact>": "{types[0].name}"}}\n'
        f"\n{lines}\n"
    )
    if verbs:
        block += (
            "\nPrefer these relation words when one names the relation the text states: "
            + ", ".join(verbs)
            + '\nEach reads subject first, as written ("a written_by b": b wrote a), so a '
            "wording that runs the other way swaps subject and object. A relation the text "
            'denies keeps words of its own ("does_not_use", not "uses"), and so does one it '
            "says has ended without saying when; one that ended on a date keeps the listed "
            "word, with that date as the fact's `valid_to`.\n"
        )
    return block


def offered_type_line(t: OfferedType) -> str:
    """One offered type's line: its name, then its parent type and its first aliases in
    brackets when it has either, then its description on one line if it has one:
    `  - name (a kind of P; also: a1, a2, a3): description`."""
    notes = [f"a kind of {t.parent}"] if t.parent else []
    if t.aliases:
        notes.append("also: " + ", ".join(t.aliases))
    head = f"  - {t.name} ({'; '.join(notes)})" if notes else f"  - {t.name}"
    text = " ".join(t.description.split())
    return f"{head}: {text}" if text else head


def _retry_addendum(coding_session: bool) -> str:
    """What the retry of a misfired call appends to the base prompt."""
    return _CODING_SESSION_RETRY_ADDENDUM if coding_session else _RETRY_PROMPT_ADDENDUM


def existing_memory_lines(memories: list[dict[str, str]]) -> list[str]:
    """Each memory as a model is shown it: `  [i] <scope mark><fenced value>`.

    The existing memories are agent-written text read by the model that
    writes the next rows, a write-side injection channel. Each body sits
    between nonce-carrying markers the body cannot forge; the index label
    stays outside so `linked_keys` is unchanged. A session or branch memory
    (its `scope` id) is marked outside the fence too, so a body can neither forge
    nor hide the mark."""
    from server.memory.domain.fact_scope import scope_mark
    from server.memory.domain.prompt_fence import fence, new_nonce

    values = [str(m.get("value", "") or "") for m in memories]
    nonce = new_nonce("extract", *values)
    return [
        f"  [{idx}] {scope_mark(str(m.get('scope') or '').partition('|')[0])}"
        f"{fence(str(idx), v, nonce)}"
        for idx, (m, v) in enumerate(zip(memories, values, strict=True))
    ]


def _build_extraction_user_prompt(
    messages: list[dict[str, object]],
    observation_date: str | None,
    existing_memories: list[dict[str, str]] | None,
    last_messages: list[dict[str, object]] | None = None,
    types_input: str = "",
) -> str:
    """Assemble the user-prompt blob the extractor sees.

    Layered: observation_date → existing_memories → last_messages →
    current messages → the input's own entity-types block (`offer_blocks`). The LLM
    reads context first (what's already known, what the prior conversation said) and
    applies dedup + pronoun-resolution judgement when extracting from `messages`.
    """
    parts: list[str] = []
    if observation_date:
        parts.append(f"observation_date: {observation_date}")
    if existing_memories:
        # Anti-hallucination: present existing memories with short
        # integer indices instead of raw memory_keys. The LLM emits
        # `linked_keys: [3]` referring to index 3; the caller maps
        # back to the real memory_key. This stops the LLM from
        # inventing or misspelling memory_keys when linking (a typo
        # like "user_dog_nam", or a wholesale fabricated key).
        parts.append(
            "existing_memories (refer to these by integer index when "
            "linking — e.g. `linked_keys: [3]` means the existing "
            "memory at index 3):\n" + "\n".join(existing_memory_lines(existing_memories)),
        )
    if last_messages:
        parts.append(
            "prior_turns (context — do NOT re-extract from these; "
            "use them to resolve pronouns and references in the "
            "current messages below):\n" + _format_messages(last_messages),
        )
    if parts:
        parts.append("---")
    parts.append("current_messages (extract from these):")
    parts.append(_format_messages(messages, include_indices=True))
    return "\n".join(parts) + types_input
