"""Decision reads as memory.get, memory.search and search.query serve them, built from the
ops' own output models, so a renamed field fails the citation tests that read it."""

from __future__ import annotations

from typing import Any

from server.memory.api.models_crud import MemoryGetOutput
from server.memory.api.models_loom_search import DecisionQuoteHit
from server.memory.api.models_search import _MemorySearchHit
from server.memory.api.models_trust import QuoteOut


def quote(**fields: Any) -> dict[str, Any]:
    """A mined decision's quote as memory.get serves it (`QuoteOut`)."""
    return QuoteOut(**fields).model_dump(mode="json")


def got(**fields: Any) -> dict[str, Any]:
    """A memory.get answer that found its row."""
    return MemoryGetOutput(found=True, **fields).model_dump(mode="json")


def search_hit(**fields: Any) -> dict[str, Any]:
    """One memory.search hit."""
    hit = _MemorySearchHit(
        memory_type="semantic",
        content_excerpt="",
        distance=0.1,
        similarity=0.9,
        rank_score=0.9,
        **fields,
    )
    return hit.model_dump(mode="json")


def searched(quote: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
    """One memory hit of a search.query answer: a memory.search hit with, for a decision,
    where its quote was said (`DecisionQuoteHit`, from `quote`'s fields)."""
    hit = search_hit(**fields)
    if quote is not None:
        hit["quote"] = DecisionQuoteHit(**quote).model_dump(mode="json")
    return hit
