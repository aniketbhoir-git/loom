"""How a citation reads a value off a tool's result of any shape: as a mapping, as text,
and as an ISO 8601 UTC time; empty for a value that is none of them. Pure: no I/O."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from server.core.evidence import clean_iso


def as_mapping(value: object) -> Mapping[str, Any]:
    """`value` when it is a mapping; {} for anything else."""
    return value if isinstance(value, Mapping) else {}


def as_text(value: object) -> str:
    """`value` when it is text; '' for anything else."""
    return value if isinstance(value, str) else ""


def as_iso(value: object) -> str:
    """`value`, a time or its ISO 8601 text, as ISO 8601 UTC; '' for anything that is no
    time."""
    return clean_iso(value) or ""


__all__ = ["as_iso", "as_mapping", "as_text"]
