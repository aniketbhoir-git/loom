"""The standing of a memory row: how far its source is trusted to retire another row.

An automatic retirement (same-key and templated `newest_wins`, a value update, the
conflict resolver) lets a later statement retire an earlier one. Standing decides
whether the later row may: a row of lower standing than the row it would retire
retires nothing, and the pair goes to review (`auto_resolution.refuse_outranked`).

The order is the trust rank term's (`probation.TRUST_CLASS_SQL`): the source class,
plus one unit for an attestation that binds the row's current content. A class this
module does not know is below every known one. A `derived` row that would retire
another counts no higher than the lowest class among the rows it was derived from,
since an inference carries what it was inferred from; one with no recorded source
counts as `derived`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any, Final

from server.memory.domain.trust import attests, live_sha256

# The class term, as `probation.TRUST_CLASS_SQL` scores it.
CLASS_STANDING: Final[Mapping[str, float]] = {
    "asserted": 0.5,
    "observed": 0.5,
    "extracted": 0.0,
    "derived": 0.0,
    "imported": -0.25,
    "external": -1.0,
}
# An unknown, empty or unreadable class: below `external`.
LOWEST: Final = -2.0
# What an attestation adds, as the rank term's `toFloat32(e.verified)`.
ATTESTED: Final = 1.0
# The successor standing of a person's own decision: a writer's keep in review of the
# rows it was shown it replaces (`conflicts.apply_refines(decided=...)`), or an
# accepted suggestion that one decision replaces another
# (`decision_supersede.supersede_keys(chosen=...)`). No row outranks it.
DECIDED: Final = math.inf

DERIVED: Final = "derived"


def class_standing(source_class: str | None) -> float:
    return CLASS_STANDING.get(str(source_class or ""), LOWEST)


def field(row: Any, name: str) -> Any:
    """A column of a `MemoryRow` or a row dict; None when the row has none."""
    return row.get(name) if isinstance(row, Mapping) else getattr(row, name, None)


def _attested(row: Any) -> bool:
    """Whether the row's attestation binds its current content: the stored hash, which
    every write path sets (a row without one is unattested)."""
    current = live_sha256(field(row, "content_sha256"), None)
    return attests(field(row, "verified_by"), field(row, "verified_sha256"), current)


def of_row(row: Any) -> float:
    """The standing of a row that would be retired (a `MemoryRow` or a row dict): its
    class term plus its attestation."""
    return class_standing(field(row, "source_class")) + (ATTESTED if _attested(row) else 0.0)


def as_successor(row: Any, source_classes: Iterable[str] | None = None) -> float:
    """The standing of a row that would retire another. A `derived` row's class term is
    the lowest among its own and `source_classes` (the classes of the rows it was derived
    from; an unreadable one is ''); any other row's is `of_row`."""
    if str(field(row, "source_class") or "") != DERIVED:
        return of_row(row)
    term = min(class_standing(c) for c in (DERIVED, *(source_classes or ())))
    return term + (ATTESTED if _attested(row) else 0.0)


def outranks(row: float, successor: float) -> bool:
    """Whether a row of standing `row` is above the row that would retire it."""
    return row > successor
