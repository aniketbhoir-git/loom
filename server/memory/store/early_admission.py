"""The commit's admission (`admission.admit`), asked by a handler before its commit, over
the heads the commit judges."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from server.core.hashing import sha256_value
from server.core.repo_base import _CHClient
from server.memory.domain.admission import admit
from server.memory.domain.labels import Pair
from server.memory.domain.proposal_review import other_name, served_sha256
from server.memory.domain.protection import person_verified
from server.memory.store import protection_gate, review_gate, suite_gate
from server.memory.store.reads import memory_rows_by_identity_keys
from server.memory.store.rows import MemoryRow, identity_key


def _of_another_text(head: MemoryRow, row: Mapping[str, Any]) -> MemoryRow:
    """`head` with a text `row` does not have (one that holds the hash of its own), which a
    person who verified the head's text stands behind as well."""
    text = [served_sha256(row)]
    sha = sha256_value(text)
    verified = {"verified_sha256": sha} if person_verified(head) else {}
    return head.model_copy(update={"value": text, "content_sha256": sha, **verified})


async def admit_early(
    row: Mapping[str, Any],
    pair: Pair[MemoryRow],
    *,
    beside: Sequence[Mapping[str, Any]] = (),
    ch: _CHClient | None = None,
) -> None:
    """Admit `row`, with the rows of its key its commit writes `beside` it, over the heads of
    its key under both names, a deleted one included, or raise the refusal its commit would. A
    version of `pair` the request is not served counts as one of another text, so the answer
    is the same whether or not `row` repeats it."""
    rows = [row, *beside]
    writer = review_gate.writer()
    rules = await review_gate.rules_for(rows, writer=writer, ch=ch)
    suite = await suite_gate.read(rows, ch)
    key = identity_key(row)
    current = await memory_rows_by_identity_keys(
        [key, other_name(key)], ch=ch, sequential=True, include_tombstoned=True
    )
    hidden = {identity_key(h) for h in pair.hidden}
    heads = {k: _of_another_text(h, row) if k in hidden else h for k, h in current.items()}
    async with protection_gate.refusals():
        admit(
            rows,
            heads,
            writer=writer,
            rules=rules.review,
            protection=rules.protection,
            suite=suite,
        )


async def refuse_hidden_text(
    row: Mapping[str, Any],
    pair: Pair[MemoryRow],
    *,
    beside: Sequence[Mapping[str, Any]] = (),
    ch: _CHClient | None = None,
) -> None:
    """Refuse `row` as its commit refuses any other text, where a version of its key the
    request is not served says the same. The commit lets a row through that keeps the text of
    the head it lands over, whoever may read that head, so its answer would tell that the text
    is that version's. Reads nothing where no hidden version says what `row` does."""
    if any(served_sha256(h) == served_sha256(row) for h in pair.hidden):
        await admit_early(row, pair, beside=beside, ch=ch)
