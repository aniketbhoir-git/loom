"""Wire models of `knowledge.links.confirm`: a namespace admin's confirmation of an agent's
finding, a record of a schema that declares `link`
(docs/features/memory/writing.md#findings-as-links)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from server.knowledge.domain.addresses import ADDRESS_CHARS_MAX


class KnowledgeLinksConfirmInput(BaseModel):
    """Confirm an agent's finding: the link gains the calling admin's decided assertion."""

    org: str
    namespace: str
    # The finding's address as the link read shows it: record:<namespace>/<schema>/<key>.
    finding: str = Field(min_length=10, max_length=ADDRESS_CHARS_MAX)
    # The item address the link shows at its other end; a finding revised since then
    # answers 409 `finding_changed`, naming the address it holds now.
    from_address: str = Field(min_length=1, max_length=ADDRESS_CHARS_MAX)


class KnowledgeLinksConfirmOutput(BaseModel):
    # The finding's address, echoed.
    finding: str
    # The relation as the namespace stores it.
    relation: str
    # The link's start, canonical: the item, or the record when the schema's relation is
    # an inverse spelling, whose ends are stored swapped.
    from_address: str
    # The link's end, canonical: the record, or the item for an inverse spelling.
    to_address: str
    # The confirmation's basis: a person decided it.
    basis: Literal["decided"] = "decided"
    # `strong`, or `lead` for a relation whose links are leads whoever asserts them.
    authority: Literal["strong", "lead"]
    # The live asserters of the link after the write: the agent and each confirming person.
    asserters: list[str]
    # False: the caller's confirmation already stood under the record's current identity
    # tuple, and nothing was written.
    written: bool
