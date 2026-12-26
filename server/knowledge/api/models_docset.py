"""The document-set filter's request fields, one type per field, so every op that takes
one validates it alike, and `DocSetSpec`, a named set of documents those fields select.
`WholeIdentifier` also carries the field's description, the one the tool schemas and the
reference show; each op describes its other fields in the comment above each."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Any, Literal, Protocol

from pydantic import AwareDatetime, Field, field_validator

from server.core.input_bounds import ClosedModel
from server.core.tag_sql import BlankFreeTags
from server.knowledge.api.models_facets import FacetFilters
from server.knowledge.domain.snippet import SNIPPET_MAX, SNIPPET_MIN
from server.settings.catalog import RECHECK_CEILING

# A literal string the text must hold, in any case (1-200 characters).
LiteralText = Annotated[str | None, Field(min_length=1, max_length=200)]
WholeIdentifier = Annotated[
    bool,
    Field(
        description=(
            "With contains: match the literal only where no ASCII letter, digit, '_', '-', "
            "or '.' or ':' before a letter or digit continues it on either side; default false."
        )
    ),
]
# Whether the query's identifiers also run as whole-identifier passes (the literal leg).
LiteralPass = Literal["auto", "off"]
# What a search's literal passes did: `filter` when the request's `contains` is its
# literal, `ran` when the literal leg ran, `dropped` when it failed and the search went on
# without it.
LiteralOutcome = Literal["filter", "ran", "dropped"]
# A registered source's name, as `sources` names it.
SourceName = Annotated[str, Field(min_length=1, max_length=256)]
# A registered source's kind, or a key kind a source profile declares, as `kinds` names it.
SourceKind = Annotated[str, Field(min_length=1, max_length=256)]
# The most `sources` or `kinds` entries a request may name: the maximum of
# `search_sources_max`, which bounds each call at run time.
SOURCE_FILTER_WIRE_MAX = 1000  # not a setting: the wire bound of the setting
# A ref a search does not serve again, as `exclude` names it: a document hit's, a
# catalogue card hit's or a conversation turn's `ref`, a memory key, or the `catalog://`
# address a catalogue hit's `next` reads.
SeenRef = Annotated[str, Field(min_length=1, max_length=512)]
# The most `exclude` entries a request may name: the maximum of `search_exclude_max`,
# which bounds each call at run time.
EXCLUDE_WIRE_MAX = 2000  # not a setting: the wire bound of the setting
# The date `since` and `until` compare: a document's last change, or its creation.
DateBasis = Literal["modified", "created"]
# A bounded ranking preference of a search (`prefer`): a newer passage, a passage of a
# document neither replaced nor archived, a passage by its source's grade.
Preference = Literal["recent", "current", "authoritative"]
# Whether a search also ranks by a model's hypothetical answer to its query (`rewrite`).
Rewrite = Literal["off", "on"]
# The most characters each document hit's text keeps (`snippet_chars`); None keeps the
# whole passage.
SnippetChars = Annotated[int | None, Field(ge=SNIPPET_MIN, le=SNIPPET_MAX)]
# How many of the top hits whose access is checked per item a search rechecks live
# (`recheck_permissions`); 0 rechecks none.
RecheckPermissions = Annotated[int, Field(ge=0, le=RECHECK_CEILING)]
# A field a projection keeps (`fields`), by its name in the answer.
FieldName = Annotated[str, Field(min_length=1, max_length=64)]
# The most names `fields` takes: more than any one item of an answer has, so a call can
# name all of them (tests/unit/test_reply_shaping.py).
FIELDS_MAX = 128  # not a setting: a bound on the names a projection can list
# How a search renders each list of hits (`format`): one object per hit, or a table.
ReplyFormat = Literal["objects", "table"]
# The keys a hit list sent as a table puts in its place: absent from an answer of objects.
TABLE_KEYS = ("columns", "rows", "constants")
# The most `uri_prefix` entries a search takes, and the longest one.
URI_PREFIXES_MAX = 8  # not a setting: one OR arm each in every leg's statement
_URI_PREFIX_MAX_CHARS = 1024  # not a setting: a stored address is no longer


def clean_uri_prefixes(prefixes: list[str]) -> list[str]:
    """`uri_prefix` as a search reads it: each entry stripped and named once, in order. A
    blank entry or one over 1,024 characters is refused."""
    out: list[str] = []
    for p in prefixes:
        p = (p or "").strip()
        if not p:
            raise ValueError("uri_prefix entries must be non-empty")
        if len(p) > _URI_PREFIX_MAX_CHARS:
            raise ValueError("uri_prefix entries must be at most 1024 characters")
        if p not in out:
            out.append(p)
    return out


class DocSetSpec(ClosedModel):
    """The documents of one named set: those of the namespace, and the mirrored copies
    of its sources the caller may read, that every field sent keeps, as `knowledge.search`
    with `order: "recent"` keeps them. A spec with no field keeps every document."""

    # Keep documents whose text or context holds a word of this text (any word; every
    # word with `match: "all"`), 1-500 characters. Unset = no word filter.
    query: str | None = Field(default=None, min_length=1, max_length=500)
    # any: one word of `query` is enough; all: every word, at most 32.
    match: Literal["any", "all"] = "any"
    # Keep documents whose text holds this exact string, in any case (1-200 characters).
    contains: LiteralText = None
    contains_whole: WholeIdentifier = False
    # Keep documents carrying at least one of these tags, exact case (every one with
    # `tags_every`). Empty = no tag filter.
    tags: BlankFreeTags = Field(default_factory=list, fail_fast=True)
    tags_every: bool = False
    # Keep documents whose address starts with one of these prefixes, at most 8.
    uri_prefix: list[str] = Field(default_factory=list, max_length=URI_PREFIXES_MAX)
    # Keep documents of these sources, by name, their mirrored copies included; a name the
    # caller cannot read is refused (`unknown_source`). At most `search_sources_max`.
    sources: list[SourceName] = Field(default_factory=list, max_length=SOURCE_FILTER_WIRE_MAX)
    # Keep documents of sources of these kinds, or those with a chunk holding a term of
    # `query` as a key (`<kind>:<term>`) of a key kind a source's extractor declares;
    # with `sources`, both must hold. A key kind needs a term (`key_kind_needs_query`).
    kinds: list[SourceKind] = Field(default_factory=list, max_length=SOURCE_FILTER_WIRE_MAX)
    # Keep documents dated at or after this time, ISO 8601 with an offset, by `date`.
    since: AwareDatetime | None = None
    # Keep documents dated at or before this time, by `date`; one earlier than `since` is
    # refused.
    until: AwareDatetime | None = None
    # The date `since` and `until` compare: unset, each document's own (a recording copy's
    # meeting start, every other document's last change); modified, the source's last
    # change, else the write time; created, when the document was created at its source (a
    # document with no creation time is left out).
    date: DateBasis | None = None
    # Keep documents whose facets match: per field a value, a list of values (any one) or
    # {gte, lte}; every field must match, as `knowledge.search` `facets` matches. A field
    # the namespace's sources (those `sources` and `kinds` select, when sent) do not
    # declare is refused (`unknown_facet`). Unset = no facet filter.
    facets: FacetFilters | None = None

    @field_validator("uri_prefix")
    @classmethod
    def _clean_prefixes(cls, v: list[str]) -> list[str]:
        return clean_uri_prefixes(v)


def known_source_classes(classes: list[str]) -> list[str]:
    """`source_classes` as a search reads it: each named once, in order. A name outside
    the provenance classes is refused."""
    from server.memory.domain.provenance import SOURCE_CLASSES

    unknown = sorted(set(classes) - set(SOURCE_CLASSES))
    if unknown:
        raise ValueError(f"source_classes {unknown} are not among {sorted(SOURCE_CLASSES)}")
    return list(dict.fromkeys(classes))


class ShapedSearch(Protocol):
    """A search whose hits the transport shapes: `knowledge.search`'s or `search.query`'s
    input."""

    @property
    def fields(self) -> Sequence[str] | None: ...

    @property
    def format(self) -> ReplyFormat: ...


def shaping_arguments(request: ShapedSearch) -> dict[str, Any]:
    """The arguments that shape the hits of `request` as a call that continues it sends
    them: its `fields` when set, and `format` when it asks a table."""
    out: dict[str, Any] = {}
    if request.fields is not None:
        out["fields"] = list(request.fields)
    if request.format == "table":
        out["format"] = "table"
    return out
