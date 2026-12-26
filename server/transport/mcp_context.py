"""MCP transport — the typed read tools as a `context` listing shows them.

On a toolset with a `context` part each typed read tool lists a fixed set of options, in
a fixed order, each with one sentence (`CONTEXT_FIELD_DESCRIPTIONS`). Every other option
of the op's input is on the tool's hidden list, and so is each item field
`CONTEXT_HIDDEN_ITEM_FIELDS` names, documented in docs/reference/mcp.md, and served when
sent. The schemas are built from the op's input model alone, so the listing
is the same for every caller, namespace and source (`tests/unit/test_context_fixed_sets.py`
holds every option to one list). An object option of `CONTEXT_BARE_OBJECTS` is listed as an
object alone, its description naming its options. Pure, no I/O.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from server.operations.base import Operation, nested_unmarked
from server.operations.registry import OPERATIONS_BY_NAME
from server.operations.toolsets import _MCP_CONTEXT_OPS, CONTEXT_TOOLSET, toolset_parts
from server.transport.mcp_descriptions import CONTEXT_FIELD_DESCRIPTIONS
from server.transport.mcp_op import LOOM_OP_TOOL_NAME
from server.transport.mcp_schemas import (
    _without_unused_defs,
    shaped_input_schema,
    strip_model_docstring,
)

# Each typed tool's listed options on a `context` listing, in listed order.
CONTEXT_FIXED_SETS: Mapping[str, tuple[str, ...]] = {
    "loom_search": (
        "query",
        "top_k",
        "contains",
        "contains_whole",
        "match",
        "order",
        "since",
        "until",
        "date",
        "tags",
        "page",
        "sources",
        "kinds",
        "sections",
        "exclude",
        "collapse_documents",
        "fields",
        "bodies",
        "snippet_chars",
        "reply_chars",
        "format",
        "live",
        "linked_to",
        "not_linked",
        "facets",
        "facet_counts",
    ),
    "loom_fetch": (
        "source_uri",
        "namespace",
        "items",
        "chars",
        "lines",
        "fresh",
        "revision",
        "fields",
        "links",
    ),
    "loom_query": ("calls", "handle", "offset", "limit", "format", "reduce"),
}

# Each typed tool's options a `context` listing leaves out: served when sent, under their
# own rules (`include_hidden` stays a person's, refused over MCP), and listed by `loom_op`
# help where it names hidden options. Identity fields the server fills are in neither list.
CONTEXT_HIDDEN: Mapping[str, frozenset[str]] = {
    "loom_search": frozenset(
        {
            "uri_prefix",
            "literal",
            "min_similarity",
            "tags_every",
            "exclude_tags",
            "kinds_first",
            "namespace_scope",
            "namespaces",
            "known_as_of",
            "as_of",
            "recipe",
            "explain",
            "live_deadline_ms",
            "reviewed_only",
            "entity_type",
            "include_scoped",
            "include_superseded",
            "include_turns",
            "coverage",
            "lifecycle",
            "dedupe",
            "prefer",
            "rewrite",
            "search_mode",
            "lexical_weight",
            "rerank",
            "narrow_spans",
            "collapse_sections",
            "session_ids",
            "source_classes",
            "formats",
            "block_types",
            "brute_force",
            "body_budget_tokens",
            "include_per_item",
            "recheck_permissions",
            "audience",
            "expand",
            "facet_values",
        }
    ),
    "loom_fetch": frozenset(
        {
            "reply_chars",
            "reply_offset",
            "reply_item_offset",
            "reply_set",
            "reply_unit",
            "include_superseded",
            "known_as_of",
            "include_hidden",
            "include_turns",
            "turns_cursor",
            "machine_authored",
            "draft",
            "draft_id",
            "include_per_item",
            "audience",
            "explain",
        }
    ),
    "loom_query": frozenset(
        {
            "reply_chars",
            "handle_ttl_s",
            "deadline_ms",
            "max_age_s",
            "include_per_item",
            "audience",
        }
    ),
}

# Each typed tool's fields of a listed option's items that a `context` listing leaves out,
# by option: served when sent, as a hidden option is. A live call's ad hoc statement runs
# only where an admin turned it on, so a call lists the approved operation form alone.
CONTEXT_HIDDEN_ITEM_FIELDS: Mapping[str, Mapping[str, frozenset[str]]] = {
    "loom_query": {"calls": frozenset({"source", "sql"})},
}

# The listed object options a `context` listing shows as an object alone: the option's
# description names the nested options a caller picks, every nested option is served when
# sent, and docs/reference/mcp.md documents them. Each nested schema would cost the
# listing more than its sentence does.
CONTEXT_BARE_OBJECTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("loom_search", "linked_to"),
        ("loom_search", "not_linked"),
        ("loom_search", "facets"),
        ("loom_fetch", "links"),
    }
)

# The order a `context` listing shows its tools in: the typed tools in the roster's order,
# then `loom_op`.
CONTEXT_TOOL_ORDER: tuple[str, ...] = (
    *(OPERATIONS_BY_NAME[name].mcp_tool_name for name in _MCP_CONTEXT_OPS),
    LOOM_OP_TOOL_NAME,
)


def has_context(toolset: str) -> bool:
    """Whether a resolved toolset has a `context` part."""
    return CONTEXT_TOOLSET in toolset_parts(toolset)


def context_alone(toolset: str) -> bool:
    """Whether a resolved toolset is `context` with no other part."""
    return toolset_parts(toolset) == (CONTEXT_TOOLSET,)


def context_input_schema(op: Operation) -> dict[str, Any]:
    """The input schema of ``op``'s tool on a `context` listing: the options of its fixed
    set, in that order, each with its context description and
    without the hidden mark another listing drops it by (`revision`, `reply_chars`), the
    required ones among them, and the definitions they reference, without the model
    docstrings the options' descriptions already say, the fields a nested model marks
    `MCP_HIDDEN` and the item fields the tool hides (`CONTEXT_HIDDEN_ITEM_FIELDS`)."""
    tool = op.mcp_tool_name
    full = shaped_input_schema(op)
    props = full["properties"]
    listed = {
        name: {
            **(
                {"type": "object"}
                if (tool, name) in CONTEXT_BARE_OBJECTS
                else {k: v for k, v in props[name].items() if k != "x-mcp-hidden"}
            ),
            "description": CONTEXT_FIELD_DESCRIPTIONS[(tool, name)],
        }
        for name in CONTEXT_FIXED_SETS[tool]
    }
    schema: dict[str, Any] = {"type": "object", "properties": listed}
    if required := [name for name in full.get("required", ()) if name in listed]:
        schema["required"] = required
    if defs := nested_unmarked(full).get("$defs"):
        schema["$defs"] = {name: strip_model_docstring(body) for name, body in defs.items()}
    for option, hidden in CONTEXT_HIDDEN_ITEM_FIELDS.get(tool, {}).items():
        _hide_item_fields(schema, option, hidden)
    return _without_unused_defs(schema)


def _hide_item_fields(schema: dict[str, Any], option: str, hidden: frozenset[str]) -> None:
    """Drop the fields ``hidden`` from the definition of ``option``'s items in ``schema``,
    with the item's closed mark, so a client that checks a call against the listing still
    sends a hidden field."""
    name = schema["properties"][option]["items"]["$ref"].rsplit("/", 1)[-1]
    item = schema["$defs"][name]
    schema["$defs"][name] = {
        **{k: v for k, v in item.items() if k != "additionalProperties"},
        "properties": {k: v for k, v in item["properties"].items() if k not in hidden},
    }


def union_input_schema(context: dict[str, Any], parent: dict[str, Any]) -> dict[str, Any]:
    """A typed tool's input schema on a union with `context`: the `context` options first,
    then every option of the other part's listing not among them, in that listing's
    order, so the tool holds both sets with no name twice."""
    props = {**context["properties"]}
    for name, prop in parent.get("properties", {}).items():
        props.setdefault(name, prop)
    schema = {**parent, **context, "properties": props}
    required = [*context.get("required", ())]
    required += [name for name in parent.get("required", ()) if name not in required]
    if required:
        schema["required"] = required
    if defs := {**parent.get("$defs", {}), **context.get("$defs", {})}:
        schema["$defs"] = defs
    return schema


def in_context_order(descriptors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A `context` listing's descriptors in `CONTEXT_TOOL_ORDER`."""
    return sorted(descriptors, key=lambda d: CONTEXT_TOOL_ORDER.index(d["name"]))
