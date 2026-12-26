"""MCP transport — JSON-Schema transformation for tool descriptors.

Leaf module: pure schema-walking helpers, no imports back into
``server.transport.mcp``. ``mcp_tools`` builds descriptors with these.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from server.memory.domain.prompt_fence import UNTRUSTED_ANY_CLASS_FIELDS, UNTRUSTED_TEXT_FIELDS
from server.operations.base import mcp_hidden_names, nested_unmarked, without_properties
from server.transport.arg_check import asks_namespace
from server.transport.mcp_runs import CLAIM_RUN_OPS

if TYPE_CHECKING:
    from server.operations.base import Operation

# The fields an MCP answer fences under any key: on a record copied from outside Loom, or
# on any. A field fenced only on a record under one key (`UNTRUSTED_FIELDS_UNDER`,
# `UNTRUSTED_ANY_CLASS_FIELDS_UNDER`) shares its name with fields that are not, so it
# keeps its schema here and sets no length bound (`tests/unit/test_untrusted_fence.py`).
_FENCED_NAMES = frozenset({*UNTRUSTED_TEXT_FIELDS, *UNTRUSTED_ANY_CLASS_FIELDS})


@functools.cache
def _generated_schema(model: type[BaseModel]) -> dict[str, Any]:
    return model.model_json_schema()


def model_schema(model: type[BaseModel]) -> dict[str, Any]:
    """`model.model_json_schema()`, generated once per model class and handed
    out as a fresh copy. Pydantic regenerates a schema on every call, which
    would be most of a tools/list build, on the event loop, per request; an op
    model does not change after import."""
    return copy.deepcopy(_generated_schema(model))


def _walk_schema(schema: Any, leaf: Callable[[dict[str, Any]], dict[str, Any] | None]) -> Any:
    """Recursively walk a JSON Schema, applying `leaf` at every dict node.

    `leaf(node)` returns a replacement dict (recursion stops there) or None
    to descend into children. One recursion behind all per-node fixes below.
    """
    if isinstance(schema, dict):
        replaced = leaf(schema)
        if replaced is not None:
            return replaced
        return {k: _walk_schema(v, leaf) for k, v in schema.items()}
    if isinstance(schema, list):
        return [_walk_schema(v, leaf) for v in schema]
    return schema


def _leaf_redact_episodic(node: dict[str, Any]) -> dict[str, Any] | None:
    """Strip `"episodic"` from any `memory_type` enum the LLM sees.

    Episodic memories aren't searchable (collapsed into `agent_events`), so an
    MCP model has no reason to write one; the wire type stays because the
    capture hooks write `episodic` rows over HTTP.
    """
    enum = node.get("enum")
    if isinstance(enum, list) and "episodic" in enum:
        return {**node, "enum": [v for v in enum if v != "episodic"]}
    return None


def _leaf_strip_datetime(node: dict[str, Any]) -> dict[str, Any] | None:
    """Drop `"format": "date-time"` from string fields.

    Pydantic serializes naive CH DateTimes without a UTC offset, which strict
    client validators reject for a `date-time` field. Keep `type: string`, drop
    the format promise; the value still carries the timestamp.
    """
    if node.get("type") == "string" and node.get("format") == "date-time":
        out = dict(node)
        out.pop("format", None)
        return out
    return None


def _leaf_widen_integer(node: dict[str, Any]) -> dict[str, Any] | None:
    """Widen `{type: integer}` to `{type: [integer, string]}` so clients
    accept the string fallback `_coerce_bigints` emits for >2^53 values.

    The type-ARRAY form (core JSON Schema), not `anyOf` blocks: the schema
    tax is paid on every turn of every MCP session, and the anyOf spelling
    of the same semantics is ~3x the bytes across the roster's integer
    fields."""
    if node.get("type") == "integer" and "anyOf" not in node:
        return {**node, "type": ["integer", "string"]}
    return None


def _without_keywords(
    schema: Any, keywords: frozenset[str], *, _in_properties: bool = False
) -> Any:
    """Drop the schema ``keywords`` everywhere. A key inside a ``properties`` mapping is
    a field NAME, so a model with a field called ``title`` (``task.create``) or
    ``required`` keeps it — only the keyword goes."""
    if isinstance(schema, dict):
        return {
            k: _without_keywords(v, keywords, _in_properties=(k == "properties"))
            for k, v in schema.items()
            if _in_properties or k not in keywords
        }
    if isinstance(schema, list):
        return [_without_keywords(v, keywords) for v in schema]
    return schema


_TITLE = frozenset({"title"})


def strip_titles(schema: Any) -> Any:
    """Drop pydantic's auto-generated per-field `title` keys everywhere.

    694 of them across the roster ("Top K", "User Id", …) — pure token
    noise for an LLM that already sees the property name. Field semantics
    live in `description`; titles carry nothing."""
    return _without_keywords(schema, _TITLE)


# A continuation as an MCP result names it (`next_render.render_nexts`): `{tool,
# arguments}`, or `{op, arguments}` as the previous build serves it while both serve
# (docs/architecture/rolling-upgrades.md). The release after this one removes `op`.
_RENDERED_NEXT: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tool": {"type": "string"},
        "op": {"type": "string"},
        "arguments": {"type": "object"},
    },
    "additionalProperties": False,
}


def _leaf_served_next(node: dict[str, Any]) -> dict[str, Any] | None:
    """Declare a continuation (`NextCall`) as an MCP result renders it for the
    connection, so a client that checks `structuredContent` against `outputSchema`
    accepts it. The model is output-only."""
    if node.get("title") == "NextCall":
        return copy.deepcopy(_RENDERED_NEXT)
    return None


# Match disjoint node types, so application order isn't load-bearing.
_SCHEMA_LEAF_RULES: tuple[Callable[[dict[str, Any]], dict[str, Any] | None], ...] = (
    _leaf_strip_datetime,
    _leaf_widen_integer,
    _leaf_redact_episodic,
)


# Defaults that tell a model nothing it would not assume from omitting the
# field: pydantic's `None`, the empty string, the "-" identity sentinel
# (run_id / agent placeholders the server fills) and `false` on an optional
# flag (an unset flag is off; `true` defaults stay — they say the behaviour
# is on unless the caller turns it off).
_INERT_DEFAULTS: tuple[Any, ...] = (None, "", "-")


def collapse_nullable(schema: Any, *, keep_null: bool = False) -> Any:
    """Fold pydantic's Optional spelling — `anyOf: [T, {type: null}]` plus
    `default: null` — into T, drop inert defaults everywhere, and drop
    `additionalProperties: true` (the JSON-Schema default, spelled out by
    pydantic on every dict field; `false` stays).

    The wire keeps accepting null and the empty string; this is the listing
    shape only. An Optional field is one a caller may omit, and omission is
    how a model leaves a field unset — the null branch and the null default
    spend ~41 bytes per field to say so twice. Runs after the per-node rules so a widened
    integer or a redacted enum inside the surviving branch is kept. ``keep_null`` keeps
    the null branch, for an output schema a served null must pass; the inert defaults and
    `additionalProperties: true` still go."""
    if isinstance(schema, list):
        return [collapse_nullable(v, keep_null=keep_null) for v in schema]
    if not isinstance(schema, dict):
        return schema
    node = dict(schema)
    any_of = node.get("anyOf")
    if not keep_null and isinstance(any_of, list) and len(any_of) == 2:
        branches = [b for b in any_of if b != {"type": "null"}]
        if len(branches) == 1 and isinstance(branches[0], dict):
            node.pop("anyOf")
            node = {**branches[0], **node}
    if "default" in node:
        d = node["default"]
        inert = d is False or (
            not isinstance(d, bool) and any(d is x or d == x for x in _INERT_DEFAULTS)
        )
        if inert:
            node.pop("default")
    if node.get("additionalProperties") is True:
        node.pop("additionalProperties")
    return {k: collapse_nullable(v, keep_null=keep_null) for k, v in node.items()}


def strip_model_docstring(schema: Any) -> Any:
    """Drop the input model's class docstring that pydantic copies into the
    top-level `description` of an inputSchema. It is written for developers
    (env flags, auth internals) and sits beside the curated
    tool description the model is meant to read. Called only for tools that carry
    a curated description — the metadata fallback keeps the docstring, which
    is then the only prose the tool has."""
    if isinstance(schema, dict) and "description" in schema:
        return {k: v for k, v in schema.items() if k != "description"}
    return schema


def _shape_schema(schema: Any) -> Any:
    """Apply the per-node MCP schema fixes (datetime / bigint / episodic),
    fold Optional wrappers and inert defaults, then strip pydantic titles —
    listing bytes are a per-turn tax."""
    for leaf in _SCHEMA_LEAF_RULES:
        schema = _walk_schema(schema, leaf)
    return strip_titles(collapse_nullable(schema))


# What an output schema leaves out: no field is required, since a lean result leaves out
# empty and default values, and titles say nothing the property name does not.
_OUTPUT_DROPPED = frozenset({"title", "required"})


@functools.cache
def _structured_output_schema(model: type[BaseModel]) -> dict[str, Any]:
    schema: Any = model_schema(model)
    for leaf in (*_SCHEMA_LEAF_RULES, _leaf_served_next):
        schema = _walk_schema(schema, leaf)
    out: dict[str, Any] = _without_keywords(
        collapse_nullable(schema, keep_null=True), _OUTPUT_DROPPED
    )
    return out


def structured_output_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The `outputSchema` an MCP result's `structuredContent` validates against: the
    model's schema with the per-node MCP fixes and each continuation as the connection
    renders it (`{tool, op, arguments}`, no other key), every `required` list dropped,
    since a lean result leaves out empty and default values, and every null the model
    allows kept, since a cut answer keeps its nulls; inert defaults and
    `additionalProperties: true` go, as from an input schema. The top level refuses no
    extra key: the transport adds notes to a result (`namespace_resolved`,
    `namespace_defaulted`, `ignored_args`). Built once per model and handed out as a
    fresh copy, as `model_schema` is."""
    return copy.deepcopy(_structured_output_schema(model))


def listing_hash(descriptors: list[dict[str, Any]]) -> str:
    """The SHA-256 of a listing as a model reads it: each tool's name, description and
    input schema, in listing order, as canonical JSON (sorted keys, no whitespace,
    UTF-8). Annotations and loading hints are left out, so two listings that hash alike
    show a model the same tools."""
    rows = [[d["name"], d["description"], d["inputSchema"]] for d in descriptors]
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# Attribution ride-alongs the server resolves without the LLM's help: org is
# pinned by the JWT, agent comes from MCP clientInfo (mcp_identity), user_id/
# session_id/consumer are trace attribution with server defaults. Repeating
# them as properties on every listed tool cost thousands of listing tokens
# per turn for fields an agent should never set. The wire keeps accepting them.
# `audience` is the caller's choice of who reads the answer, which the integration
# sets, never the model; listed on every content tool it would cost the same.
_HIDDEN_IDENTITY_PROPS = ("org", "agent", "user_id", "session_id", "consumer", "audience")


def _strip_org_from_input_schema(schema: Any, op_name: str) -> Any:
    """Relax identity-tuple fields on MCP input schemas.

    1. ``org``/``agent``/``user_id``/``session_id``/``consumer`` removed
       from properties + required: the server resolves them (the org from
       the token, the caller's defaults or the op's plane,
       `mcp_identity.acting_org`; the rest from the clientInfo slug and the
       defaults), so listing them only feeds the LLM's guessing loop — and
       costs listing tokens on every turn of every session. ``audience`` is
       removed too: the integration sets it, never the model, and a call
       without one reads for the caller alone.
    2. ``namespace`` removed from ``required`` (kept in ``properties`` for
       power-user override) on every op MCP does not ask for it
       (`arg_check.asks_namespace`: a tracker op's names a tracker index):
       the server fills it, and strict-schema LLMs otherwise refuse or guess
       nonsense values.
    3. ``run_id`` removed from ``required`` on the ops that take the run the connection
       claims (`mcp_runs.CLAIM_RUN_OPS`), so a client that checks a call against the
       schema sends one without it.

    The wire-level fields stay accepted by the server — purely a schema
    shape change to keep the LLM's surface narrow.
    """
    if not isinstance(schema, dict):
        return schema
    out = dict(schema)
    props = out.get("properties")
    if isinstance(props, dict):
        out["properties"] = {k: v for k, v in props.items() if k not in _HIDDEN_IDENTITY_PROPS}
    req = out.get("required")
    if isinstance(req, list):
        filled = {*_HIDDEN_IDENTITY_PROPS}
        if not asks_namespace(op_name):
            filled.add("namespace")
        if op_name in CLAIM_RUN_OPS:
            filled.add("run_id")
        out["required"] = [r for r in req if r not in filled]
    return out


def shaped_input_schema(op: Operation) -> dict[str, Any]:
    """``op``'s input model schema as every listing starts from it: shaped
    (`_shape_schema`) and without the identity fields the server fills
    (`_strip_org_from_input_schema`)."""
    shaped: dict[str, Any] = _strip_org_from_input_schema(
        _shape_schema(model_schema(op.input_model)), op.name
    )
    return shaped


_BLOB_PROPS = frozenset({"original_bytes_b64", "original_filename", "blob_content_type"})
# Per-op input fields the dashboard's HTTP path uses and an agent never should: raw file
# bytes on the knowledge writes, and the Memories view's poll watermark on memory.list.
# The wire keeps accepting them; only the MCP listing hides them — every listed property
# is paid for on every turn of every session.
_HIDDEN_OP_PROPS: dict[str, frozenset[str]] = {
    "knowledge.add": _BLOB_PROPS,
    "knowledge.upsert": _BLOB_PROPS,
    "memory.list": frozenset({"known_version", "count_only", "preview_chars"}),
    # The Memories view's chip keys
    "conflicts.list": frozenset({"keys_only"}),
    # The Memories page's leg selection
    "memory.search": frozenset({"legs"}),
    # The sidebar badge's number
    "agents.connected": frozenset({"count_only"}),
    # memory.pin forces pinned on and takes no proposal; memory.set shares the model
    "memory.pin": frozenset({"pinned", "citations"}),
}


def _strip_blob_fields_from_knowledge(op_name: str, schema: Any) -> Any:
    """Hide the op's dashboard-only input fields (`_HIDDEN_OP_PROPS`) from
    its MCP schema.

    The knowledge writes accept raw base64 file bytes, which an agent can't
    practically pass through a JSON tool arg (the bytes would have to live
    in its context window first); memory.list's `known_version` is the
    Memories view's change watermark. The wire-level fields stay alive for
    the UI's HTTP path; hiding them from MCP stops the footgun and the
    listing tax. Every field marked `MCP_HIDDEN` goes too, a nested model's as well.
    """
    if not isinstance(schema, dict):
        return schema
    schema = nested_unmarked(schema)
    marked = mcp_hidden_names(schema)
    hidden = (_HIDDEN_OP_PROPS.get(op_name) or frozenset()) | marked
    if not hidden:
        return schema
    return _without_unused_defs(without_properties(schema, hidden))


def _refs(node: Any) -> set[str]:
    """The `$defs` names a schema node points at."""
    if isinstance(node, dict):
        own = {node["$ref"].rsplit("/", 1)[-1]} if isinstance(node.get("$ref"), str) else set()
        return own.union(*(_refs(v) for v in node.values()))
    if isinstance(node, list):
        return set().union(*(_refs(v) for v in node))
    return set()


def _reached(defs: dict[str, Any], names: set[str]) -> set[str]:
    """`names` and every `$defs` name their definitions point at, at any depth."""
    reached = set(names)
    pending = list(names)
    while pending:
        for inner in _refs(defs.get(pending.pop())) - reached:
            reached.add(inner)
            pending.append(inner)
    return reached


def _without_unused_defs(schema: dict[str, Any]) -> dict[str, Any]:
    """Drop the `$defs` entries no kept property reaches: a hidden property's
    models would otherwise still be listed."""
    defs = schema.get("$defs")
    if not isinstance(defs, dict):
        return schema
    used = _reached(defs, _refs({k: v for k, v in schema.items() if k != "$defs"}))
    kept = {name: body for name, body in defs.items() if name in used}
    out = {k: v for k, v in schema.items() if k != "$defs"}
    if kept:
        out["$defs"] = kept
    return out


# ============================================================
# Compact schema profile
# ============================================================
#
# tools/list is a per-session tax paid by every connected client before it has done
# anything, and with the full profile much of it is outputSchema (which no MCP client
# we ship to reads), then prose descriptions and inputSchema. Names, argument names and
# short descriptions carry the invocation. The compact profile keeps exactly that: the
# first paragraph of the description, the argument tree with types / required / enum /
# bounds and a one-sentence field description, and no outputSchema. Selected per request
# (`?schema_profile=compact` on the MCP URL) or by default (LOOM_MCP_SCHEMA_PROFILE);
# the full profile is unchanged.

COMPACT_DESCRIPTION_MAX_CHARS = 280
COMPACT_FIELD_DESCRIPTION_MAX_CHARS = 120
# Schema keys that carry invocation meaning; everything else is dropped.
_COMPACT_KEEP_KEYS = frozenset(
    {
        "type",
        "properties",
        "required",
        "items",
        "enum",
        "const",
        "default",
        "anyOf",
        "oneOf",
        "allOf",
        "$ref",
        "$defs",
        "additionalProperties",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "format",
        "description",
    }
)


def _first_sentence(text: str, limit: int) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    kept = cut.rstrip() + "…"
    for sep in (". ", "; ", " — ", ", "):
        i = cut.rfind(sep)
        if i >= limit // 2:
            kept = cut[: i + (1 if sep == ". " else 0)].rstrip()
            break
    if kept.count("`") % 2 and not text.count("`") % 2:
        # The cut falls inside a code span, and half a span names half an identifier:
        # end before the span and the bracket around it.
        kept = kept[: kept.rfind("`")].rstrip(",;:—-/([ ") + "…"
    return kept


def _one_sentence(text: str, limit: int) -> str:
    """The first sentence only (field descriptions: what the argument IS;
    guidance about how to fill it belongs to the tool description)."""
    text = " ".join(text.split())
    i = text.find(". ")
    if i != -1:
        text = text[: i + 1]
    return _first_sentence(text, limit)


def compact_description(text: str) -> str:
    """First paragraph of a curated description, whitespace-collapsed, cut at a
    sentence boundary near COMPACT_DESCRIPTION_MAX_CHARS. A `WHAT:` prefix is
    kept as written (it is how several descriptions lead)."""
    if not text:
        return ""
    text = text.replace("**", "")
    lines = [ln.strip() for ln in text.strip().splitlines()]
    if lines and lines[0].startswith("WHAT:"):
        # Structured descriptions (WHAT / WHEN / WHEN NOT / ARGS): the WHAT
        # and WHEN lines carry the invocation; the rest is routing prose.
        keep = [ln for ln in lines if ln.startswith(("WHAT:", "WHEN:"))]
        return _first_sentence(" ".join(keep), COMPACT_DESCRIPTION_MAX_CHARS)
    para = text.strip().split("\n\n", 1)[0]
    return _first_sentence(para, COMPACT_DESCRIPTION_MAX_CHARS)


def compact_input_schema(schema: Any) -> Any:
    """Keep the argument tree and the constraints a caller needs to fill it;
    shorten per-field descriptions to one sentence; drop examples, titles and
    other prose-only keys."""
    if isinstance(schema, list):
        return [compact_input_schema(v) for v in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k not in _COMPACT_KEEP_KEYS:
            continue
        if k == "description":
            if isinstance(v, str) and v.strip():
                out[k] = _one_sentence(v, COMPACT_FIELD_DESCRIPTION_MAX_CHARS)
            continue
        if k in ("properties", "$defs") and isinstance(v, dict):
            out[k] = {name: compact_input_schema(sub) for name, sub in v.items()}
            continue
        out[k] = compact_input_schema(v)
    return out


def compact_descriptor(descriptor: dict[str, Any]) -> dict[str, Any]:
    """The compact projection of one tools/list entry: name, annotations,
    compact description, compact inputSchema, no outputSchema."""
    out: dict[str, Any] = {
        "name": descriptor["name"],
        "description": compact_description(str(descriptor.get("description") or "")),
        "inputSchema": compact_input_schema(descriptor.get("inputSchema") or {}),
    }
    if descriptor.get("annotations"):
        out["annotations"] = descriptor["annotations"]
    if descriptor.get("_meta"):
        out["_meta"] = descriptor["_meta"]
    return out


# ============================================================
# Schema profiles
# ============================================================
#
# standard — the default: the curated description and the
#            full inputSchema (every argument, every field description) with
#            no outputSchema. No client loom ships to reads outputSchema,
#            it is about a third of the full listing, and the listing is what
#            most sessions pay for (most MCP posts carry no tool call). Same
#            tool set, same descriptions, same arguments as `full`.
# full     — standard plus outputSchema, for a host that validates results
#            against it. Opt in per request with `?schema_profile=full` or
#            per deployment with LOOM_MCP_SCHEMA_PROFILE=full.
# compact  — first paragraph + argument tree only.
# plugin   — the compact shapes for a coding-agent plugin whose hooks carry the
#            routing: the listing is the same with or without the repository
#            header, and a toolset with a `coding` part lists its roster without
#            the tools its hooks and instructions make redundant
#            (`mcp_tools.plugin_listing`), declares no
#            resources and gets startup instructions of one paragraph.
#            Only a URL names it (`?schema_profile=plugin`); a server that does
#            not know the value answers with its default profile.
#            A plugin installed for one plane adds `?mode=memory` or `?mode=code`
#            (`plugin_profile`): a toolset with a `coding` part then lists that
#            plane alone, and its paragraph says that plane's sentence.
#            A plugin that asks no session for a first Loom call sends
#            `X-Loom-Tool-Loading: on-demand` (`loads_on_demand`): the listing
#            then marks no schema to load upfront, and the paragraph says
#            nothing about the code tools.

SCHEMA_PROFILES = ("standard", "full", "compact")
DEFAULT_SCHEMA_PROFILE = "standard"
PLUGIN_SCHEMA_PROFILE = "plugin"
# The plugin profile of a connection that lists one plane, by the URL's `?mode=`.
PLUGIN_PLANE_PROFILES = {"memory": "plugin-memory", "code": "plugin-code"}
PLUGIN_SCHEMA_PROFILES = (PLUGIN_SCHEMA_PROFILE, *PLUGIN_PLANE_PROFILES.values())


def names_plugin_profile(schema_profile: str | None) -> bool:
    """Whether a URL's profile, with its mode folded in (`plugin_profile`), is a
    coding-agent plugin's."""
    return str(schema_profile or "").lower() in PLUGIN_SCHEMA_PROFILES


# The request's `X-Loom-Tool-Loading: on-demand`. A plugin's headers helper sends it:
# nothing tells every session to call a Loom tool (its instruction block names the
# search for code the agent's own search misses and a task that names no file or
# symbol, and the pre-edit read for two or more definitions the agent can name; the
# pointers its prompt hook sends for a search answer ask for a search only when none
# fits), so a schema loaded upfront is read on every request of a session that rarely
# calls it.
_ON_DEMAND: ContextVar[bool] = ContextVar("loom_mcp_tool_loading_on_demand", default=False)


def set_tool_loading(value: object) -> None:
    """Publish the request's `X-Loom-Tool-Loading` header; any value but `on-demand`
    (none, a typo) leaves the listing's own loading."""
    _ON_DEMAND.set(str(value or "").strip().lower() == "on-demand")


def loads_on_demand(schema_profile: str | None) -> bool:
    """Whether this request asks a plugin connection to load every tool schema through
    the client's tool search. Only a plugin profile reads the header: the other
    profiles' instructions name their upfront tools whatever a client sends."""
    return _ON_DEMAND.get() and names_plugin_profile(schema_profile)


def plugin_profile(requested: str | None, mode: str | None) -> str | None:
    """The URL's `?schema_profile=` with a plugin connection's `?mode=` folded in, so
    every reader of the profile sees one value: `memory` and `code` name the profile
    that lists that plane alone, read as the plugin's hooks read the endpoint's `mode`:
    trimmed, in any case. Any other mode (`both`, a typo, none) and any other profile
    leave the value as the URL gave it. The one-plane names are not the URL's to give,
    so a plane has one spelling: a URL that gives one names no profile."""
    profile = str(requested or "").lower()
    if profile in PLUGIN_PLANE_PROFILES.values():
        return None
    if profile != PLUGIN_SCHEMA_PROFILE:
        return requested
    return PLUGIN_PLANE_PROFILES.get(str(mode or "").strip().lower(), requested)


def plugin_plane(schema_profile: str | None) -> str:
    """The plane a plugin connection's URL asks to list alone: `memory`, `code`, or ''
    for both, and for every other profile."""
    profile = str(schema_profile or "").lower()
    return next((p for p, name in PLUGIN_PLANE_PROFILES.items() if name == profile), "")


def resolve_schema_profile(requested: str | None, configured: str | None) -> str:
    default = str(configured or DEFAULT_SCHEMA_PROFILE).lower()
    if default not in SCHEMA_PROFILES:
        default = DEFAULT_SCHEMA_PROFILE
    profile = str(requested or default).lower()
    return profile if profile in (*SCHEMA_PROFILES, *PLUGIN_SCHEMA_PROFILES) else default


def compact_shapes(profile: str) -> bool:
    """Whether a resolved profile sends the compact descriptor shapes."""
    return profile in ("compact", *PLUGIN_SCHEMA_PROFILES)


def standard_descriptor(descriptor: dict[str, Any]) -> dict[str, Any]:
    """The default projection: everything but outputSchema."""
    return {k: v for k, v in descriptor.items() if k != "outputSchema"}


def _fenced_fields(node: Any) -> Iterator[Any]:
    """The schema of each field the MCP answer fences (`_FENCED_NAMES`) in `node`, at any
    depth."""
    if isinstance(node, list):
        for value in node:
            yield from _fenced_fields(value)
    elif isinstance(node, dict):
        for key, value in node.items():
            if key == "properties" and isinstance(value, dict):
                for name, sub in value.items():
                    if name in _FENCED_NAMES:
                        yield sub
                    else:
                        yield from _fenced_fields(sub)
            else:
                yield from _fenced_fields(value)


def _fence_lengths(schema: Any, fenced_defs: set[str], *, fenced: bool = False) -> Any:
    """`schema` with no `maxLength` on a field the MCP answer fences, at any depth
    (`_FENCED_NAMES`), nor on anything under one, the `$defs` it points at (`fenced_defs`)
    included, whose every string is fenced too: a fenced string runs longer than the text
    it holds. `fenced` is true inside such a field."""
    if isinstance(schema, list):
        return [_fence_lengths(v, fenced_defs, fenced=fenced) for v in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in ("properties", "$defs") and isinstance(value, dict):
            names = _FENCED_NAMES if key == "properties" else fenced_defs
            out[key] = {
                name: _fence_lengths(sub, fenced_defs, fenced=fenced or name in names)
                for name, sub in value.items()
            }
        elif not (fenced and key == "maxLength"):
            out[key] = _fence_lengths(value, fenced_defs, fenced=fenced)
    return out


def full_descriptor(descriptor: dict[str, Any]) -> dict[str, Any]:
    """The `full` projection: everything, its outputSchema bounding the length of no field
    the answer may fence (`_fence_lengths`), so a client that checks `structuredContent`
    against it accepts the fenced half (`lean_results.fence_structured`)."""
    schema = descriptor.get("outputSchema")
    if not isinstance(schema, dict):
        return descriptor
    defs = schema.get("$defs")
    fenced_defs = (
        _reached(defs, set().union(*map(_refs, _fenced_fields(schema))))
        if isinstance(defs, dict)
        else set()
    )
    return {**descriptor, "outputSchema": _fence_lengths(schema, fenced_defs)}


def apply_schema_profile(descriptors: list[dict[str, Any]], profile: str) -> list[dict[str, Any]]:
    if compact_shapes(profile):
        return [compact_descriptor(d) for d in descriptors]
    if profile == "full":
        return [full_descriptor(d) for d in descriptors]
    return [standard_descriptor(d) for d in descriptors]
