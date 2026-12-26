"""Every option of a typed read tool on a `context` listing is listed or hidden.

Each typed tool lists a fixed set of options (`CONTEXT_FIXED_SETS`); every other option
of its op is on the tool's hidden list (`CONTEXT_HIDDEN`), and so is each item field
`CONTEXT_HIDDEN_ITEM_FIELDS` names, documented in docs/reference/mcp.md and served when
sent. A field added to an op's input in neither list fails here, by name, and so does a
hidden option or item field the reference does not table.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from server.operations.arguments import IDENTITY_KEYS
from server.operations.registry import OPERATIONS_BY_NAME
from server.operations.toolsets import _MCP_CONTEXT_OPS
from server.settings import settings
from server.transport import arg_check
from server.transport import mcp_tools as mt
from server.transport.mcp_context import (
    CONTEXT_BARE_OBJECTS,
    CONTEXT_FIXED_SETS,
    CONTEXT_HIDDEN,
    CONTEXT_HIDDEN_ITEM_FIELDS,
)
from server.transport.mcp_descriptions import CONTEXT_FIELD_DESCRIPTIONS
from tests.unit._docs_tables import table

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "docs" / "reference" / "mcp.md"

# Each typed tool of the `context` roster, by its tool name, and its op's input model.
MODELS: dict[str, type[BaseModel]] = {
    OPERATIONS_BY_NAME[name].mcp_tool_name: OPERATIONS_BY_NAME[name].input_model
    for name in _MCP_CONTEXT_OPS
}


def _options(tool: str) -> set[str]:
    """The options of a tool's op: its input fields less the identity the server fills."""
    return set(MODELS[tool].model_fields) - IDENTITY_KEYS


def _hidden_item_fields(tool: str) -> set[str]:
    """The item fields a tool's listing hides, as the reference names them:
    `<option>[].<field>`."""
    by_option = CONTEXT_HIDDEN_ITEM_FIELDS.get(tool, {})
    return {f"{option}[].{field}" for option, fields in by_option.items() for field in fields}


def test_every_typed_tool_of_the_roster_has_its_lists() -> None:
    assert set(CONTEXT_FIXED_SETS) == set(MODELS) == set(CONTEXT_HIDDEN)


@pytest.mark.parametrize("tool", sorted(MODELS))
def test_every_option_is_listed_or_hidden(tool: str) -> None:
    """Fails naming an option of the op's input that is in neither list, or in both."""
    fixed, hidden = set(CONTEXT_FIXED_SETS[tool]), CONTEXT_HIDDEN[tool]
    assert not fixed & hidden, f"{tool}: listed and hidden: {sorted(fixed & hidden)}"
    unplaced = sorted(_options(tool) - fixed - hidden)
    assert not unplaced, f"{tool}: options in neither list: {unplaced}"


@pytest.mark.parametrize("tool", sorted(MODELS))
def test_every_listed_or_hidden_option_is_a_field(tool: str) -> None:
    """A listed or hidden name is always one of the op's fields: the page never tables an
    option the op would ignore."""
    fields = set(MODELS[tool].model_fields)
    assert set(CONTEXT_FIXED_SETS[tool]) <= fields, sorted(set(CONTEXT_FIXED_SETS[tool]) - fields)
    assert CONTEXT_HIDDEN[tool] <= fields, sorted(CONTEXT_HIDDEN[tool] - fields)
    assert len(set(CONTEXT_FIXED_SETS[tool])) == len(CONTEXT_FIXED_SETS[tool]), tool


@pytest.mark.parametrize("tool", sorted(MODELS))
def test_each_option_is_tabled_in_the_reference(tool: str) -> None:
    """The reference tables each option the op takes, listed or hidden, and each hidden
    item field, as the lists place them, and no other name."""
    rows = table(REFERENCE, f"#### `{tool}` on `context`", ["Option", "Listed", "Does"])
    option = re.compile(r"`(\w+(?:\[\]\.\w+)?)`")
    tabled = {option.fullmatch(row["Option"]).group(1): row["Listed"] for row in rows}
    expected = dict.fromkeys(CONTEXT_FIXED_SETS[tool], "yes")
    expected |= {name: "hidden" for name in CONTEXT_HIDDEN[tool] | _hidden_item_fields(tool)}
    assert tabled == expected


def test_each_listed_option_has_one_short_sentence() -> None:
    """One sentence each, whole in the compact profile's 120 characters, for every option
    a context listing shows, and for no other."""
    listed = {(tool, name) for tool, names in CONTEXT_FIXED_SETS.items() for name in names}
    assert set(CONTEXT_FIELD_DESCRIPTIONS) == listed
    for key, text in CONTEXT_FIELD_DESCRIPTIONS.items():
        assert len(text) <= 120 and text.endswith(".") and "\n" not in text, key
        assert ". " not in text, f"{key}: more than one sentence"


def _context_listing(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
    monkeypatch.setattr(settings, "mcp_toolset", "core")
    return {d["name"]: d for d in asyncio.run(mt._tools_descriptor(toolset="context"))}


def test_the_listing_shows_the_fixed_sets_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each typed tool's schema holds the options of its fixed set, in that order, with
    their context sentence, `revision` included although other listings hide it, and the
    model's bounds (`top_k`'s maximum)."""
    tools = _context_listing(monkeypatch)
    for tool, names in CONTEXT_FIXED_SETS.items():
        props = tools[tool]["inputSchema"]["properties"]
        assert list(props) == list(names), tool
        for name, prop in props.items():
            assert prop["description"] == CONTEXT_FIELD_DESCRIPTIONS[(tool, name)]
            assert "x-mcp-hidden" not in prop, (tool, name)
    assert "revision" in tools["loom_fetch"]["inputSchema"]["properties"]
    top_k = tools["loom_search"]["inputSchema"]["properties"]["top_k"]
    model_top_k = MODELS["loom_search"].model_json_schema()["properties"]["top_k"]
    assert (top_k["minimum"], top_k["maximum"]) == (model_top_k["minimum"], model_top_k["maximum"])
    assert tools["loom_search"]["inputSchema"]["required"] == ["query"]
    assert "required" not in tools["loom_fetch"]["inputSchema"]


@pytest.mark.parametrize(
    ("op_name", "arguments"),
    [
        (
            "search.query",
            {"query": "q", "dedupe": False, "literal": "auto", "expand": {"links": {}}},
        ),
        ("knowledge.get", {"source_uri": "doc.md", "include_superseded": True}),
        (
            "live.query",
            {
                "calls": [{"op": "acme/metrics/requests"}],
                "handle_ttl_s": 600,
                "deadline_ms": 5000,
                "max_age_s": 0,
            },
        ),
    ],
)
def test_a_hidden_option_is_served_when_sent(op_name: str, arguments: dict[str, Any]) -> None:
    """The op reads a hidden option: none of them is answered in `ignored_args`."""
    op = OPERATIONS_BY_NAME[op_name]
    hidden = set(arguments) & CONTEXT_HIDDEN[op.mcp_tool_name]
    assert hidden
    assert arg_check.ignored_block(op, {"org": "o", "namespace": "n", **arguments}) == {}


def test_loom_query_hides_the_ad_hoc_statement_of_a_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call of `loom_query` lists every field of the op's call but an ad hoc statement's
    `source` and `sql`, which are hidden and served when sent: the call drops its closed
    mark, so a client that checks it against the listing still sends them. Neither the
    tool nor a call requires a field: the tool takes `calls` or `handle`, and a call `op`,
    or `source` with `sql`."""
    from server.live.api.models import LiveCallIn, LiveQueryInput

    hidden = CONTEXT_HIDDEN_ITEM_FIELDS["loom_query"]["calls"]
    assert hidden == {"source", "sql"} and hidden <= set(LiveCallIn.model_fields)
    schema = _context_listing(monkeypatch)["loom_query"]["inputSchema"]
    call = schema["$defs"]["LiveCallIn"]
    assert list(call["properties"]) == [f for f in LiveCallIn.model_fields if f not in hidden]
    assert "additionalProperties" not in call
    assert "required" not in call
    assert "required" not in schema
    sent = LiveQueryInput.model_validate(
        {"org": "o", "calls": [{"source": "acme/metrics", "sql": "SELECT 1"}]}
    )
    assert sent.calls is not None and sent.calls[0].sql == "SELECT 1"


def test_no_description_names_a_hidden_option(monkeypatch: pytest.MonkeyPatch) -> None:
    """A typed tool's description on a `context` listing names none of the options or
    item fields its listing hides."""
    tools = _context_listing(monkeypatch)
    for tool in MODELS:
        by_option = CONTEXT_HIDDEN_ITEM_FIELDS.get(tool, {})
        hidden = CONTEXT_HIDDEN[tool].union(*by_option.values())
        named = sorted(name for name in hidden if f"`{name}`" in tools[tool]["description"])
        assert not named, f"{tool}: {named}"


def test_links_is_listed_as_an_object_whose_sentence_names_its_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`loom_fetch` lists `links` as an object alone, its sentence naming the options an
    agent picks; every nested option is read when sent, `authority` among them."""
    assert ("loom_fetch", "links") in CONTEXT_BARE_OBJECTS
    tools = _context_listing(monkeypatch)
    schema = tools["loom_fetch"]["inputSchema"]
    links = schema["properties"]["links"]
    assert links == {
        "type": "object",
        "description": CONTEXT_FIELD_DESCRIPTIONS[("loom_fetch", "links")],
    }
    assert "LinksRequest" not in schema.get("$defs", {})
    for name in ("depth", "relations", "direction", "limit"):
        assert name in links["description"]
    sent = {
        "source_uri": "doc.md",
        "links": {
            "relations": ["fixes"],
            "direction": "out",
            "depth": 2,
            "limit": 5,
            "cursor": "c" * 40,
            "authority": "all",
            "as_of": "2026-01-01T00:00Z",
        },
    }
    op = OPERATIONS_BY_NAME["knowledge.get"]
    assert arg_check.ignored_block(op, {"org": "o", "namespace": "n", **sent}) == {}
    read = op.input_model.model_validate({"org": "o", "namespace": "n", **sent})
    assert read.links is not None and read.links.authority == "all" and read.links.as_of
    assert (read.links.depth, read.links.limit, read.links.cursor) == (2, 5, "c" * 40)


def test_the_link_filters_are_listed_as_objects_whose_sentences_name_their_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`loom_search` lists `linked_to` and `not_linked` as objects alone, each sentence
    naming the options an agent picks; `authority`, which neither lists, is read when
    sent."""
    tools = _context_listing(monkeypatch)
    schema = tools["loom_search"]["inputSchema"]
    named = {
        "linked_to": ("address", "namespace", "relations", "direction"),
        "not_linked": ("relations", "direction"),
    }
    for field, options in named.items():
        assert ("loom_search", field) in CONTEXT_BARE_OBJECTS
        listed = schema["properties"][field]
        assert listed == {
            "type": "object",
            "description": CONTEXT_FIELD_DESCRIPTIONS[("loom_search", field)],
        }
        for name in options:
            assert name in listed["description"]
        assert "authority" not in listed["description"]
    assert not {"LinkedTo", "NotLinked"} & set(schema.get("$defs", {}))
    op = OPERATIONS_BY_NAME["search.query"]
    for field, value in (
        ("linked_to", {"address": "issues/1.md", "authority": "all"}),
        ("not_linked", {"relations": ["fixes"], "direction": "in", "authority": "all"}),
    ):
        sent = {"org": "o", "namespace": "n", "query": "deploy", field: value}
        assert arg_check.ignored_block(op, sent) == {}
        assert getattr(op.input_model.model_validate(sent), field).authority == "all"
