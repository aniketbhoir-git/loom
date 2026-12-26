"""The hit lists of a search reply as the call asks them shaped: projected to the fields it
names (`fields`) and rendered as tables (`format: "table"`). Pure: no I/O.

The transport shapes a reply last, after it fitted the reply to its budget and committed
the receipts of what it kept, so a receipt, a parked ref and the fit read each hit whole;
the fit measures the shaped reply and each fitted list as it is sent (`list_form`), so the
budget bounds what is sent.

A projection keeps the named fields of each hit, the ones that address it, per section,
the class the prompt fence reads, its audience label, the linked items `expand` adds and
the rest of a document hit's label (`PROJECTION_ALWAYS`). A table puts, beside each list
of hits, `columns` (the hits' fields in first-seen order, an object of scalars split into
one `<field>.<key>` column per key unless its writer chose its keys), `rows` (one array
per hit, null where the hit lacks the field) and `constants` (the columns present and
equal on every hit of a list of several, left out of `rows`), and drops the list itself,
so no empty list beside `rows` reads as no hits. An empty list stays `[]`.
Every other field of the reply, coverage and the cut among them, stays as it is. It is
`live.query`'s table form (`server.live.domain.formats`), with a value equal only to
another of its own type, so `1`, `1.0` and `true` stay apart; its `columns` are names
alone, since a hit's fields declare no type. The prompt fence reads a table's rows as the
hits they stand for (`prompt_fence.fence_untrusted`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Collection, Iterable, Mapping
from types import MappingProxyType
from typing import Any, Final

from server.core.read_envelope import lists_at, with_values
from server.memory.domain import prompt_fence
from server.operations.read_projection import project
from server.transport.reply_budget import Measure, without

# The fields every hit of a section keeps under `fields`: its address, the namespace that
# holds it, its ref and the read that opens it, each where the hit has it; its
# `source_class`, by which the prompt fence tells the text of a hit copied from outside
# Loom or read live (`prompt_fence.fence_untrusted`); its `audience_label`, by which a
# client checks who may see it before it repeats it; a knowledge hit's linked items and
# their cut, which only `expand` adds, as `knowledge.get` keeps its `graph`; and the rest
# of a document hit's information-flow label, as `knowledge.get` keeps a document's
# (`read_projection.FETCH_ALWAYS`). A memory hit that is a person's private note says so.
_HIT_ALWAYS: Final = frozenset({"namespace", "source_class", "audience_label"})
PROJECTION_ALWAYS: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        "knowledge": _HIT_ALWAYS
        | {"source_uri", "ref", "next", "linked", "linked_cut", "machine_authored", "_meta"},
        "catalog": _HIT_ALWAYS | {"source_uri", "ref", "next", "type", "name"},
        "memory": _HIT_ALWAYS | {"memory_key", "next", "private", "private_to"},
        "conversations": _HIT_ALWAYS | {"ref", "next"},
        # A tracker record: its kind and number in its tracker namespace, and its link.
        "tracker": _HIT_ALWAYS | {"kind", "number", "url"},
        # A connected source's result: its id and link there, and the source it came from.
        "live": _HIT_ALWAYS | {"id", "url", "source"},
    }
)
# The hit lists of each op whose reply is shaped, by path, each with its section.
HIT_LISTS: Final[Mapping[str, Mapping[str, str]]] = MappingProxyType(
    {
        "knowledge.search": {"results": "knowledge", "live.results": "live"},
        "search.query": {
            f"{section}.results": section
            for section in ("memory", "knowledge", "conversations", "tracker", "catalog", "live")
        },
    }
)

# The lists projected as a section's hits and never made a table, which would take the place
# of the `columns` and `rows` of the section's own.
PROJECTED_ONLY: Final[Mapping[str, Mapping[str, str]]] = MappingProxyType(
    {"search.query": {"memory.private_results": "memory"}}
)


def project_items(
    payload: dict[str, Any], lists: Mapping[str, str], fields: Collection[str]
) -> dict[str, Any]:
    """`payload` with each hit of the list at each path of `lists` holding only `fields`
    and its section's `PROJECTION_ALWAYS`, in its own order; dicts are copied on the way."""
    named = frozenset(fields)
    return with_values(
        payload,
        {
            path: _projected(items, named | PROJECTION_ALWAYS[lists[path]])
            for path, items in lists_at(payload, list(lists))
        },
    )


def tabulate_items(payload: dict[str, Any], paths: Iterable[str]) -> dict[str, Any]:
    """`payload` with each non-empty list of objects at `paths` replaced by its table,
    beside where the list was."""
    tables = {
        path: _table(items)
        for path, items in lists_at(payload, list(paths))
        if items and all(isinstance(i, dict) for i in items)
    }
    if not tables:
        return payload
    cells: dict[str, Any] = {}
    for path, table in tables.items():
        parent, dot, _ = path.rpartition(".")
        cells.update((f"{parent}{dot}{key}", value) for key, value in table.items())
    return without(with_values(payload, cells), list(tables))


def shaped(payload: Any, op: str, input_obj: Any) -> Any:
    """`payload`, a reply of `op` to `input_obj`, with its hit lists projected and
    tabulated as the input asks; `payload` itself when it asks neither."""
    lists, fields, table = _asked(op, input_obj)
    if lists is None or not isinstance(payload, dict):
        return payload
    if fields:
        payload = project_items(payload, {**lists, **PROJECTED_ONLY.get(op, {})}, fields)
    if table:
        payload = tabulate_items(payload, lists)
    return payload


def shaped_measure(measure: Measure, op: str, input_obj: Any) -> Measure:
    """`measure` taken of the reply as `shaped` sends it, each fitted list measured as it
    is sent (`list_form`); `measure` itself when the input asks no shape."""
    form = list_form(op, input_obj)
    if form is None:
        return measure
    return dataclasses.replace(
        measure, whole=lambda payload: measure.whole(shaped(payload, op, input_obj)), form=form
    )


def list_form(
    op: str, input_obj: Any, *, whole_hits: bool = False
) -> Callable[[str, list[Any]], tuple[Any, list[Any]]] | None:
    """How a hit list of `op`'s reply to `input_obj` is sent (`Measure.form`): from its
    path and hits, what the list sends once while it keeps a hit (a table's columns and
    constants, None for nothing) and each hit's form (its projection, under a table its
    row's cells). None when the input asks no shape, or when `whole_hits` leaves nothing
    to add. The table is the whole list's: the fit's measure of the reply settles the
    columns and constants of the hits it keeps.

    `whole_hits` gives each hit whole, for a reply whose text block prints each hit from
    the hit whole (`loom_search`'s summary): the whole hit bounds its text lines and its
    shaped form alike, so the fit's first estimate of the hits that fit holds whichever
    block binds."""
    lists, fields, table = _asked(op, input_obj)
    if lists is None or not (table or (fields and not whole_hits)):
        return None
    named = frozenset(fields or ())
    beside = PROJECTED_ONLY.get(op, {})

    def form(path: str, items: list[Any]) -> tuple[Any, list[Any]]:
        sent = items
        section = lists.get(path) or beside.get(path)
        if fields and section is not None:
            sent = _projected(items, named | PROJECTION_ALWAYS[section])
        # `shaped` makes a table of the op's hit lists alone (`tabulate_items`).
        tabled = table and path in lists
        if not (tabled and sent and all(isinstance(item, dict) for item in sent)):
            return None, items if whole_hits else sent
        cells = _table(sent)
        head = {"columns": cells["columns"], "constants": cells["constants"]}
        return head, items if whole_hits else cells["rows"]

    return form


def _asked(op: str, input_obj: Any) -> tuple[Mapping[str, str] | None, list[str] | None, bool]:
    """The hit lists of `op` and the fields and table `input_obj` asks for them."""
    return (
        HIT_LISTS.get(op),
        getattr(input_obj, "fields", None),
        getattr(input_obj, "format", None) == "table",
    )


def _projected(items: list[Any], keep: frozenset[str]) -> list[Any]:
    """Each of `items` holding only its `keep` fields (`read_projection.project`)."""
    return [project(item, keep) if isinstance(item, dict) else item for item in items]


def _table(items: list[dict[str, Any]]) -> dict[str, Any]:
    """`columns`, `rows` and `constants` of `items`."""
    split = _split_fields(items)
    cells = [_cells(item, split) for item in items]
    columns = list(dict.fromkeys(c for row in cells for c in row))
    first = cells[0]
    constants = (
        {
            c: first[c]
            for c in columns
            if all(
                c in row and type(row[c]) is type(first[c]) and row[c] == first[c] for row in cells
            )
        }
        if len(items) > 1
        else {}
    )
    kept = [c for c in columns if c not in constants]
    return {
        "columns": kept,
        "rows": [[row.get(c) for c in kept] for row in cells],
        "constants": constants,
    }


def _split_fields(items: list[dict[str, Any]]) -> frozenset[str]:
    """The fields split into one column per key: those whose every value but a null or an
    empty object is an object of scalars, and at least one is. Never a field whose keys
    its writer chose (`prompt_fence.UNTRUSTED_KEYED_FIELDS`): `columns` hold only names
    Loom gives, and the fence reads such keys in the field's cell."""
    split: dict[str, bool] = {}
    for item in items:
        for key, value in item.items():
            if value is None or value == {} or key in prompt_fence.UNTRUSTED_KEYED_FIELDS:
                continue
            scalars = isinstance(value, dict) and all(_scalar(v) for v in value.values())
            split[key] = split.get(key, True) and scalars
    return frozenset(key for key, scalars in split.items() if scalars)


def _cells(item: dict[str, Any], split: frozenset[str]) -> dict[str, Any]:
    """`item` as its row's cells by column: a split field as one cell per key."""
    out: dict[str, Any] = {}
    for key, value in item.items():
        if key in split and isinstance(value, dict):
            out.update((f"{key}.{sub}", v) for sub, v in value.items())
        elif key not in split:
            out[key] = value
    return out


def _scalar(value: Any) -> bool:
    return not isinstance(value, (dict, list))


__all__ = [
    "HIT_LISTS",
    "PROJECTED_ONLY",
    "PROJECTION_ALWAYS",
    "list_form",
    "project_items",
    "shaped",
    "shaped_measure",
    "tabulate_items",
]
