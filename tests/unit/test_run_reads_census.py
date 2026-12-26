"""Every content op records the namespaces its reply serves from as its run's reads
(`server.memory.app.run_reads.served_names`). An op is covered when its handler is
receipted (its receipts note each item's namespace), when the gate addresses it to the one
namespace its input names (`run_reads.addresses_one`), when it is addressed to none or to
more than one and its answer's items, the models it holds in a list, carry their
`namespace` (which the recorder then reads from the answer), or when
`run_reads_census.json` names the file whose handler notes them (`note_served`) or says
why its answer holds no item of a namespace. A listed op that no longer exists fails, and
so does a listed file that notes nothing. The census also names the file whose document
note records a served mirrored document as an item read (`note_served_item`).

A content op that is not `read_only` is either a write (`content_writes.WRITES`), whose
reply is served once it wrote with its run marked incomplete when the record fails, or a
read named under `reads`, which the record refuses then: an audited read or one above the
viewer role writes no more than its audit row."""

from __future__ import annotations

import dataclasses
import importlib
import json
import typing
from collections import abc
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from server.core import request_work
from server.core.label_scope import ItemRef
from server.memory.app.run_reads import addresses_one
from server.operations.content import returns_content
from server.operations.content_writes import WRITES
from server.operations.registry import ALL_OPERATIONS, OPERATIONS_BY_NAME

ROOT = Path(__file__).resolve().parents[2]
CENSUS = json.loads(Path(__file__).with_name("run_reads_census.json").read_text("utf-8"))


def _receipted(handler: Any) -> bool:
    seen: set[int] = set()
    while handler is not None and id(handler) not in seen:
        seen.add(id(handler))
        if getattr(handler, "__loom_receipted__", False):
            return True
        handler = getattr(handler, "__wrapped__", None)
    return False


# The containers whose models are an answer's items.
_CONTAINERS = (list, tuple, set, frozenset, dict, abc.Collection)


def _models(annotation: Any) -> list[tuple[type[BaseModel], bool]]:
    """The models a field's annotation names, each with whether it is reached through a
    container: an item of the answer."""
    out: list[tuple[type[BaseModel], bool]] = []
    stack: list[tuple[Any, bool]] = [(annotation, False)]
    while stack:
        a, item = stack.pop()
        if isinstance(a, type) and issubclass(a, BaseModel):
            out.append((a, item))
            continue
        origin = typing.get_origin(a)
        item = item or (isinstance(origin, type) and issubclass(origin, _CONTAINERS))
        stack.extend((arg, item) for arg in typing.get_args(a))
    return out


def _items_carry_namespace(
    model: type[BaseModel], item: bool = False, seen: set[tuple[type, bool]] | None = None
) -> bool:
    """Whether the answer's items carry their `namespace`, at any depth. A `namespace` of
    the answer itself, or of a model it holds outside a list, echoes the request's and
    names no item."""
    seen = set() if seen is None else seen
    if (model, item) in seen:
        return False
    seen.add((model, item))
    return any(
        (item and name == "namespace")
        or any(_items_carry_namespace(m, item or inner, seen) for m, inner in _models(f.annotation))
        for name, f in model.model_fields.items()
    )


def _notes(path: str) -> bool:
    return "request_work.note_served(" in (ROOT / path).read_text("utf-8")


def test_every_content_op_records_what_it_serves() -> None:
    uncovered = []
    for op in ALL_OPERATIONS:
        if not returns_content(op) or _receipted(op.handler) or addresses_one(op):
            continue
        # Addressed to none or to several: the recorder reads the answer when the handler
        # noted nothing.
        if _items_carry_namespace(op.output_model):
            continue
        if op.name in CENSUS["noted"] and _notes(CENSUS["noted"][op.name]):
            continue
        if CENSUS["serves_no_namespace"].get(op.name, "").strip():
            continue
        uncovered.append(op.name)
    assert not uncovered, (
        "these content ops record no namespace they serve from; note each with "
        f"request_work.note_served and list it in run_reads_census.json: {sorted(uncovered)}"
    )


def test_an_op_is_addressed_to_the_one_namespace_its_input_names_and_the_gate_checks() -> None:
    """The recorder takes the gate's namespace for what an op addressed to one serves.
    An op whose input names none, one that names more than one, one the gate checks on
    its row and one the gate does not check record what they serve by their handler's
    notes or their answer's items."""
    get = OPERATIONS_BY_NAME["memory.get"]
    assert addresses_one(get)
    assert not addresses_one(OPERATIONS_BY_NAME["erasure.export"])
    assert not addresses_one(OPERATIONS_BY_NAME["memory.search"])
    assert not addresses_one(dataclasses.replace(get, row_scoped=True))
    assert not addresses_one(dataclasses.replace(get, skip_namespace_authz=True))


def test_every_listed_file_notes_what_it_serves() -> None:
    silent = sorted(op for op, path in CENSUS["noted"].items() if not _notes(path))
    assert not silent, f"listed as noting, but their files call no note_served: {silent}"


def test_every_listed_op_exists() -> None:
    names = {op.name for op in ALL_OPERATIONS}
    listed = set(CENSUS["noted"]) | set(CENSUS["serves_no_namespace"])
    assert not listed - names, f"listed ops that no longer exist: {sorted(listed - names)}"


def test_every_content_op_that_is_not_read_only_is_a_write_or_a_read() -> None:
    """An unlisted op is refused as a read once it answered, so a write left out would tell
    its client to resend a write that landed."""
    reads = set(CENSUS["reads"])
    ops = {op.name for op in ALL_OPERATIONS if returns_content(op) and not op.read_only}
    unlisted = sorted(ops - WRITES - reads)
    assert not unlisted, (
        "list each in server/operations/content_writes.py when a call writes, else under "
        f"reads in run_reads_census.json: {unlisted}"
    )
    assert not WRITES & reads, f"listed as a write and a read: {sorted(WRITES & reads)}"
    stale = sorted((WRITES | reads) - ops)
    assert not stale, f"listed, but no content op that is not read_only: {stale}"


def test_the_receipt_wrapper_marks_its_handlers() -> None:
    receipted = [op.name for op in ALL_OPERATIONS if _receipted(op.handler)]
    assert "memory.search" in receipted and "memory.get" in receipted


def test_the_census_document_note_records_a_served_mirrored_document_as_an_item() -> None:
    """A document the receipted handlers note is an item read when its namespace is a
    mirror, and none in any other namespace."""
    module = importlib.import_module(CENSUS["item_note"].removesuffix(".py").replace("/", "."))
    mirror, uri = "acl-" + "ab" * 12, "https://docs.example.com/plan"
    with request_work.collect_served() as served:
        module.note_document(mirror, uri, revision=1)
        module.note_document("team", "https://docs.example.com/notes", revision=1)
    assert served.items == {ItemRef(mirror, uri)}
    assert served.namespaces == {mirror, "team"}
