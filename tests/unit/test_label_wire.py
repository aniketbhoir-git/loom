"""The wire shape of a write's label: each refusal is an existing code with its reason, the
MCP answer names only the fields MCP lists, and each label field is proven applied by
`label_checked`."""

from __future__ import annotations

from typing import get_args

import pytest

from server.core.errors import (
    CLASS_BY_CODE,
    DerivationPendingError,
    DerivationRequiredError,
    DerivationUnknownError,
    DerivedFromMirrorError,
    LabelTooWideError,
    LoomServerError,
    RunLabelUnavailableError,
)
from server.memory.app import labels
from server.memory.domain.labels import Refusal
from server.operations.applied_fields import APPLIED_FIELDS
from server.operations.registry import OPERATIONS_BY_NAME
from server.transport.mcp_refusals import refusal_body

MIRROR = "acl-0123456789abcdef01234567"


@pytest.mark.parametrize(
    ("error", "status", "code", "reason", "namespaces"),
    [
        (DerivationRequiredError("m"), 422, "VALIDATION_FAILED", "derivation_required", []),
        (
            DerivationRequiredError("m", namespaces=("r1",)),
            422,
            "VALIDATION_FAILED",
            "derivation_required",
            ["r1"],
        ),
        (DerivationUnknownError("m"), 422, "VALIDATION_FAILED", "derivation_unknown", []),
        (
            DerivedFromMirrorError("m", namespaces=(MIRROR,)),
            422,
            "VALIDATION_FAILED",
            "derived_from_mirror",
            [MIRROR],
        ),
        (
            LabelTooWideError("m", namespaces=("r1", "r2"), limit=16, cause="width"),
            422,
            "VALIDATION_FAILED",
            "label_too_wide",
            ["r1", "r2"],
        ),
        (DerivationPendingError("m"), 503, "BACKEND_UNAVAILABLE", "derivation_pending", None),
    ],
)
def test_each_refusal_is_an_existing_code_with_its_reason(
    error: LoomServerError, status: int, code: str, reason: str, namespaces: list[str] | None
) -> None:
    detail = error.to_detail()
    assert (error.status_code, detail["code"], detail["reason"]) == (status, code, reason)
    assert detail.get("namespaces") == namespaces
    # A reason on a code that exists, which its status classifies: no row of its own.
    assert not {code, reason.upper()} & set(CLASS_BY_CODE)


def test_only_an_unread_record_is_retryable() -> None:
    assert DerivationPendingError("m").headers() == {"Retry-After": "5"}
    assert "retryable" not in DerivationPendingError("m").to_detail()
    # A run that lost reads passes only from a new run: no wait, and no SDK resends it.
    lost = DerivationPendingError("m", run_incomplete=True)
    assert lost.headers() is None
    assert (lost.extra["retryable"], lost.extra["category"]) == (False, "configuration")
    # The hint served beside the message gives the message's own advice.
    assert labels.RUN_INCOMPLETE_TEXT.endswith(lost.to_detail()["next_step"])
    unread = RunLabelUnavailableError("m", cause="label_state")
    assert unread.headers() == {"Retry-After": "5"}
    assert (unread.extra["reason"], unread.extra["cause"]) == (
        "run_label_unavailable",
        "label_state",
    )
    wide = LabelTooWideError("m", namespaces=("r1",), limit=16, cause="width")
    assert wide.headers() is None
    assert (wide.extra["limit"], wide.extra["cause"]) == (16, "width")


def test_the_mcp_refusal_names_only_the_fields_mcp_lists() -> None:
    e = DerivationRequiredError(
        labels.DERIVATION_REQUIRED_TEXT.format(fields="derived_from, derived_from_run"),
        mcp_message=labels.DERIVATION_REQUIRED_MCP_TEXT,
    )
    said = e.to_detail()["message"]
    assert all(f in said for f in ("derived_from,", "derived_from_run", "labels"))
    body = refusal_body(e)
    assert body is not None
    assert body["message"] == labels.DERIVATION_REQUIRED_MCP_TEXT
    assert "derived_from" not in body["message"] and "labels" in body["message"]
    assert (body["code"], body["reason"], body["status"]) == (
        "VALIDATION_FAILED",
        "derivation_required",
        422,
    )
    unknown = refusal_body(DerivationUnknownError("why"))
    assert unknown is not None and unknown["message"] == "why"


def test_a_personal_agents_mcp_refusal_names_labels_alone() -> None:
    refusal = Refusal("derivation_required", setting="label_person_writes")
    refused = labels._derivation_refused(refusal, "derived_from_run")
    assert refused.to_detail()["message"] == labels.PERSONAL_AGENT_TEXT.format(
        fields="derived_from_run"
    )
    body = refusal_body(refused)
    assert body is not None
    assert body["message"] == labels.PERSONAL_AGENT_MCP_TEXT
    said = body["message"]
    assert "labels" in said and "derived_from" not in said and "X-Loom-Run-Id" not in said
    assert (body["reason"], body["setting"]) == ("derivation_required", "label_person_writes")


@pytest.mark.parametrize(
    "op",
    [
        "memory.set",
        "memory.pin",
        "knowledge.upsert",
        "working_memory.set",
        "working_memory.append",
        "working_memory.replace",
    ],
)
def test_the_label_fields_are_proven_by_label_checked(op: str) -> None:
    row = APPLIED_FIELDS[op]
    for name in ("derived_from_complete", "derived_from_run", "labels"):
        assert row[name] == "label_checked"
    model = OPERATIONS_BY_NAME[op].output_model
    assert "label_checked" in model.model_fields
    assert "label_unchecked_reason" not in model.model_fields


@pytest.mark.parametrize(
    ("toolset", "tool_name", "listed"),
    [
        ("core", "loom_memory_set", True),
        ("atomic", "loom_memory_set", True),
        ("coding", "loom_memory_set", False),
        ("atomic", "loom_working_memory_set", True),
        ("atomic", "loom_working_memory_append", True),
        ("coding", "loom_working_memory_set", False),
    ],
)
def test_mcp_lists_labels_alone_except_on_the_coding_tier(
    toolset: str, tool_name: str, listed: bool
) -> None:
    from tests.unit.test_mcp_listing_budget import _listing

    tool = next(t for t in _listing(toolset, False) if t["name"] == tool_name)
    props = tool["inputSchema"]["properties"]
    assert ("labels" in props) is listed
    assert not {"derived_from", "derived_from_run", "derived_from_complete"} & set(props)


def test_the_ops_that_take_label_fields_compute_the_label() -> None:
    labelled = {
        op.name: op.handler.__name__
        for op in OPERATIONS_BY_NAME.values()
        if "derived_from_run" in op.input_model.model_fields
        or "label_checked" in op.output_model.model_fields
    }
    # Each one's wire handler computes the label; none takes the fields and ignores them.
    assert labelled == {
        "memory.set": "handle_memory_set_op",
        "memory.pin": "handle_memory_pin_op",
        "knowledge.upsert": "handle_knowledge_upsert_op",
        "working_memory.set": "handle_working_memory_set_op",
        "working_memory.append": "handle_working_memory_append_op",
        "working_memory.replace": "handle_working_memory_replace_op",
        "knowledge.source.worker.put": "handle_knowledge_source_worker_put",
    }
    per_entry = {
        op.name
        for op in OPERATIONS_BY_NAME.values()
        if (entries := op.input_model.model_fields.get("entries")) is not None
        and any(
            "labels" in getattr(item, "model_fields", {}) for item in get_args(entries.annotation)
        )
    }
    assert per_entry == {
        "memory.bulk_set",
        "memory.import",
        "knowledge.bulk_add",
        "knowledge.source.worker.put_batch",
    }
    marked = {op.name for op in OPERATIONS_BY_NAME.values() if op.stores_content or op.ingest}
    assert set(labelled) | per_entry == marked


_ENTRY_LABELS = ("derived_from", "derived_from_complete", "derived_from_run", "labels")


@pytest.mark.parametrize(
    ("op", "fields"),
    [
        ("memory.bulk_set", _ENTRY_LABELS),
        ("memory.import", _ENTRY_LABELS),
        # An entry's `derived_from` is a link a release behind applies too (`sources_linked`).
        ("knowledge.bulk_add", _ENTRY_LABELS[1:]),
    ],
)
def test_each_entrys_label_fields_are_proven_by_labels_applied(
    op: str, fields: tuple[str, ...]
) -> None:
    """Fails when a bulk entry's label field names another proof, or none: a server a
    release behind drops it unnamed and stores the entry unlabelled, so an entry that cites
    only a run, or only declares itself complete, would raise nothing."""
    row = APPLIED_FIELDS[op]
    assert {name: row[f"entries[].{name}"] for name in fields} == dict.fromkeys(
        fields, "labels_applied"
    )
    assert "labels_applied" in OPERATIONS_BY_NAME[op].output_model.model_fields
