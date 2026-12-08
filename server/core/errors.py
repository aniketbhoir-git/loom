"""Server-side error taxonomy.

Mirrors the SDK's exception hierarchy at `sdk/python/loom/errors.py`: every
server `code` is a class the SDK deserializes via `errors.from_response`.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, get_args

if TYPE_CHECKING:
    from fastapi import FastAPI


class LoomServerError(Exception):
    """Base class. Subclasses set `code` (matches the SDK's `ERROR_CODES`)
    and `status_code`."""

    code: str = "INTERNAL_ERROR"
    status_code: int = 500

    def __init__(self, message: str = "", **extra: Any) -> None:
        super().__init__(message)
        self.message = message
        self.extra: dict[str, Any] = extra

    def to_detail(self) -> dict[str, Any]:
        d: dict[str, Any] = {"code": self.code, "message": self.message}
        d.update(self.extra)
        return d

    def headers(self) -> dict[str, str] | None:
        """The retry hint on the standard header too, for any client or proxy."""
        hint = self.extra.get("retry_after_s")
        return {"Retry-After": str(hint)} if hint is not None else None


class ValidationError(LoomServerError):
    code = "VALIDATION_FAILED"
    status_code = 422


class VectorInputTooLargeError(ValidationError):
    """422 — an entity filter exceeds 64 raw names, or its canonical aliases or
    summary seeds exceed 256 distinct names. Narrow the query or filter; entity
    names are never truncated."""

    code = "VECTOR_INPUT_TOO_LARGE"
    status_code = 422


class BadConfigError(ValidationError):
    """422 — a document source's config or items it cannot use, or a change it cannot
    make; the message, Loom's own, names what to fix."""

    code = "BAD_CONFIG"
    status_code = 422


class KnownAsOfInFutureError(ValidationError):
    """422 — a read of the past names a record time later than now by more than the
    clock tolerance; the message names the field. Send an instant at or before now."""

    code = "KNOWN_AS_OF_IN_FUTURE"
    status_code = 422


class AsOfAmbiguousError(ValidationError):
    """422 — a read of the past names its record time twice: `known_as_of` with
    `as_of_basis="knowledge_time"`, or `version` with `known_as_of` or `as_of`. The
    message names the fields and what to send instead."""

    code = "AS_OF_AMBIGUOUS"
    status_code = 422


class DateRangeEmptyError(ValidationError):
    """422 — a read names `until` earlier than `since`, a date range that holds no
    document: swap the two bounds."""

    code = "DATE_RANGE_EMPTY"
    status_code = 422


class PastTimeUnsupportedError(ValidationError):
    """422 — the request carries a time field (`known_as_of`, `as_of`, `as_of_basis`) the
    op cannot honour, or combines one with an argument that only today's state answers.
    The message names the field and the op. Nothing was read at another time."""

    code = "PAST_TIME_UNSUPPORTED"
    status_code = 422


class OrderRecentNeedsLexicalError(ValidationError):
    """422 — a `knowledge.search` asks for `order: "recent"` in a mode with a vector
    leg: set `search_mode` to `"lexical"`."""

    code = "ORDER_RECENT_NEEDS_LEXICAL"
    status_code = 422


class OrderRecentNoRerankError(ValidationError):
    """422 — a `knowledge.search` asks for `order: "recent"` with a reranker or with
    `narrow_spans`: leave both out, or send `order: "relevance"`."""

    code = "ORDER_RECENT_NO_RERANK"
    status_code = 422


class OrderRecentNeedsAWordError(ValidationError):
    """422 — a `knowledge.search` asks for `order: "recent"` with a query that holds no
    word to match: add one, or read documents by date with `knowledge.list`."""

    code = "ORDER_RECENT_NEEDS_A_WORD"
    status_code = 422


class CursorInvalidError(ValidationError):
    """422 — the `cursor` of a `knowledge.search` cannot be read as one this op issued:
    start again without a cursor."""

    code = "CURSOR_INVALID"
    status_code = 422


class CursorVersionUnknownError(ValidationError):
    """422 — the `cursor` of a `knowledge.search` was issued in a form this build does
    not read: start again without a cursor."""

    code = "CURSOR_VERSION_UNKNOWN"
    status_code = 422


class CursorFiltersChangedError(ValidationError):
    """422 — the `cursor` of a `knowledge.search` was issued for another query or other
    filters: send the ones it was made with, or start again without it."""

    code = "CURSOR_FILTERS_CHANGED"
    status_code = 422


class CursorNeedsOrderRecentError(ValidationError):
    """422 — a `knowledge.search` sends a `cursor` without `order: "recent"`: only a
    search ordered by date is paged."""

    code = "CURSOR_NEEDS_ORDER_RECENT"
    status_code = 422


class CursorOrderChangedError(ValidationError):
    """422 — the `cursor` of a `knowledge.list` was issued under the other `order`: start
    again without a cursor to change the order."""

    code = "CURSOR_ORDER_CHANGED"
    status_code = 422


class AuthInsufficientError(LoomServerError, PermissionError):
    """A public 403 that remains catchable as ``PermissionError`` internally.

    Domain callers handle authorization failures as ``PermissionError``
    while the transport receives the stable structured error code. A knowledge report
    or a correction answers it when the directory ties the token to two accounts: the
    record needs one person. `knowledge.corrections.checkpoint` and
    `knowledge.corrections.close` answer it to an admin of the namespace who did not open
    the correction: its opener records the stages and the result.
    """

    code = "AUTH_INSUFFICIENT"
    status_code = 403


class SessionProtectionRequiredError(LoomServerError):
    """409 — session-content operations need the client's protection promise; a protection
    proof that could not be read answers 503 `BACKEND_UNAVAILABLE` instead."""

    code = "SESSION_PROTECTION_REQUIRED"
    status_code = 409

    def __init__(self) -> None:
        super().__init__("This operation requires a client that protects session content")


class IdentityIncompleteError(LoomServerError):
    """A scoped token was presented without org+namespace in the request
    body. NOT a permissions failure — the token may be perfectly
    authorized; the request just didn't say for which namespace. Distinct
    from AUTH_INSUFFICIENT (403) so callers stop chasing their token when
    the real fix is 'put org/namespace in the body'."""

    code = "IDENTITY_INCOMPLETE"
    status_code = 400


class NotFoundError(LoomServerError):
    code = "RESOURCE_NOT_FOUND"
    status_code = 404


class UnknownBranchError(LoomServerError):
    """404 — a code call named `<repository>@<branch>` and the repository indexes no such
    branch the caller can read. `branches` lists the ones the caller can read; retry
    with one of them."""

    code = "UNKNOWN_BRANCH"
    status_code = 404

    def __init__(
        self,
        message: str = "",
        *,
        repository: str = "",
        branch: str = "",
        branches: list[str] | None = None,
    ) -> None:
        super().__init__(message, repository=repository, branch=branch, branches=branches or [])


class PreconditionFailedError(LoomServerError):
    """409 — `if_match_sha256` mismatch, a stale `approved_sha256`, an erasure that
    landed while a `namespace.restore` ran, or a copy rule saved with another source or
    past the 100 its namespace holds. A mismatch returns the live hash so the caller can
    retry without a separate read; for `approved_sha256`, show the current text again
    and approve that, never resend the returned hash unseen. An allow of two definitions
    (`conflicts.resolve`) returns the second one's live hash as `peer_current_sha256`. A
    copy rule's refusal carries no hash: delete the rule and save another, or delete a
    rule first. A category register's refusal carries no hash: list the categories again.
    `knowledge.corrections.open` answers it with `reason:
    "attempts_exhausted"` once one opener's input set has had 20 attempts: open a
    correction on another set of inputs. `knowledge.corrections.cancel` answers it with
    `reason: "state"` and the `state` of a correction that is closed: only an open
    correction is cancelled. `knowledge.corrections.checkpoint` and
    `knowledge.corrections.close` answer it with `reason: "state"` and the `state` of a
    correction that is not open, a closed one's `result` beside it: open the same inputs
    again for the next attempt. A checkpoint also answers it with `reason:
    "stage_differs"` when the stage's name is stored with other content: record the
    stage under another name. `namespace.join` answers it with `reason: "no_admin"` for
    a request on a restricted namespace with no admin, which nobody could approve: ask
    again once the namespace has an admin."""

    code = "PRECONDITION_FAILED"
    status_code = 409

    def __init__(
        self,
        message: str = "",
        *,
        current_sha256: str = "",
        peer_current_sha256: str | None = None,
        **extra: Any,
    ) -> None:
        super().__init__(message, current_sha256=current_sha256, **extra)
        if peer_current_sha256 is not None:
            self.extra["peer_current_sha256"] = peer_current_sha256


class ChecksRequiredError(LoomServerError):
    """409 — a write holds new served text under a memory key a required regression suite
    covers, and the suite holds no satisfied checks for that exact text at its current
    revision. Nothing was written. `held` lists up to 50 held keys in batch order, each
    with `memory_key`, `suite`, `revision`, `state`, the deciding set's `passed`, `failed`
    and `unavailable` cases, and `content_sha256`, the hash results are recorded under;
    `held_total` counts every held key. An administrator of the namespace records passing
    results for each hash with `knowledge.suites.submit_results`; the same write then
    succeeds. A token narrowed below the namespace reads `state` as '' and no counts.
    `content_sha256` is '' for a row graded `high` whose value the request did not carry:
    read the row with `memory.get_by_id` for its hash, or, when a restore is refused, the
    key's newest version with `memory.history`. Resending the write alone changes
    nothing."""

    code = "CHECKS_REQUIRED"
    status_code = 409
    # The entries `detail.held` serves; the error keeps every one in `held`.
    WIRE_MAX = 50
    # The read the message names for the hash of a `high` row the request did not carry.
    # A restore's key holds no live row, so `memory.get_by_id` answers nothing for it.
    LIVE_ROW_READ = "the row with memory.get_by_id"
    DELETED_ROW_READ = "the key's newest version with memory.history"

    def __init__(self, held: Sequence[Any], *, narrowed: bool = False) -> None:
        super().__init__("")
        # Each entry answers `wire(narrowed=..., value_carried=...)` with its served shape
        # (`server.memory.domain.suite_gate.Held`).
        self.held = list(held)
        self.narrowed = narrowed
        self.value_carried = False
        self.hash_read = self.LIVE_ROW_READ
        self._render()

    def mark_value_carried(self, carried: bool = True) -> ChecksRequiredError:
        """Say whether the request carried the held values, which decides whether the
        hash of a row graded `high` is served. Returns the error, to raise."""
        self.value_carried = carried
        self._render()
        return self

    def mark_hash_read(self, read: str) -> ChecksRequiredError:
        """Name the read that serves the hash of a held `high` row, as the message
        words it (`LIVE_ROW_READ` unless told). Returns the error, to raise."""
        self.hash_read = read
        self._render()
        return self

    def _render(self) -> None:
        wire = [
            entry.wire(narrowed=self.narrowed, value_carried=self.value_carried)
            for entry in self.held
        ]
        self.extra = {"held": wire[: self.WIRE_MAX], "held_total": len(wire)}
        self.message = _checks_required_message(wire, self.hash_read)
        self.args = (self.message,)


def _checks_required_message(wire: list[dict[str, Any]], hash_read: str) -> str:
    first = wire[0]
    state = f", {first['state']}" if first["state"] else ""
    if first["content_sha256"]:
        act = (
            "an administrator of the namespace records passing results for content hash "
            f"{first['content_sha256']} with knowledge.suites.submit_results, then send "
            "the same write again"
        )
    else:
        act = (
            f"read {hash_read} for its content hash; an administrator of the namespace "
            "records passing results for it with knowledge.suites.submit_results, then "
            "send the same write again"
        )
    more = len(wire) - 1
    rest = f"; {more} more {'key is' if more == 1 else 'keys are'} held" if more else ""
    return (
        f"'{first['memory_key']}' is held by required regression suite '{first['suite']}' "
        f"(revision {first['revision']}{state}): {act}{rest}."
    )


class CollectionNameTakenError(LoomServerError):
    """409 — no name could be had: the one asked for is used or was a deleted
    collection's (`deleted`), or every name a title derives is taken; `suggestion` is
    a free name when one was found, else ''."""

    code = "COLLECTION_NAME_TAKEN"
    status_code = 409

    def __init__(self, message: str = "", *, deleted: bool = False, suggestion: str = "") -> None:
        super().__init__(message, deleted=deleted, suggestion=suggestion)


class DefinitionPromotionRefusedError(LoomServerError):
    """422 — a definition is promoted only from its live namespace-wide row under a
    `definition/` key, to that same key, and a row of another type is never promoted under
    a `definition/` key."""

    code = "DEFINITION_PROMOTION_REFUSED"
    status_code = 422


class SensitiveDefinitionRefusedError(LoomServerError):
    """422 — a definition labelled `medium`, or whose value reads as `medium` or `high`, is
    not promoted: the shared layer serves it to every reader of the namespace."""

    code = "SENSITIVE_DEFINITION_REFUSED"
    status_code = 422


class DefinitionCeilingError(LoomServerError):
    """409 — the promotion would leave the namespace past `memory_shared_definitions_max`
    shared definitions: at the ceiling, demote one to add a new key; past it, demote
    until at most that many remain."""

    code = "DEFINITION_CEILING"
    status_code = 409


class DefinitionNameTakenError(LoomServerError):
    """409 — another shared definition holds this term or an alias; `conflicting_keys`
    names those definitions and `names` the folded names they hold."""

    code = "DEFINITION_NAME_TAKEN"
    status_code = 409

    def __init__(self, message: str = "", *, conflicting_keys: list[str], names: list[str]) -> None:
        super().__init__(message, conflicting_keys=conflicting_keys, names=names)


class TenancyRefusedError(LoomServerError):
    """503 — this cell's Postgres refused a row for an org the cell holds no tenancy row for
    (its org triggers), or a tenancy row (its `loom.tenancy` guard;
    docs/architecture/cells.md): the session that wrote it is not marked as one that ran the
    tenancy check. Nothing was written. A served request meets it only when this process's
    sessions lost the marker (a pooler or proxy that drops the startup parameter: point
    LOOM_PG_DSN straight at Postgres; `loom doctor` names it), a fault of the server, not of
    the call: not retried, since only an operator clears it. A writer that predates the
    check, or a script, meets the SQLSTATE itself; a current Loom with LOOM_CELL unset meets
    this error."""

    code = "TENANCY_REFUSED"
    status_code = 503


class WrongCellError(LoomServerError):
    """409 — the org a verified call acts in is placed in another cell of this
    deployment, or in none and the caller may not place it (docs/architecture/cells.md).
    Nothing was written; the client calls the org's own cell. `detail.org` names the org
    and `detail.cell` its cell when the router named one ('' otherwise): the SDKs carry
    both on `WrongCell`, and `GET /cells/lookup` gives that cell's host."""

    code = "WRONG_CELL"
    status_code = 409

    def __init__(self, org: str, *, cell: str = "") -> None:
        if cell:
            message = (
                f"org {org!r} is not held by this cell: it is placed in cell {cell!r}. "
                "Call that cell."
            )
        else:
            message = (
                f"org {org!r} is not held by this cell. An org reaches a cell through a "
                "request with a token of that org."
            )
        super().__init__(message, org=org, cell=cell)


class SourceReplacedError(LoomServerError):
    """409 — the document source was removed and added again as another source
    during the call (an update's or a rotate's probe, a sync request, a push
    confirmation); act on the current one."""

    code = "SOURCE_REPLACED"
    status_code = 409


class SourceWorkerNamespaceSharedError(LoomServerError):
    """409 — the agent whose namespace it is has lent it to another agent, so no document
    source is assigned to a worker subject there: the copies would reach readers the
    assignment never named. The agent takes its shares back (`grants.unshare_agent`)
    first."""

    code = "SOURCE_WORKER_NAMESPACE_SHARED"
    status_code = 409


class NamespaceHoldsAssignedSourceError(LoomServerError):
    """409 — the namespace holds a document source assigned to its agent's worker
    subject, so the agent does not lend it to another agent: who reads those copies is
    not widened in Loom. Remove the source (`knowledge.source.remove`) first."""

    code = "NAMESPACE_HOLDS_ASSIGNED_SOURCE"
    status_code = 409


class SourceRetiringError(LoomServerError):
    """409 — the retirement of a removed source assigned to a worker subject is still
    pending, so no source takes its name yet. The name is free once the retirement is
    cleared; retry then, or use another name."""

    code = "SOURCE_RETIRING"
    status_code = 409


class SourceAddressTakenError(LoomServerError):
    """409 — a document that a worker subject uploads for its source has an address
    another writer's live document already holds. Nothing was written, and that
    document is left as it is."""

    code = "SOURCE_ADDRESS_TAKEN"
    status_code = 409


class ClaimLostError(LoomServerError):
    """409 — the turn a worker subject claimed on a document source is no longer its
    own: the turn ran past its bound, the source's registration was rewritten (changed,
    paused or removed), the claim is not one the server issued, or the caller is not
    the source's worker subject. Nothing was written. Call
    `knowledge.source.worker.claim` again for the next turn."""

    code = "CLAIM_LOST"
    status_code = 409


class ErasureRunningError(LoomServerError):
    """409 — an erasure that will still run covers the namespace: a document source added
    or updated now would outlast it, since its first step may already have read the
    namespace's sources. Retry once the erasure finishes (`erasure.status`). A knowledge
    report or a correction is refused the same way while an erasure that reaches the row,
    its namespace's or one of the people it names, is unfinished or finished after the
    request began."""

    code = "ERASURE_RUNNING"
    status_code = 409


class ReadsLlmFreeError(LoomServerError):
    """409 — `memory.ask` or `code.ask` asked for a model's answer while
    `LOOM_READS_LLM_FREE` is on. Resending the same request never succeeds;
    the retrieval-only flag the message names returns the recalled evidence."""

    code = "READS_LLM_FREE"
    status_code = 409


class GrantWouldDowngradeError(LoomServerError):
    """409 — `grants.create` asked for a role below the subject's current
    active grant on that namespace. The grants table is a
    ReplacingMergeTree keyed on (org, namespace, subject), so the insert would
    silently replace an admin with a viewer. Carries both roles; the caller
    repeats the call with `replace=true` to lower the grant on purpose."""

    code = "GRANT_WOULD_DOWNGRADE"
    status_code = 409

    def __init__(
        self, message: str = "", *, current_role: str = "", requested_role: str = ""
    ) -> None:
        super().__init__(message, current_role=current_role, requested_role=requested_role)


class GrantBusyError(LoomServerError):
    """503 — another change to the same grant held it past the wait. Retry
    after `retry_after_s`."""

    code = "GRANT_BUSY"
    status_code = 503

    def __init__(self, message: str = "", *, retry_after_s: int = 1) -> None:
        super().__init__(message, retry_after_s=retry_after_s)


class OverloadedError(LoomServerError):
    """503 — too busy, retry: a namespace's document-source lease, definition-promotion or
    credit-retraction claim, the ClickHouse pool or its streams, ClickHouse's shared
    memory, the document bucket's transfers or streams, an override's lock, the blacklist's
    regex matchers, or a conversation delete or compaction stayed contended. The pool:
    every pooled connection was busy past `ch_pool_wait_ms`; ClickHouse's memory: a
    statement found the server's or the ClickHouse user's memory, which every query
    shares, used up; the lock or lease: a sibling held it past its wait; the matchers:
    the org's share of them stayed busy, and the write is refused rather than stored
    unchecked; a conversation delete or compaction: writes to the thread's embeddings
    kept landing; insights.query while its replica's probe has no answer from
    ClickHouse; a document source a build without items cannot read, while such a build
    may still serve; a source another write changed during an update's or a rotate's
    probe; `knowledge.corrections.open` while a live replica lacks the corrections table
    (`retry_after_s` 30) or while another open of the same inputs by the same opener
    holds their claim, and a checkpoint, a close or a cancel of a correction likewise.
    Safe to resend on an idempotent op, or when it came before the handler ran;
    `retry_after_s` is the wait."""

    code = "OVERLOADED"
    status_code = 503

    def __init__(self, message: str = "", *, retry_after_s: int = 1) -> None:
        super().__init__(message, retry_after_s=retry_after_s)


class OverrideBusyError(OverloadedError):
    """OVERLOADED because another web process was updating the same runtime
    override; the admin route waits it out, and nothing changed."""


class RateLimitedError(LoomServerError):
    """429 — the caller is over one of its admission limits (the org's in-flight
    requests); `retry_after_s` is the hint the SDK's retry layer honours."""

    code = "RATE_LIMITED"
    status_code = 429

    def __init__(self, message: str = "", *, retry_after_s: int = 1) -> None:
        super().__init__(message, retry_after_s=retry_after_s)


class GatewayRequiredError(LoomServerError):
    """503 — a model call named a host LOOM_INFERENCE_GATEWAY_HOSTS does not
    list while the gateway is required (`LOOM_INFERENCE_GATEWAY_REQUIRED`, or a
    workload token); the message names the host. Also every data-plane request
    on a server whose saved model configuration the check refuses, until a
    replacement is saved or the configuration is reset; that answer names no
    host. A setting to fix, not an outage: never retried. A classifier or
    reranker refused the same way fails open instead: the caller's type, or
    the input order, stays."""

    code = "GATEWAY_REQUIRED"
    status_code = 503


class ModelCallRefused(LoomServerError):
    """403 — the inference gateway refused the call for the identity it was made
    for: that identity's refusal, not the provider's failure. The answer is one
    `LOOM_INFERENCE_IDENTITY_REFUSALS_JSON` lists under `refused` (an agent over
    its budget, an agent not allowed). It is not retried, marks no provider
    failing and switches no org off; a background job leaves that identity's
    calls to the same model for `LOOM_INFERENCE_REFUSAL_COOLDOWN_SECONDS`.
    `gateway_status` and `gateway_code` say what the gateway answered."""

    code = "MODEL_CALL_REFUSED"
    status_code = 403

    def __init__(self, message: str = "", *, hold_s: float = 0.0, **extra: Any) -> None:
        super().__init__(message, **extra)
        # How long a job leaves the identity's calls to that route and model (0: none
        # held); not part of the answer.
        self.hold_s = hold_s


class ModelCallDeferred(ModelCallRefused):
    """503 — the inference gateway asked the call's identity to wait for
    `retry_after_s`, its `Retry-After`. The answer is one
    `LOOM_INFERENCE_IDENTITY_REFUSALS_JSON` lists under `wait` (too many of the
    agent's requests in progress). A request's call asked to wait two seconds or
    less waits once and asks again first; a background job holds that identity's
    calls to the same model as long. The SDKs raise it as `BackendUnavailable`,
    the wait in `detail.retry_after_s` and the `Retry-After` header."""

    code = "MODEL_CALL_DEFERRED"
    status_code = 503


class BackendUnavailableError(LoomServerError):
    """503 — ClickHouse, the document bucket, a cell's tenancy read or placement, the
    router's directory or git failed, an `at_commit` read's mirror is not ready, or a
    session-protection proof was not read. The router's lookup and operator API send the
    code for their directory. `retry_after_s` is the wait: 1 s, unless the router named
    one, the mirror read asks for half of `LOOM_CODE_BOOTSTRAP_MIRROR_RETRY_S` (at most
    60 s either way), or a credit retraction's mutation check or a session-protection
    proof that was not read asks for 5 s. A knowledge report or a correction answers it
    when the directory that names the token's person could not be read, or when its
    write fence stayed contended: resend the same call. A list at another time answers
    it when each of its three readings of a page met an erasure the reading before it
    lacked: resend once the erasures have landed.

    The proof is not read when it runs past its deadline, or when the store is too busy
    to run one of its statements: every pooled connection in use, or ClickHouse short of
    shared memory or at its limit of simultaneous queries. The session-content gate runs
    it before the body is read, so resending that refusal is safe on any op.

    The router sends the code without raising this class; on an operator change it means
    the change may have been made.

    The public message deliberately excludes the driver URL and credentials;
    operators get the concrete connection error from health and server logs.
    """

    code = "BACKEND_UNAVAILABLE"
    status_code = 503

    def __init__(
        self,
        message: str = "",
        *,
        operation: str = "",
        outcome_unknown: bool = False,
        retry_after_s: int = 1,
    ) -> None:
        super().__init__(
            message,
            operation=operation,
            outcome_unknown=outcome_unknown,
            retry_after_s=retry_after_s,
        )


class BackendTimeoutError(LoomServerError):
    """504 — a ClickHouse statement ran past its class deadline (reads 30 s,
    writes 60 s, DDL 300 s). The slot is released and the
    statement is not retried; `detail` names the class and the bound."""

    code = "BACKEND_TIMEOUT"
    status_code = 504

    def __init__(
        self, message: str = "", *, statement_class: str = "", timeout_s: float = 0.0
    ) -> None:
        super().__init__(message, statement_class=statement_class, timeout_s=timeout_s)


# A read the server could not make now (down, past its deadline, out of connections):
# answered 503/504 so a caller retries, never a refusal or an empty answer.
BACKEND_NOT_NOW = (BackendUnavailableError, BackendTimeoutError, OverloadedError)


class EmbedTimeoutError(LoomServerError):
    """503 — the query embedding did not answer within
    `memory_search_embed_bound_s` on any attempt. The search wrote nothing;
    an SDK caller has already retried it."""

    code = "EMBED_TIMEOUT"
    status_code = 503


class CodedWidthMismatchError(LoomServerError):
    """503 — a vector in the write is not the width its `Quantized` column was
    created at, so ClickHouse would refuse the insert. `memory.set`, `bulk_set`,
    `update` / `update_by_id` and the `knowledge.*` writes are refused before any
    of their rows lands, every other write at the insert that carries the vector;
    `/v1/health` reports `coded_width_mismatch`."""

    code = "CODED_WIDTH_MISMATCH"
    status_code = 503

    def __init__(
        self, message: str = "", *, column: str = "", stored: int = 0, written: int = 0
    ) -> None:
        super().__init__(message, column=column, stored=stored, written=written)


class SchemaPendingError(LoomServerError):
    """503 — the statement names a table that a migration this build carries
    but the service has not applied would create. Refused
    before it reaches ClickHouse, so a leg that treats a failed read as
    additive continues and the ledger row says which table it went without;
    a statement with no such fallback fails the request with the table and
    the migration named."""

    code = "SCHEMA_PENDING"
    status_code = 503

    def __init__(self, message: str = "", *, table: str = "", migration: str = "") -> None:
        super().__init__(message, table=table, migration=migration)


def caller_text(e: BaseException) -> str:
    """An error as a caller-facing field shows it: a Loom error's code and message,
    which are written for callers; any other error's kind only, since its text can
    carry a statement, a server address or a remote response. The caller logs the
    text."""
    if isinstance(e, LoomServerError):
        return f"{e.code}: {e.message}" if e.message else e.code
    return type(e).__name__


def error_kind(e: BaseException) -> str:
    """An error as a surface without a token shows it: a Loom error's code, any other
    error's class. Even a Loom error's message can name a host (a gateway refusal
    names the one it refused)."""
    return e.code if isinstance(e, LoomServerError) else type(e).__name__


# When each (place, kind) was last logged by `shown_unauthenticated`.
_logged_at: dict[tuple[str, str], float] = {}


def shown_unauthenticated(log: logging.Logger, place: str, e: BaseException) -> str:
    """`error_kind(e)` for a surface any caller can poll without a token, with the
    text logged at most once a minute per place and kind, however often it is polled."""
    kind = error_kind(e)
    now = time.monotonic()
    if now - _logged_at.get((place, kind), float("-inf")) >= 60.0:
        _logged_at[(place, kind)] = now
        log.warning("%s failed: %s: %s", place, type(e).__name__, e)
    return kind


# The wire codes of the `LoomServerError` classes, as `caller_text` leads with them.
_LOOM_CODES: set[str] = set()


def _is_loom_code(word: str) -> bool:
    """`word` is the code of a `LoomServerError` class loaded (`BACKEND_UNAVAILABLE`).
    A known code is a set lookup; an upper-case word not in the set walks the classes
    again, since a module imported later can add one (`ERROR` from a driver walks
    each time, and is not one)."""
    if word in _LOOM_CODES or not word.isupper():
        return word in _LOOM_CODES
    todo: list[type[LoomServerError]] = [LoomServerError]
    while todo:
        cls = todo.pop()
        _LOOM_CODES.add(cls.code)
        todo.extend(cls.__subclasses__())
    return word in _LOOM_CODES


def stored_caller_text(text: str) -> str:
    """An error a row stored, cut to `caller_text`'s shape: `<CODE>: <message>` is kept
    whole when `<CODE>` is a Loom error's (a driver's `ERROR: ...` is not),
    `<Kind>: <text>` (what a build before `caller_text` stored) keeps the kind, and
    text in neither shape reads as `""`. For a field read back from a table that
    an older build may have written. A bare identifier is kept whatever its case
    (`ConnectTimeout`, `gaierror`): one word carries no statement or address. Before
    `: <text>`, a kind is a class name that ends in `Error` or `Exception`, so a
    driver's own lead word (`Code: 241. ...`) is not one."""
    kind, sep, rest = text.partition(": ")
    if rest and _is_loom_code(kind):
        return text
    if not kind.isidentifier():
        return ""
    if not sep:
        return kind
    if kind[0].isupper() and kind.endswith(("Error", "Exception")):
        return kind
    return ""


class EmbedderUnreachableError(BackendUnavailableError):
    """503 — the embedder did not answer a write's embedding: the provider was
    unreachable, timed out or answered a status its retries could not clear."""


class AnalysisUnavailableError(LoomServerError):
    """`insights.query` cannot run on this replica: the probe each process
    runs on an interval found, or a statement's login met, the analyst
    ClickHouse user missing, wider than the allowlist, or refusing this
    replica's key or password. Only an operator's fix ends
    it, so it is not retried: `loom doctor` names the cause and the fix. A
    replica whose probe has no answer from ClickHouse, or a ClickHouse short
    of memory, answers OVERLOADED instead."""

    code = "ANALYSIS_UNAVAILABLE"
    status_code = 503


class AssistantUnavailableError(LoomServerError):
    """The native assistant cannot answer: it is disabled, authentication is off,
    or its provider, model price or credentials are missing. `detail.reason` names
    the refusal; `/v1/health` reports a configured assistant that cannot answer."""

    code = "ASSISTANT_UNAVAILABLE"
    status_code = 503


class AssistantSelfCallError(LoomServerError):
    """An assistant answer's own token, or a token delegated from one, asked the
    assistant: the assistant never calls itself (docs/architecture/assistant.md)."""

    code = "ASSISTANT_SELF_CALL"
    status_code = 403


class AssistantUpstreamError(LoomServerError):
    """The native assistant could not complete its answer: a model or tool failed,
    a citation was unverified, or an answer budget was exhausted. Each answer spends
    model budget, so clients ask again explicitly rather than retrying it."""

    code = "ASSISTANT_UPSTREAM_FAILED"
    status_code = 503

    def __init__(self, message: str = "", *, retry_after_s: int = 5) -> None:
        super().__init__(message, retry_after_s=retry_after_s)


# How a caller acts on an error without knowing its code: `category` says whose move it
# is, `retryable` whether resending the same request unchanged can succeed later (after
# `retry_after_s` when the error names one). The status decides unless the code is listed;
# an error that knows better (a refusal whose check could not run) sets its own.
ErrorCategory = Literal["input", "auth", "capacity", "dependency", "configuration", "internal"]

# Codes that mean a call ran out of time, whatever their category.
TIMEOUT_CODES = frozenset({"BACKEND_TIMEOUT", "EMBED_TIMEOUT"})

CLASS_BY_CODE: dict[str, tuple[ErrorCategory, bool]] = {
    # Busy or not ready, not down: the same request succeeds once that passes. On an op
    # that is not idempotent a handler's answer may follow a write (OVERLOADED too: each
    # statement waits for a pool slot), so there it is not retryable (`handler_failure_detail`).
    "OVERLOADED": ("capacity", True),
    "GRANT_BUSY": ("capacity", True),
    "ERASURE_RUNNING": ("capacity", True),
    "IDEMPOTENT_IN_PROGRESS": ("capacity", True),
    "MODEL_CALL_DEFERRED": ("capacity", True),
    "MODEL_CHANGE_IN_PROGRESS": ("capacity", True),
    "CONFIG_DRIFT": ("capacity", True),
    "IDEMPOTENT_TAKEN_OVER": ("capacity", True),
    "ADMISSION_CONTENDED": ("capacity", True),
    "PROJECTION_BEHIND": ("capacity", True),
    # Passing results for the held text end it; resending the same write alone does not.
    "CHECKS_REQUIRED": ("input", False),
    # Committed already, and its message says not to make the write again.
    "PUBLICATION_PENDING": ("dependency", False),
    # Only an operator's fix ends these; resending changes nothing.
    "SESSION_PROTECTION_REQUIRED": ("configuration", False),
    "SCHEMA_PENDING": ("configuration", False),
    "TENANCY_REFUSED": ("configuration", False),
    "OVERRIDE_NOT_STORED": ("configuration", False),
    "CODED_WIDTH_MISMATCH": ("configuration", False),
    "ANALYSIS_UNAVAILABLE": ("configuration", False),
    "ASSISTANT_UNAVAILABLE": ("configuration", False),
    "ASSISTANT_UPSTREAM_FAILED": ("dependency", True),
    "GATEWAY_REQUIRED": ("configuration", False),
    "INTEGRATION_NOT_CONFIGURED": ("configuration", False),
    "MODEL_CALLS_DISABLED": ("configuration", False),
    "NO_SIGNING_KEY": ("configuration", False),
    # The router's lookup before any cell is registered: a settled answer, not an outage.
    "NO_CELL": ("configuration", False),
    # The router's operator API with no LOOM_ROUTER_OPERATOR_SHA256: nothing was done.
    "NO_OPERATOR_CREDENTIAL": ("configuration", False),
    # The router's operator API names a cell the directory does not hold: a settled answer.
    "NO_SUCH_CELL": ("input", False),
    # A cell's administration read before `loom cell automation` registered its bots.
    "ADMINISTRATION_UNPROVISIONED": ("configuration", False),
    # The router's administration census or point read names a cell that is not serving and
    # enforced: a first cell mid-attach, or a later cell, which `loom cell remove` takes out.
    "CELL_NOT_READY": ("configuration", False),
    # The router's placement of a new org name past cell.ORG_MAX_BYTES: no resend places it.
    "ORG_TOO_LONG": ("input", False),
    # A registration's probe: the listener is past its rate, unreachable, or unable to
    # read a store; or the first cell's upstream (its main port) cannot be reached yet.
    "PROBE_BUSY": ("capacity", True),
    "PROBE_UNREACHABLE": ("dependency", True),
    # Listed, not left to the status: the MCP screen's refusals carry none.
    "RATE_LIMITED": ("capacity", True),
    "AUTH_INVALID": ("auth", False),
    "AUTH_INSUFFICIENT": ("auth", False),
    "ASSISTANT_SELF_CALL": ("auth", False),
    "POLICY_FORBIDDEN": ("auth", False),
    "NAMESPACE_NOT_ACCESSIBLE": ("auth", False),
    "ORG_MISMATCH": ("auth", False),
}


# The refusals that can say their check could not run (a grant or a policy trace that could
# not be read); the errors reference lists them.
UnverifiedCode = Literal["AUTH_INSUFFICIENT", "POLICY_FORBIDDEN", "NAMESPACE_NOT_ACCESSIBLE"]
UNVERIFIED_CODES = frozenset(get_args(UnverifiedCode))


def unverified_class(code: UnverifiedCode, unverified: bool) -> dict[str, Any]:
    """The class of a `code` refusal whose check could not run: the caller may be allowed,
    so the same request can succeed once the store answers. Empty when the check ran.
    `code` is checked by its type only: mypy keeps each call site's code in
    `UNVERIFIED_CODES`, which the errors reference lists."""
    return {"category": "dependency", "retryable": True} if unverified else {}


def error_class(code: str, status: int) -> tuple[ErrorCategory, bool]:
    """`(category, retryable)` for an error `code` answered with HTTP `status`
    (0 for an MCP refusal that has none)."""
    if code in CLASS_BY_CODE:
        return CLASS_BY_CODE[code]
    if status in (401, 403):
        return "auth", False
    if status in (408, 429):
        return "capacity", True
    if status in (502, 503, 504):
        return "dependency", True
    if status >= 500:
        return "internal", False
    return "input", False


def classified(detail: dict[str, Any], status: int) -> dict[str, Any]:
    """`detail` with the `category` and `retryable` every coded error body carries,
    unless the error set them itself."""
    category, retryable = error_class(str(detail.get("code") or ""), status)
    return {
        **detail,
        "category": detail.get("category", category),
        "retryable": detail.get("retryable", retryable),
    }


def handler_failure_detail(detail: Any, status: int, idempotent: bool) -> Any:
    """A handler's 5xx on an op that is not idempotent may follow a write the call
    made, so resending it unchanged is not safe: `retryable` false. A 4xx, an idempotent
    op and a detail with no code (which carries no class at all) are left as they are."""
    if idempotent or status < 500 or not isinstance(detail, dict) or not detail.get("code"):
        return detail
    return {**detail, "retryable": False}


# Each code's entry in the error catalogue; an HTTP error names it in a `Link` header.
ERROR_CATALOGUE_URL = "https://github.com/ClickHouse/loom/blob/main/docs/reference/errors.md"


def error_help_link(code: str) -> str:
    """The RFC 8288 `Link` value pointing a client at `code`'s catalogue entry."""
    return f'<{ERROR_CATALOGUE_URL}#{code.lower()}>; rel="help"'


def _with_help_link(headers: dict[str, str] | None, detail: object) -> dict[str, str] | None:
    code = detail.get("code") if isinstance(detail, dict) else None
    if not isinstance(code, str) or not code:
        return headers
    return {**(headers or {}), "Link": error_help_link(code)}


def loads_keeping_non_finite(text: str) -> Any:
    """JSON text parsed with any non-finite number (`Infinity`, `NaN`) kept as a
    string, so the result serialises again: a 422 echoes what a client sent."""
    return json.loads(text, parse_constant=str)


def register_exception_handler(app: FastAPI) -> None:
    """Turn any LoomServerError into `{"detail": {"code", "message", ...}}`, give every
    coded HTTP error its `category` and `retryable` fields and a
    `Link: <catalogue#code>; rel="help"` header, and keep a request body's 422 JSON-safe."""
    from fastapi import Request
    from fastapi.encoders import jsonable_encoder
    from fastapi.exception_handlers import http_exception_handler
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse, Response
    from starlette.exceptions import HTTPException as StarletteHTTPException

    from server.core.request_work import flag_response, mirror_marked

    @app.exception_handler(LoomServerError)
    async def _handle_loom_error(_: Request, exc: LoomServerError) -> JSONResponse:
        detail = classified(exc.to_detail(), exc.status_code)
        return JSONResponse(
            status_code=exc.status_code,
            content=flag_response({"detail": detail}),
            headers=_with_help_link(exc.headers(), detail),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_error(request: Request, exc: StarletteHTTPException) -> Response:
        headers = _with_help_link(getattr(exc, "headers", None), exc.detail)
        detail = exc.detail
        if isinstance(detail, dict) and detail.get("code"):
            detail = classified(detail, exc.status_code)
        if mirror_marked() and exc.status_code not in (204, 304):
            return JSONResponse(
                status_code=exc.status_code,
                content=flag_response({"detail": detail}),
                headers=headers,
            )
        # Never write onto exc: a module-level HTTPException is raised on every request.
        answer = StarletteHTTPException(exc.status_code, detail=detail, headers=headers)
        return await http_exception_handler(request, answer)

    @app.exception_handler(RequestValidationError)
    async def _handle_request_validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's own 422, except that a non-finite input (`1e400`) is echoed as a
        # string: JSON has no inf, and the response would fail as a 500.
        errors = loads_keeping_non_finite(json.dumps(jsonable_encoder(exc.errors())))
        return JSONResponse(status_code=422, content=flag_response({"detail": errors}))
