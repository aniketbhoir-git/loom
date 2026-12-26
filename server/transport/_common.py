"""Shared HTTP/MCP transport helpers: request binding, plane defaults,
budget violations, op audits."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException

from server.auth.context import current_auth
from server.auth.single_user import single_user_subject
from server.core.errors import (
    AuthInsufficientError,
    IdentityIncompleteError,
    items_keeping_non_finite,
    listed_errors,
)
from server.core.ttl_cache import TtlCache
from server.identity.domain.read_scope import ReadFilters, request_read_filters

if TYPE_CHECKING:
    from collections.abc import Container

    from server.auth.jwt import AuthInfo
    from server.core.request_work import RequestWork
    from server.operations.base import Operation

log = logging.getLogger(__name__)

# The actor recorded when a request carries no auth. One spelling for both
# transports, so unauthenticated traffic is one identity in every by-user view;
# the transport is already carried by the `loom.transport` label.
ANONYMOUS_ACTOR = "anonymous"


def op_audit_actor(auth: AuthInfo | None) -> str:
    """The actor of an op's own audit row: the token's subject; with no token, the one
    user of a single-user server only this machine reaches (`you`,
    `server.auth.single_user.single_user_subject`), as the audit rows of its decisions
    and copies name it; else `ANONYMOUS_ACTOR`."""
    if auth is not None:
        return auth.subject
    return single_user_subject() or ANONYMOUS_ACTOR


IDENTITY_FIELDS: tuple[str, ...] = ("org", "namespace", "agent", "user_id", "session_id")

# The most characters of an `agent`, `user_id`, `session_id` or `memory_key` that a ledger
# row holds where no model validated the value or the call did not succeed: no op's input
# that bounds one admits a longer one.
ROW_NAME_CHARS = 1024


def row_takes(field: str, value: Any) -> bool:
    """Whether a ledger row takes `value` as `field`, an identity field or `memory_key`,
    where the value is bounded (`ledger_identity`, `ledger_arguments`): a string within
    the field's bound, which is an org name's bytes, a namespace name's characters and
    `ROW_NAME_CHARS` for the rest."""
    from server.core.cell import ORG_MAX_BYTES
    from server.core.naming import NAMESPACE_MAX_LEN

    if not isinstance(value, str):
        return False
    if field == "org":
        # A character is a byte at least, so a longer string is not encoded to be measured.
        fits = len(value) <= ORG_MAX_BYTES
        return fits and len(value.encode(errors="surrogatepass")) <= ORG_MAX_BYTES
    return len(value) <= (NAMESPACE_MAX_LEN if field == "namespace" else ROW_NAME_CHARS)


_LABELS: tuple[str, ...] = ("agent", "user_id", "session_id")


def _declared(op_name: str) -> Container[str]:
    """The fields the input of the op named `op_name` declares; none for a name no op has."""
    from server.operations.registry import OPERATIONS_BY_NAME

    op = OPERATIONS_BY_NAME.get(op_name)
    return op.input_model.model_fields if op is not None else ()


def _bounded(field: str, declared: Container[str], failed: bool) -> bool:
    """Whether a row takes `field` only as `row_takes` it: every field on the row of a
    call that `failed`, and on every row an `agent`, `user_id` or `session_id` the op's
    input does not declare, which no model validated."""
    return failed or (field in _LABELS and field not in declared)


def _named(args: dict[str, Any], declared: Container[str], *, failed: bool) -> dict[str, str]:
    """The identity fields a row takes from `args`, each in its string form. A null field
    is one the call did not send. An `org` or `namespace` the op's input does not declare
    names nothing, and a field `_bounded` to `row_takes` is taken only as it takes it: no
    text of a list, an object or a number, and no string past the field's bound. A
    namespace is one of the org it was sent with, so it names nothing beside an org the
    row does not take."""
    out: dict[str, str] = {}
    for k in IDENTITY_FIELDS:
        v = args.get(k)
        if v is None or (k not in declared and k not in _LABELS):
            continue
        if _bounded(k, declared, failed) and not row_takes(k, v):
            continue
        out[k] = str(v)
    if "org" in declared and args.get("org") is not None and "org" not in out:
        out.pop("namespace", None)
    return out


def _untaken(args: dict[str, Any], declared: Container[str], *, failed: bool) -> list[str]:
    """The identity fields the call sent that its row does not take (`_named`): each is
    `_bounded` to `row_takes`, which refuses it."""
    return [
        k
        for k in IDENTITY_FIELDS
        if args.get(k) is not None and _bounded(k, declared, failed) and not row_takes(k, args[k])
    ]


def _tenant(named: dict[str, str], admitted: tuple[str, str] | None) -> tuple[str, str]:
    """The org and namespace a row is filed under, from the fields it takes (`_named`).
    The ones the gate `admitted` the call in, whatever `named` holds. With none, the ones
    `named` holds, stripped, but for an org the token may not act in
    (`authz.may_act_in_org`), which names nothing and the namespace sent with it neither.
    An org that stays absent is the token's own, unless the token is org-wide (`*`), and
    with no token the install's own on a single-user server (`caller_org`). What stays
    absent after that is "-": the one place that decides a row is under no org."""
    from server.auth.authz import may_act_in_org
    from server.auth.context import caller_org
    from server.core.naming import SENTINEL, present

    auth = current_auth()
    if admitted is not None:
        org, namespace = admitted
    else:
        org = present(named.get("org")) or SENTINEL
        namespace = present(named.get("namespace")) or SENTINEL
        if auth is not None and org != SENTINEL and not may_act_in_org(auth, org):
            org = namespace = SENTINEL
    if present(org) is None:
        own = present(auth.org if auth is not None else caller_org(None))
        org = own if own is not None and own != "*" else SENTINEL
    return org, namespace


def _filed(named: dict[str, str], admitted: tuple[str, str] | None) -> dict[str, str]:
    """The identity a row is filed under, from the fields it takes (`_named`): the org and
    namespace `_tenant` gives, and the agent, user and session `named` holds, none of
    them on a row under no org. The agent of an MCP call that names none, or its
    connection's, is the connection's (`request_work.connection_agent`), whatever `named`
    holds once the transport has rewritten the call's arguments for its handler. Then the
    identity a narrowed token acts as: the user (and session) its read scope pins, and
    always its `read_user_id` pin. Whatever stays absent is "-"."""
    from server.core import request_work
    from server.core.naming import SENTINEL

    out = dict.fromkeys(IDENTITY_FIELDS, SENTINEL)
    out["org"], out["namespace"] = _tenant(named, admitted)
    if out["org"] != SENTINEL:
        out.update({k: named[k] for k in _LABELS if k in named})
        out["agent"] = request_work.connection_agent() or out["agent"]
    auth = current_auth()
    if auth is None:
        return out
    try:
        scope: ReadFilters | None = request_read_filters(auth)
    except (AuthInsufficientError, IdentityIncompleteError):
        scope = None
    if scope is not None and scope.narrowed:
        out["user_id"] = scope.user_id or out["user_id"]
        out["session_id"] = scope.session_id or out["session_id"]
    if auth.read_user_id:
        out["user_id"] = auth.read_user_id
    return out


def _held_namespace(op_name: str) -> str | None:
    """The namespace that holds the row the call acts on, once a handler's check admitted
    the caller on it (`request_work.row_namespace`) in the org the row is filed under
    (`_tenant`). It names the row of a call the gate admitted under no namespace, which
    every call to an op that skips the gate's namespace check is, and of a call to an op
    addressed by a row's id (`row_scoped`), whose handler reads a `namespace` in the body
    only with a key. None otherwise: the namespace the gate checked for any other op is
    not replaced, a row under no org names no namespace, and neither does a noted name
    that is blank or padded, which no gate admits as it is written."""
    from server.core import request_work
    from server.core.naming import SENTINEL, present
    from server.operations.registry import OPERATIONS_BY_NAME

    admitted = request_work.admitted_scope()
    held = request_work.row_namespace()
    if admitted is None or held is None or present(held[1]) != held[1]:
        return None
    org = _tenant({}, admitted)[0]
    if org == SENTINEL or held[0] != org:
        return None
    op = OPERATIONS_BY_NAME.get(op_name)
    by_row = op is not None and op.row_scoped
    return held[1] if by_row or admitted[1] == SENTINEL else None


def ledger_identity(op_name: str, args: dict[str, Any], *, failed: bool = False) -> dict[str, str]:
    """The identity tuple the ledger row of a call of the op named `op_name` is filed
    under, which both transports read off the call's raw arguments: an absent or null
    field is the "-" sentinel, never the text "None".

    The org and namespace are the ones the gate admitted the call in, and `args` is not
    read for them: a call served on a default is the tenant's row. Before admission the
    row takes an `org` or a `namespace` only where the op's input declares the field
    (a name no op has declares none), a padded name stripped, and never an org the token
    may not act in, nor the namespace sent with it; and no `namespace` of an op that
    names one the gate does not check (`names_unchecked_namespace`), whose row names a
    namespace only from a handler's check. An org that stays absent is the token's own,
    unless the token is org-wide (`*`), and with no token the install's own on a
    single-user server.

    Once a handler's check has admitted the caller on the namespace that holds the row
    the call acts on, the row is filed in that namespace (`_held_namespace`), unless the
    call then answers as for an id no namespace holds (`request_work.drop_row_namespace`).
    The check never names the org of the row. The gate admits a call to an op that skips
    its namespace check under no namespace, so the row of such a call names the namespace
    the call sent only once a handler's check has admitted the caller on it.

    An `agent`, `user_id` or `session_id` the op's input declares is what the call sent,
    in its string form. One the input does not declare was validated by no model and is
    taken only as `row_takes` it, on every row. Over MCP, on a connection that has
    defaults, the agent of a call that names none, or names the connection's, is the
    connection's for every op (`request_work.connection_agent`): the row of a read across
    agents, of an update, of a code op and of an op whose input declares no agent names
    the agent its connection resolved, not what the handler receives. On the row of a
    call that `failed` (it did not succeed: it was refused, it ran and failed, or it was
    interrupted), every field the call sent is absent unless `row_takes` it: the row
    holds no text of a list, an object or a number the call sent in its place, and no
    string past the field's bound. A row whose org stays absent takes none of the three:
    no org's erasure of a user selects it. `ledger_arguments` gives what else the row
    holds of the call.

    Then the identity a narrowed token acts as: the user (and session) its read scope
    pins, and always its `read_user_id` pin, so a refused call naming another user is
    logged as the caller, never as that user. A history rule keyed on the user counts
    the caller's own calls, whatever its body names.

    Then a row under an org that still names no user is filed under the unmapped person
    a trusted caller acting as itself named (`X-Loom-Unmapped-Person`, as
    `unmapped:<id>`), as its read receipts are (`_with_unmapped_person`). That is
    `sent_identity`. One that still names no session is filed under the conversation the
    client declared (`with_declared_session`). Last, the row of a call about a private note
    is filed in the person's own namespace, never in the team's (`_with_filed_namespace`)."""
    named = with_declared_session(sent_identity(op_name, args, failed=failed))
    return _with_filed_namespace(named)


def _with_filed_namespace(out: dict[str, str]) -> dict[str, str]:
    """`out` in the namespace the call's rows are filed in (`request_work.file_in`); in none
    when that is another org's than the row's."""
    from server.core import request_work
    from server.core.naming import SENTINEL

    filed = request_work.filed_in()
    if filed is None:
        return out
    return {**out, "namespace": filed[1] if filed[0] == out["org"] else SENTINEL}


def sent_identity(op_name: str, args: dict[str, Any], *, failed: bool = False) -> dict[str, str]:
    """`ledger_identity` before the declared conversation: the session is the one the call
    or its token names, which its exposure rows carry too."""
    from server.core import request_work
    from server.operations.registry import OPERATIONS_BY_NAME

    named = _named(args, _declared(op_name), failed=failed)
    op = OPERATIONS_BY_NAME.get(op_name)
    if op is not None and names_unchecked_namespace(op):
        named.pop("namespace", None)
    admitted = request_work.admitted_scope()
    held = _held_namespace(op_name)
    out = _filed(named, admitted if admitted is None or held is None else (admitted[0], held))
    return _with_unmapped_person(out)


def _with_unmapped_person(out: dict[str, str]) -> dict[str, str]:
    """`out` filed under the unmapped person a trusted caller acting as itself named
    (`unmapped:<id>`), when the call names no user and the row is under an org: the row
    a user erasure of that person finds, beside its read receipts."""
    from server.auth import unmapped_person
    from server.core.naming import SENTINEL

    person = unmapped_person.person()
    if person and out["user_id"] == SENTINEL and out["org"] != SENTINEL:
        return {**out, "user_id": person}
    return out


def with_declared_session(out: dict[str, str]) -> dict[str, str]:
    """`out` filed under the conversation the client declared (`X-Loom-Conversation-Id`, or
    `conversation_id` in an MCP call's `_meta.loom`), when the call names no session and
    the row is under an org. A label: it scopes no read and earns no credit."""
    from server.core.naming import SENTINEL, named
    from server.observability import invocation

    conversation = invocation.declared("conversation_id")
    if conversation and named(out["session_id"]) is None and out["org"] != SENTINEL:
        return {**out, "session_id": conversation}
    return out


def connection_identity(defaults: dict[str, Any]) -> dict[str, str]:
    """The identity of a row the MCP transport files for a connection and not for a call
    to an op: the org, namespace and agent the connection's `defaults` resolved to, each
    only as `row_takes` it, then the token's org and pins as `ledger_identity` fills
    them. No gate admitted a connection, so no admitted scope is read for its row."""
    return _filed(_named(defaults, IDENTITY_FIELDS, failed=True), None)


# The input fields in which an op that skips the gate's namespace check names a namespace
# its call reads or writes. The gate checks the caller's role on none of them.
NAMESPACE_FIELDS: tuple[str, ...] = (
    "namespace",
    "from_namespace",
    "to_namespace",
    "target_namespace",
    # code.repo.add's, the namespace of the entry it makes
    "index_namespace",
)


def names_unchecked_namespace(op: Operation) -> bool:
    """Whether a call of `op` acts in a namespace the gate resolves and does not check:
    the op skips the gate's namespace check and names a namespace in one of its input
    fields (`NAMESPACE_FIELDS`), or it is a code op that skips the check, for which the
    gate resolves the deployment's code namespace when the call names none."""
    fields = op.input_model.model_fields
    named = op.name.startswith("code.") or any(field in fields for field in NAMESPACE_FIELDS)
    return op.skip_namespace_authz and named


def gate_resolves_no_checked_namespace(op: Operation) -> bool:
    """Whether the gate resolves no checked namespace for the row a call of `op` acts on,
    so only a handler's check can name the namespace of its ledger row: the op is
    addressed by a row's id (`row_scoped`), or it names a namespace the gate does not
    check (`names_unchecked_namespace`)."""
    return op.row_scoped or names_unchecked_namespace(op)


def _unplaced(op_name: str) -> bool:
    """Whether the row of a call of the op named `op_name` is one no check placed in a
    namespace: the gate resolves no checked namespace for the op
    (`gate_resolves_no_checked_namespace`) and no handler's check has named the namespace
    of the row (`_held_namespace`). Which namespace the call acts in, and whether a
    reader of the row may read that namespace, is unknown there."""
    from server.operations.registry import OPERATIONS_BY_NAME

    op = OPERATIONS_BY_NAME.get(op_name)
    if op is None or not gate_resolves_no_checked_namespace(op):
        return False
    return _held_namespace(op_name) is None


def http_exception_note(he: HTTPException) -> HTTPException:
    """The ledger's copy of a handler's HTTPException, for either transport: same class
    and status, a detail that is a dict reduced to its `code`, a string to its lines
    joined, any other to nothing, so the row reads `403: AUTH_INSUFFICIENT`. The other
    values of a dict, and those of a list, can be the caller's and are not the row's to
    hold. `bounded_error` replaces the quoted spans it pairs in a string and cuts it as it
    does any error's text; its lines are joined first, so a span that crosses a line break
    closes."""
    detail = he.detail
    if isinstance(detail, dict):  # the shape `wire_code` reads a code from
        text = str(detail.get("code") or "")
    elif isinstance(detail, str):
        text = " ".join(detail.split())
    else:
        text = ""
    note = HTTPException(status_code=he.status_code, detail=text)
    note.__cause__ = he  # status_class reads an unverified refusal through the chain
    return note


def ledger_keeps_error_message(op_name: str) -> bool:
    """Whether the ledger row of a failed call of the op named `op_name` holds the
    message of its error beside the error's code and class. Not the row of a call the
    gate admitted that no check placed in a namespace (`_unplaced`): the message of a
    refusal there can name a namespace, a rule or a value the call sent. Nor the row of
    a call whose handler's check noted another namespace than the one the row is filed
    in, as a `blacklist.sweep` that names another namespace than its pattern's is: the
    message of a refusal there can name the noted namespace and its rules."""
    from server.core import request_work

    admitted = request_work.admitted_scope()
    if admitted is None:
        return True
    if _unplaced(op_name):
        return False
    held = request_work.row_namespace()
    if held is None or _held_namespace(op_name) is not None:
        return True
    return held == _tenant({}, admitted)


def ledger_keeps_result_names(op_name: str) -> bool:
    """Whether the ledger row of a call of the op named `op_name` holds every identifier
    entry of its answer. Not a row no check placed in a namespace (`_unplaced`), which
    keeps of them what it keeps of the call's arguments (`ledger_arguments`)."""
    return not _unplaced(op_name)


def ledger_arguments(op_name: str, args: dict[str, Any], *, failed: bool) -> dict[str, Any]:
    """The arguments the ledger row of a call of the op named `op_name` is built from
    beside its identity (`ledger_identity`): its `memory_key` column, its run and its
    `args` map. A null field is one the call did not send.

    The erasure of a user selects a row by its org and its `user_id` and clears its
    `memory_key` and the identifier entries of its `args`
    (`server.erasure.store.steps_memory.scrub_events_by_user`). So a row it cannot find
    is built from no argument. That is a row filed under no org (`_tenant`), and the row
    of a call that `failed` when `row_takes` refuses an identity field the call sent, as
    the refusal of an identity UTF-8 cannot encode is.

    The row of a call that was served in a namespace a check placed it in is the one
    enforcement reads (a history policy's argument leaf, the per-key rollups), so it
    keeps its `memory_key` and its arguments.
    An `agent`, `user_id` or `session_id` the op's input does not declare, which
    `row_takes` refuses, is a label the call did not send: that key alone is left out.
    An `org` or `namespace` the op's input does not declare, within its bound, names
    nothing on the row and keeps its arguments: the SDKs send both on every call.

    A `memory_key` the column does not take is left out: a value that is not a string on
    every row, and on the row of a call that `failed` a string `row_takes` refuses.

    A row no check placed in a namespace (`_unplaced`) keeps, of the call's arguments,
    its identity fields and the keys of `event_args.UNPLACED_ROW_KEYS` alone: the
    measurements, counts, flags, modes and fixed words, which name nothing a namespace
    holds. It holds no text-class argument and no key, id, path or other name, its
    `memory_key` column is empty, and the digest of its arguments covers what it keeps.
    That is the row of an op addressed by a row's id, of an op that skips the gate's
    namespace check and names a namespace in one of its input fields, and of a code op
    that skips that check, each until a handler's check has named the namespace of the
    row: a stored answer replayed that records no namespace, a refusal, a call its
    handler admitted on no namespace."""
    from server.core import request_work
    from server.core.naming import SENTINEL
    from server.observability.event_args import IDENTITY_KEYS, UNPLACED_ROW_KEYS

    declared = _declared(op_name)
    left_out = _untaken(args, declared, failed=failed)
    named = _named(args, declared, failed=failed)
    if (failed and left_out) or _tenant(named, request_work.admitted_scope())[0] == SENTINEL:
        return {}
    if "memory_key" in args:
        key = args["memory_key"]
        if not (row_takes("memory_key", key) if failed else isinstance(key, str)):
            left_out.append("memory_key")
    if _unplaced(op_name):
        kept = IDENTITY_KEYS | UNPLACED_ROW_KEYS
        return {k: v for k, v in args.items() if k in kept and k not in left_out}
    return {k: v for k, v in args.items() if k not in left_out} if left_out else args


def sli_columns(op_name: str, transport: str) -> dict[str, Any]:
    """The ledger row's SLI columns for a call of `op_name` (`emit_agent_event`
    keywords): its transport, its SLO class and the budget its `latency_ms` is judged by."""
    from server.observability import sli
    from server.observability.budgets import ledger_budget_ms
    from server.operations.base import Role
    from server.operations.registry import OPERATIONS_BY_NAME

    op = OPERATIONS_BY_NAME.get(op_name)
    if op is None:
        return {"transport": transport}
    return {
        "transport": transport,
        "slo_class": sli.slo_class(
            op.name,
            writes=not op.read_only,
            admin=op.required_role >= Role.ADMIN,
        ),
        "budget_ms": ledger_budget_ms(op.name, op.budget_p99_ms),
    }


def begin_request() -> RequestWork:
    """Bind everything a request accumulates, in one call for both transports:
    the cost accumulator (tokens and dollars), the degradation notes (what the
    response did NOT do) and the work bag (ClickHouse cost, ask stages,
    injection counts, skipped legs). A fresh set per op, so nothing leaks
    across requests on a long-lived task."""
    from server.auth import fail_closed
    from server.core import pg, request_work, write_deadline
    from server.memory.app.blacklist_guard import begin_request_budget
    from server.observability import cost_accumulator, degradations, inflight

    cost_accumulator.begin_op()
    degradations.begin()
    fail_closed.reset()
    begin_request_budget()
    pg.answer_request()
    write_deadline.clear()  # the gate draws the call's own
    bag = request_work.begin()
    inflight.attach_work(bag)  # the call's in-flight age leaves out the waits it counts
    return bag


def begin_call() -> None:
    """`begin_request` for one MCP entry, and the request-scoped state a batch would carry
    over: it runs its entries in one task, so the previous entry's hint, traffic class,
    consumer, runs, budget shape, source, read scope and request tag would otherwise ride
    every later row, audit row and statement. Each HTTP request runs in its own context.

    `mcp._dispatch_batch` calls it as each entry starts, so the entry's screen, rate
    charge and routing run clean; `mcp._dispatch_request` for each message it serves,
    once those steps ran (for a batch entry, a second time); and a token refusal's row, in
    a context of its own.
    `mcp_call._call_tool` begins a `tools/call` once more because unit tests call it
    directly and its gates read the work bag this binds. Between the dispatch's run and
    that one, only the token, which this leaves bound, and the token's consumer, which
    the call binds again, are set: `loom_activate` before its primer, any other tool
    from its arguments."""
    from server.core import source_context
    from server.core.ch import set_query_tag
    from server.core.logging_config import request_id_var
    from server.identity.domain.read_scope import clear_request_read_filters
    from server.observability.budget_shape import note_budget_shape
    from server.observability.consumer import set_current_consumer
    from server.observability.ledger import set_hint_context
    from server.observability.run_context import (
        set_claim_stamped,
        set_ledger_run,
        set_session_run,
    )
    from server.observability.traffic_class import set_current_traffic_class

    begin_request()
    set_hint_context("")
    set_current_traffic_class("")
    set_current_consumer("")
    # Both are bound again once the call is admitted.
    set_ledger_run("")
    set_session_run("")
    set_claim_stamped(False)
    note_budget_shape("")
    source_context.note("")
    # The gate binds a call's own scope; a row filed with none takes the token's alone.
    clear_request_read_filters()
    # An entry that files a row tags its statements with its own id (`bind_request`).
    request_id_var.set(None)
    set_query_tag("")


async def emit_budget_violation(
    *,
    op_name: str,
    request_id: str,
    org: str,
    namespace: str,
    agent: str,
    elapsed_ms: int,
    loom_ms: int,
    budget_ms: int,
    transport: str = "",
    consumer: str | None = None,
) -> None:
    """Best-effort `budget.violated` telemetry row: a sampled per-namespace drill-down of
    the calls over their budget (the latency objective's alerts read `loom.requests`).

    The row is an event of kind `budget_violation` on the `loom.events`
    stream, not an audit_log row: a budget violation is a latency reading,
    not a memory-changing write, and audit rows feed an hourly checkpoint
    digest that exists to make state changes tamper-evident (violations
    would be about a third of them). `/v1/admin/budget.violations` reads the
    stream (`admin_repo.budget_violations`). The identity columns are typed on
    the event; the reading rides the payload.

    `elapsed_ms` is the request's end-to-end time, `loom_ms` its Loom time (`budgets.loom_ms`)
    and `budget_ms` the budget its Loom time is judged by (`budgets.judged_budget_ms`);
    overage_ratio is `loom_ms / budget_ms`, a finite sentinel (1e9) when budget_ms=0:
    float('inf') serializes to the non-standard JSON `Infinity`, which CH can't parse.

    `consumer` rides the event's payload; None reads the
    request-scoped value the transport published.
    """
    from server.observability import events_stream
    from server.observability.consumer import current_consumer

    if consumer is None:
        consumer = current_consumer()

    # An op whose budget is below its normal latency violates it on nearly
    # every request, and one INSERT per violation would sit on the request's
    # critical path. One row per op per interval carries the count of the
    # violations it stands for; the alert still fires, the write path does not
    # pay for a stale budget.
    suppressed = _budget_violation_gate(op_name, org, namespace)
    if suppressed is None:
        return
    overage_ratio = round(loom_ms / budget_ms, 3) if budget_ms > 0 else 1e9
    row: dict[str, Any] = {
        "event_type": BUDGET_VIOLATED_EVENT,
        "org": org,
        "namespace": namespace,
        "agent": agent,
        "actor": "control-plane",
        "request_id": request_id,
        "operation": op_name,
        "elapsed_ms": elapsed_ms,
        "loom_ms": loom_ms,
        "budget_ms": budget_ms,
        "overage_ratio": overage_ratio,
    }
    if suppressed:
        row["suppressed_since_last"] = suppressed
    if transport:
        row["transport"] = transport
    if consumer:
        # Which client was slow; rides the event's payload.
        row["consumer"] = consumer
    events_stream.record(events_stream.BUDGET_VIOLATION_KIND, row)


BUDGET_VIOLATED_EVENT = "budget.violated"


@dataclass
class _Window:
    """One key's rate-limit window: when it began, the rows it wrote, and the
    violations counted since its last row."""

    start: float
    rows: int = 1
    suppressed: int = 0


# A key the cap drops loses only its own suppressed count.
_BUDGET_WINDOWS: TtlCache[str, _Window] = TtlCache(
    math.inf, name="transport.budget_windows", maxsize=10_000
)


def _budget_violation_gate(
    op_name: str, org: str = "", namespace: str = "", *, now: float | None = None
) -> int | None:
    """Rate limit for `budget.violated` rows, keyed by (op, org, namespace) so
    a tenant's SLO signal is never hidden by another tenant's storm. Within
    each window of `budget_violation_audit_interval_s` the first
    `budget_violation_audit_burst` violations write their own row; the rest
    are counted and ride on the next row as `suppressed_since_last`. Returns
    that count when this violation should be written, None when it was
    counted. Interval 0 writes every violation."""
    import time

    from server.settings import settings

    interval = float(settings.budget_violation_audit_interval_s)
    burst = max(1, int(settings.budget_violation_audit_burst))
    key = f"{op_name}\x1f{org}\x1f{namespace}"
    t = time.monotonic() if now is None else now
    if interval <= 0:
        return 0
    window = _BUDGET_WINDOWS.get(key)
    if window is None or t - window.start >= interval:
        _BUDGET_WINDOWS.put(key, _Window(start=t))
        return 0 if window is None else window.suppressed
    if window.rows < burst:
        window.rows += 1
        return 0
    window.suppressed += 1
    return None


async def emit_op_audit(
    *,
    op_name: str,
    request_id: str,
    org: str,
    namespace: str,
    actor: str,
    subject: dict[str, Any],
) -> None:
    """Best-effort audit row for an op declared `audit=True`, which the call does not
    wait to land (`audit.emit_unawaited`)."""
    from server.observability import audit

    await audit.emit_unawaited(
        event_type=op_name,
        org=org,
        namespace=namespace,
        actor=actor,
        subject=subject,
        request_id=request_id,
    )


class ValidationError(Exception):
    """The ledger's copy of pydantic's ValidationError:
    the same class name for `args.error_class`, and a message that is
    `field: message` per error rather than pydantic's "N validation errors
    for Model" headline — so `bounded_error`'s first line names the field
    that failed."""


def validation_note(errors: list[dict[str, Any]]) -> Exception:
    from server.observability.event_args import validation_error_text

    return ValidationError(validation_error_text(errors))


# The one error that stands for a list that cannot be written. It names no field.
_UNWRITTEN: dict[str, Any] = {"type": "validation_error", "msg": "Input validation failed"}


def validation_errors(e: Any) -> list[dict[str, Any]]:
    """The errors of a pydantic ValidationError that a refusal lists (`listed_errors`),
    as JSON-safe dicts.

    `e.errors()` keeps the raising exception object under `ctx.error` for a
    `value_error` (any `@model_validator` / `@field_validator` that raises
    ValueError), and the response encoder then fails on it — the client would see
    a 500 for what is a 422. `e.json()` is the serialiser pydantic itself
    guarantees. It writes no `input`, and only the errors listed are decoded from
    its text. A list that cannot be written is one error with a fixed message
    (`_UNWRITTEN`) and one log line that names the exception's class, never the
    exception's own text, which quotes the call's values."""
    try:
        text = e.json(include_url=False, include_input=False)
        return listed_errors(items_keeping_non_finite(text))
    except Exception as error:  # noqa: BLE001 — never let the error report itself fail
        log.warning("validation errors not listed: %s", type(error).__name__)
        return [dict(_UNWRITTEN)]


def errors_more(e: Any, listed: list[dict[str, Any]]) -> int:
    """How many errors of `e` the refusal that lists `listed` leaves out; 0 beside
    `_UNWRITTEN`, which stands for every error."""
    return 0 if listed == [_UNWRITTEN] else e.error_count() - len(listed)
