"""A read reply fitted to its reply budget, measured on what the transport sends.

The budget is the lowest of the call's `reply_chars`, the connection's `?reply_chars=` and,
over MCP, the live `mcp_reply_max_chars` (`reply_budget`). The transport binds it around
the handler (`read_envelope.bind_budget`) and fits the reply after its post-handler rows
(`fit_reply`), by the op's `ReplyShape`:

- `items` keeps the longest prefix of its lists in serve order, counts the rest in
  `cut.dropped`, clips at most one item that does not fit alone (in a text field,
  `ReplyShape.clip`), and names the call that reads the rest in `cut.next`: a parker's
  (`PARKERS`), else the shape's resume. A parker that cannot store the items leaves the
  reply cut with no `next`, which its `degraded` names (`CUT_NEXT_DROPPED`). A live item
  (`ReplyShape.live_paths`) is never clipped: one that does not fit is left out, and a
  reply whose first item is live (one with no stored item) is refused when that item does
  not fit whole. The live items a cut left out are read through the live handle their own
  parker stores (`LIVE_PARKERS`), named in `cut.next_live`, which is stored once the fit
  settles on its cut, and only for a connection that reaches its read; a handle that is
  not stored leaves the cut with no `next_live`, which its `degraded` names
  (`LIVE_HANDLE_UNSTORED`). A field rendered from a list the cut shortened or clipped in
  (`ReplyShape.derived`) is left out, and so is a continuation of the answer's own that
  the cut's `next` reads past (`ReplyShape.replaced_by_next`), which a cut that names
  none keeps. A shape's `lead` text is served before the items: a reply it alone
  overflows is cut in it, and one where it leaves no room for the first item, clipped or
  whole, serves it alone, each with every item left out. A list the shape pairs with an
  item list (`ReplyShape.paired`) keeps one entry per item: it is cut to the kept prefix,
  and a continuation skips past its entries with the items they ride beside. Before it
  cuts, it leaves out what its items carry beside their own fields (`ReplyShape.shed`),
  a step at a time from the last item, and sends a reply that then fits uncut unless its
  parker names the rest.
- `rows` drops trailing rows into `cut.dropped`, with no continuation.
- `ranges` cuts its text field, at the top level or nested (`document.text`), and leaves
  out the fields that describe the span it held (`ReplyShape.derived`).
- `self` (an op that fits itself) is cut only when its answer still does not fit, as a
  read op that declares no shape is. A shape that names the field holding the span its op
  paged (`ReplyShape.span`) offers its fields to narrow by only to an answer that holds
  one.
- `whole` is never cut: an answer that does not fit is refused.

A read op that declares no shape is cut in its largest top-level list, or its longest
top-level text when that is larger, as measured on the reply (`DEFAULT_SHAPE`).

Under any kind, what an answer holds beside the op's rows for its caller alone
(`ReplyShape.spare`: a search's private notes, a code answer's lessons) is left out of the
fit and put back after it, as far as the budget has room for it.

A shape that resumes by `OFFSET` continues a cut by replaying the call: its `cut.next`
is the call with the `ReplyResume` fields (`read_envelope.offset_next`), which name the
positions earlier pages served (the characters of the lead or text, then the items), the
characters of an item a page clipped, and the digest of the uncut answer. The replay's
handler answers as before, and the fit serves the answer from that position
(`read_envelope.skip_served`), budget or none, before it cuts the rest: following
`cut.next` until a reply has none serves every item once, and each character of a text
or a clipped item once. The shape a read op with none declared is cut by, the field that
leads and the digest are taken from the uncut answer (`resolved_shape`), so every page
counts the same positions; a replay whose answer digests otherwise is still served from
its position, with `set_changed`. The digest leaves out the item fields each call counts
anew (`ReplyShape.per_call`). An op whose answer rests on a ranking a model may set pins
it (`PINNERS`): once a reply is over its budget, its pin stores what the call ranked and
names it in arguments every replay sends, so no replay ranks again, and a pin that cannot
be stored cuts the reply with no `next`, which its `degraded` names (`CUT_NEXT_DROPPED`).
The `next` repeats the call's arguments, so a large call
spends their length on every page, and one whose arguments take more than half its page,
with no room left beside them for an item or the least page of its text, is cut with no
`next` rather than refused, except a text of whitespace alone, which is refused for the page
that holds its `next`. A cut an answer already carries (`cut`) is merged with the fit's,
never replaced. Its continuation is kept only while the fit leaves whole the text the
answer's op paged; a cut of that text also leaves out the count still to read, and the page
then says it no longer covers the whole text (`evidence.as_partial`). A reply within its
budget is sent as it is, unless its parker names a rest the answer does not hold (a parked
page that read part of its list): it is cut then, as one over its budget would be, keeping
what fits beside the continuation.

A cut keeps at least one item, clipped or whole, or a range's text through its first
non-blank character, or, when the cut names a continuation, one character of a text of
whitespace alone or a page of the whitespace before that first character when the page
cannot hold both: a reply that cannot is refused with `ReplyBudgetTooSmallError`, which
names the least budget that serves one with its continuation. Fitting measures the skeleton
once (twice when a reply holds stored and live items), each item once and a text by the
escaped length of its slices, and measures the whole reply only to find it over, to confirm
the result, to size the least reply that keeps a range's text, which bounds the cut, to
size a page of the whitespace that leads a text and the page after it, cut and whole, when
that least reply is over, and, for a refusal, the least reply that keeps an item, so a
large reply costs a few full measures.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from bisect import bisect_right
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cached_property
from itertools import accumulate
from typing import Any, Final, NamedTuple

from pydantic import BaseModel

from server.auth.jwt import AuthInfo
from server.code.app import search_cursor, task_hits
from server.core import escaped_text, evidence, request_work
from server.core.errors import ReplyBudgetTooSmallError
from server.core.read_envelope import (
    RESUME_ARGS,
    BoundBy,
    Cut,
    CutReason,
    Envelope,
    NextCall,
    ReplyBudget,
    Resumed,
    clip_field,
    continues,
    current_budget,
    lists_at,
    offset_next,
    reply_digest,
    serve_units,
    skip_served,
    value_at,
    with_clamp,
    with_values,
)
from server.memory.app import private_notes, procedure, search_pages
from server.memory.app.loom_search import parked
from server.memory.domain import prompt_fence
from server.observability import degradations, metrics
from server.operations.base import Operation
from server.operations.reply_shape import (
    DEFAULT_SHAPE,
    NARROW_HINTS,
    OFFSET,
    REPLY_CHARS_WIRE_MAX,
    REPLY_OFFSET_MAX,
    ReplyShape,
)
from server.settings import settings

log = logging.getLogger(__name__)

# Room for what grows between the skeleton a refusal measures and a retry's reply: the
# digits of counts and the length of a continuation's arguments.
MIN_MARGIN_CHARS: Final = 64
# Ends a clipped text. A `next` that replays the call reads on inside the clipped item
# (`reply_item_offset`); a parked page or an op's own continuation reads on after it.
CLIP_MARKER: Final = "…[clipped: read the item by its address]"
# The argument a parker's continuation sets on the call, and a value as long as the longest
# it writes there, so a reply measured with it seldom overflows once the real continuation
# is filled in: a page handle, or the cursor into a code search's pool.
_PLACEHOLDER_ARG: Final = ("page", "0" * 64)
_PLACEHOLDER_ARGS: Final[Mapping[str, tuple[str, str]]] = {
    "code.search": ("cursor", "0" * search_cursor.CUT_CURSOR_CHARS),
}
# The read of a live handle, which a connection reaches by its op alone (`render`).
_LIVE_READ: Final = NextCall(op="live.query")
# The tries a range cut makes while the continuation a cut names outgrows the one its
# least reply names, each shorter by what the last went over.
_RANGE_TRIES: Final = 4
# What a cut reply's `degraded` names when its parker could not store the items it left
# out, or its pin what its call ranked: its `cut` names no `next`, so they are not read
# again.
CUT_NEXT_DROPPED: Final = "cut_next_dropped"
# What it names when no live handle holds the live items it left out, for a connection
# that reaches the read of one: its `cut` names no `next_live`.
LIVE_HANDLE_UNSTORED: Final = "live_handle_unstored"

# The connection's `?reply_chars=`, bound per MCP request; None when it sends none.
_CONNECTION: ContextVar[int | None] = ContextVar("loom_connection_reply_chars", default=None)

# (dropped items as sent, in serve order; items kept) -> the call that reads the dropped
# ones, and with none dropped the call that reads what the answer itself left out (None
# for an answer that holds all it has)
ParkFn = Callable[[list[Any], int], Awaitable[NextCall | None]]
# () -> the arguments every replay of a cut call sends beside the call's own, naming what
# the call ranked as stored for the replays to read by key ({} for nothing to store)
PinFn = Callable[[], Awaitable[Mapping[str, Any]]]
# A call's arguments as validated, or the function that dumps them when a cut needs them.
Arguments = Mapping[str, Any] | Callable[[], Mapping[str, Any]]

# The ops whose parker reads the refs the request's renders noted (`parked.ref_book`).
_NOTING_OPS: Final = ("search.query", "knowledge.search")
# op -> a factory the transport calls once per cut reply with the handler's answer (its
# models, private attributes kept), the caller (None with authentication off) and the
# validated input the handler ran on. The parker it returns reads the answer's items by
# position, never the dropped wire items, which lost the private attributes a serve-time
# check reads.
PARKERS: dict[str, Callable[[Any, AuthInfo | None, BaseModel], ParkFn]] = {
    # The relevance searches park the hits a cut left out as references (`parked.park`),
    # and `memory.search` its dropped hits as a page of its own list.
    **{op: parked.parker(op) for op in (*_NOTING_OPS, "conversation.search")},
    "memory.search": search_pages.memory_search_parker,
    # A code search continues in the ranked pool its units were served from, and a bisect
    # parks the candidates it left out as references.
    "code.search": search_cursor.code_search_parker,
    "code.bisect_candidates": parked.parker("code.bisect_candidates"),
    # The ops that build each item from a memory search hit park the hits of the items a
    # cut leaves out as a page of `memory.search`'s format, which their `page` reads.
    "decision.precedents": search_pages.hit_list_parker(
        "decision.precedents", "precedents", "query"
    ),
    "memory.demonstrate": search_pages.hit_list_parker(
        "memory.demonstrate", "demonstrations", "query"
    ),
    "procedure.match": search_pages.hit_list_parker(
        "procedure.match", "matches", "situation", procedure.parked_goal_similarity
    ),
}
# The same, of the live items a cut of a relevance search left out
# (`ReplyShape.live_paths`): never parked with the rest, but stored as one live handle
# that `live.query` pages (`parked.park_live`).
LIVE_PARKERS: dict[str, Callable[[Any, AuthInfo | None, BaseModel], ParkFn]] = {
    op: parked.live_parker(op) for op in _NOTING_OPS
}
# op -> a factory the transport calls once per cut reply of an op continued by `OFFSET`,
# with the handler's answer, the caller and the validated input. Its answer rests on a
# ranking a model may set, which a replay must not run again: the pin it returns stores
# what the call ranked and names it in the arguments every replay of the cut sends. A pin
# a refused cut stored is left to expire.
PINNERS: dict[str, Callable[[Any, AuthInfo | None, BaseModel], PinFn]] = {
    # A task briefing is built around a code search's hits: a cut parks them.
    "code.context_pack": task_hits.pinner,
}


def parked_refs(op_name: str, budget: ReplyBudget) -> AbstractContextManager[object]:
    """The ref book a parker of `op_name` reads (`parked.ref_book`), bound around the
    handler and the fit; nothing for an op whose parker reads none, or a call with no
    budget, which is never cut."""
    parks = op_name in _NOTING_OPS and budget.chars is not None
    return parked.ref_book() if parks else nullcontext()


class InvalidConnectionParam(ValueError):
    """A connection's `?reply_chars=` that is not a whole number in range."""


# What a tool call on a connection whose `?reply_chars=` is malformed is answered.
CONNECTION_REFUSAL: Final = (
    f"reply_chars on the connection URL must be a whole number from 1 to {REPLY_CHARS_WIRE_MAX:,}."
)


def connection_reply_chars(query: Mapping[str, str]) -> int | None:
    """The connection's `?reply_chars=`, or None when it sends none. Raises
    `InvalidConnectionParam` for a value that is not a whole number from 1 to the wire
    maximum."""
    raw = query.get("reply_chars")
    if raw is None:
        return None
    # Its length bounded first: `int` refuses a digit string past its conversion limit.
    digits = raw.isascii() and raw.isdigit() and len(raw) <= len(str(REPLY_CHARS_WIRE_MAX))
    chars = int(raw) if digits else 0
    if not 1 <= chars <= REPLY_CHARS_WIRE_MAX:
        raise InvalidConnectionParam(CONNECTION_REFUSAL)
    return chars


def bind_connection(chars: int | None) -> None:
    """Bind the connection's `?reply_chars=` for the rest of the request."""
    _CONNECTION.set(chars)


def connection_chars() -> int | None:
    """The connection's `?reply_chars=` bound for the request, or None."""
    return _CONNECTION.get()


def reply_budget(
    requested: int | None,
    connection: int | None,
    *,
    mcp: bool,
    sent_form: Callable[[Any], Any] | None = None,
    sent_adds: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> ReplyBudget:
    """The lowest of the call's `reply_chars`, the connection's and, over MCP, the live
    `mcp_reply_max_chars`, read per call. A tie names the call, then the connection. With no
    bound at all (HTTP without `reply_chars`) there is no budget. Over MCP the budget says
    the reply is sent fenced (`ReplyBudget.fences_copied_text`) with the coverage sentence
    on a line of its own (`ReplyBudget.writes_coverage_line`), and holds how the reply
    writes an answer before it sends it and what it adds from the request (`sent_form`,
    `sent_adds`, `ReplyBudget.as_sent`)."""
    ceiling = settings.mcp_reply_max_chars if mcp else None
    named: tuple[tuple[int | None, BoundBy], ...] = (
        (requested, "call"),
        (connection, "connection"),
        (ceiling, "transport_ceiling"),
    )
    bounds = [(chars, bound) for chars, bound in named if chars is not None]
    if not bounds:
        return ReplyBudget()
    chars, bound_by = min(bounds, key=lambda bound: bound[0])
    clamped = requested if requested is not None and chars < requested else None
    return ReplyBudget(
        chars,
        bound_by,
        clamped,
        fences_copied_text=mcp,
        writes_coverage_line=mcp,
        sent_form=sent_form,
        sent_adds=sent_adds,
    )


def shape_of(op: Operation) -> ReplyShape | None:
    """How the transport fits `op`'s reply: its declared shape, else the default shape of
    a read op; None for any other op, whose reply is not fitted."""
    if op.reply_shape is not None:
        return op.reply_shape
    return DEFAULT_SHAPE if op.read_only else None


# The top-level fields a default cut never shortens: the envelope's, the notes the
# transport adds and an answer's own continuation.
_NOT_CUT: Final = frozenset({*Envelope.model_fields, "degraded", "did_you_mean", "next"})


def resolved_shape(payload: Mapping[str, Any], shape: ReplyShape, measure: Measure) -> ReplyShape:
    """`shape` as it cuts `payload`, an uncut answer, on every page of it: a shape that names
    no paths, or of an op that fits itself (an answer it did not fit is cut where it is
    largest), resolved to the list or text `_measured_shape` finds on it, and a lead to the
    field that holds the answer's text (`ReplyShape.lead_of`), or to none. The fields to
    narrow by of a shape that names a span narrow that span, which an answer its op did not
    page (a read at a past time) holds none of and may refuse."""
    if shape.kind == "self" or (shape.kind == "items" and not shape.paths):
        measured = _measured_shape(payload, measure)
        paged = shape.span is None or _paged_text(payload, shape) is not None
        return dataclasses.replace(
            shape, kind=measured.kind, paths=measured.paths, narrow=shape.narrow if paged else ()
        )
    lead = shape.lead_of(payload)
    return dataclasses.replace(shape, lead=(lead,) if lead is not None else ())


def _measured_shape(payload: Mapping[str, Any], measure: Measure) -> ReplyShape:
    """`DEFAULT_SHAPE` resolved on `payload`: `items` over its largest non-empty top-level
    list, else `ranges` over its longest top-level text, whichever is larger, each part
    measured once and none of `_NOT_CUT`, ties going to the first field. With neither,
    `ranges` with no field, which refuses."""
    largest: tuple[int, str] | None = None
    longest: tuple[int, str] | None = None
    for key, value in payload.items():
        if key in _NOT_CUT:
            continue
        if isinstance(value, list) and value:
            size = measure.item(value)
            largest = largest if largest is not None and largest[0] >= size else (size, key)
        elif isinstance(value, str):
            size = measure.text(value)
            longest = longest if longest is not None and longest[0] >= size else (size, key)
    if largest is not None and (longest is None or largest[0] >= longest[0]):
        return ReplyShape(kind="items", paths=(largest[1],))
    return ReplyShape(kind="ranges", paths=(longest[1],) if longest is not None else ())


@dataclass(frozen=True)
class Measure:
    """How a transport measures what it sends: `whole` measures a reply, and `ascii`
    says the measure writes non-ASCII text as escapes (MCP's `units.reply_chars`) rather
    than as itself (HTTP's compact JSON), which sets the length of an item and a text.
    `fenced` says the reply's structured content is sent fenced (MCP to a client whose
    model reads it, `lean_results.fence_structured`), so a list's item is measured fenced
    as `whole` measures it in the reply (`entries`)."""

    whole: Callable[[dict[str, Any]], int]
    ascii: bool
    # How the transport sends a fitted list it reshapes (`reply_shaping.shaped_measure`):
    # from the list's path and items, what the list sends once while it keeps an item (a
    # table's columns and constants; None for nothing) and each item's form. None for a
    # list sent as it is.
    form: Callable[[str, list[Any]], tuple[Any, list[Any]]] | None = None
    fenced: bool = False

    def item(self, value: Any) -> int:
        """`value` measured alone: its JSON and a separator, fenced when `fenced` as a value
        held under no key (`prompt_fence.fence_untrusted`). It measures what is no item of
        a fitted list: a call's arguments, a field with its name, a list whole. A fence is
        as long under any nonce. An item of a list is measured by `entries`, under the
        list's key."""
        if self.fenced:
            value, _ = prompt_fence.fence_untrusted(value, prompt_fence.new_nonce())
        return self._sent(value)

    def entries(self, path: str, items: list[Any]) -> list[int]:
        """Each of `items`, the list at `path`, as one more entry of it as it is sent
        (`form`), the first with what the list sends once while it keeps an item. When
        `fenced`, the list is fenced once, as the reply holds it
        (`prompt_fence.fence_untrusted`): under its own key, the last of `path`, by which
        the fence reads the fields of its records, or, for a table, its rows with its
        columns and constants, as the items they stand for, each part measured apart. An
        item then measures what `whole` counts for it, except one that takes its class
        from a record above the list, which is measured unfenced: the fit's last check is
        `whole`, which fences it."""
        head, forms = (None, items) if self.form is None else self.form(path, items)
        if self.fenced:
            nonce = prompt_fence.new_nonce()
            if head is None:
                key = path.rpartition(".")[2]
                forms = prompt_fence.fence_untrusted({key: forms}, nonce)[0][key]
            else:
                table, _ = prompt_fence.fence_untrusted({**head, "rows": forms}, nonce)
                head, forms = {name: table[name] for name in head}, table["rows"]
        sizes = [self._sent(sent) for sent in forms]
        if sizes and head is not None:
            sizes[0] += self._sent(head)
        return sizes

    def entry(self, path: str, item: Any) -> int:
        """`item` as the one entry of the list at `path`, as it is sent."""
        return self.entries(path, [item])[0]

    def _sent(self, value: Any) -> int:
        """`value` as one more entry of a list, as it is: its JSON and a separator."""
        if self.ascii:
            return len(json.dumps(value, default=str)) + 2
        return len(_compact(value)) + 1

    def text(self, value: str) -> int:
        """The escaped length of `value` without its quotes."""
        return escaped_text.escaped_len(value, ascii=self.ascii)

    def prefix(self, text: str, room: int) -> int:
        """The longest prefix of `text` whose escaped form takes at most `room`
        characters."""
        return escaped_text.fitting_end(text, 0, len(text), room, ascii=self.ascii)


def _compact(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, default=str)


HTTP_MEASURE: Final = Measure(whole=lambda payload: len(_compact(payload)), ascii=False)


@dataclass(frozen=True)
class Fitted:
    """A reply as fitted: the payload to send, the items it left out in serve order (those
    earlier pages served, then those the cut dropped), the fit's own cut (None when it cut
    nothing) and, for each list the reply holds less of than the answer, its path with the
    answer's items the reply holds, as (first, end), and the items the answer held. `kept`
    leaves out the item an earlier page served in part, whose rest the page holds, and
    `carried` counts it: the items the reply carries any of."""

    payload: dict[str, Any]
    dropped: list[Any] = dataclasses.field(default_factory=list)
    cut: Cut | None = None
    kept: dict[str, tuple[int, int, int]] = dataclasses.field(default_factory=dict)
    carried: dict[str, tuple[int, int, int]] = dataclasses.field(default_factory=dict)
    # Of `dropped`, the count of live items (`ReplyShape.live_paths`), and whether a live
    # handle holds them (`cut.next_live`).
    live_dropped: int = 0
    live_handle: bool = False


class ResumeAt(NamedTuple):
    """Where a replayed call's earlier pages stopped (`ReplyResume`): the positions they
    served, the characters of the item there they served, and the digest of the answer
    the first page was cut from (None when the call sent none)."""

    offset: int
    item_offset: int = 0
    digest: str | None = None


@dataclass(frozen=True)
class _Offset:
    """A page of an answer continued by offset: the call's `reply_offset` (positions of the
    uncut answer earlier pages served), the answer from there and the digest the page's
    continuation names (the first page's)."""

    at: int
    resumed: Resumed
    digest: str

    @property
    def items_at(self) -> int:
        """The position of the first item the page holds: past the text."""
        return self.at + len(self.resumed.text)


@dataclass(kw_only=True)
class _Fit:
    """One fitting: what every strategy reads."""

    payload: dict[str, Any]
    bound_by: BoundBy
    chars: int
    reason: CutReason
    op: str
    arguments: Arguments
    shape: ReplyShape
    measure: Measure
    result: Any
    park: ParkFn | None
    render: Callable[[NextCall], dict[str, Any] | None]
    park_live: ParkFn | None = None
    # The text field the answer's op paged (`_paged_text`), where the answer's own
    # `cut.next` reads on from; None for an answer no op paged.
    paged: str | None = None
    # The page of an answer continued by offset; None for any other shape.
    offset: _Offset | None = None
    # A cut of an answer continued by offset that names no replay: the call's arguments,
    # which its `next` repeats, leave the page no room, or its pin could not be stored
    # (`fit_reply`).
    plain: bool = False
    # Why the parker could not store the items a cut left out: each later step of the
    # cut is made with no `next`, rather than trying the store again (`_cut_items`).
    park_error: Exception | None = None

    @cached_property
    def keeps_page(self) -> bool:
        """Whether the fit leaves whole the text the answer's op paged, so the answer's own
        continuation, the count still to read and its claim to the whole text still hold."""
        return self.paged is not None and self.paged not in self.shape.paths

    @cached_property
    def stale(self) -> tuple[str, ...]:
        """The parts of the cut the answer carried that the fit makes untrue: none while it
        keeps the page; once it cuts the paged text, the continuation and the count still to
        read, which start where the uncut text ended; of an answer no op paged, the
        continuation, which reads on past what the fit leaves out."""
        if self.paged is None:
            return ("next",)
        return () if self.keeps_page else ("next", "remaining")

    @cached_property
    def args(self) -> Mapping[str, Any]:
        """The call's arguments, dumped once a cut needs them."""
        return self.arguments() if callable(self.arguments) else self.arguments

    @property
    def large_call(self) -> bool:
        """Whether the call's arguments, which a replay's `next` repeats, take more than
        half the page."""
        return 2 * self.measure.item(dict(self.args)) > self.chars

    def refuse(self, size: int) -> ReplyBudgetTooSmallError:
        return ReplyBudgetTooSmallError(
            min_reply_chars=size + MIN_MARGIN_CHARS,
            bound_by=self.bound_by,
            chars=self.chars,
            narrow=self.shape.narrow_for(self.payload),
            hints=NARROW_HINTS,
        )

    def with_cut(
        self,
        payload: dict[str, Any],
        cut: Cut,
        next_call: NextCall | None,
        next_live: NextCall | None = None,
    ) -> dict[str, Any]:
        """`payload` marked cut, merged with what still holds of the cut the answer carried
        (`_merged_cut`), its continuations rendered for the connection, without the
        answer's own continuations its `next` reads past (`ReplyShape.replaced_by_next`),
        and the answer's own continuation field (`ReplyShape.resume_field`) set to the
        continuation's argument, or to null when it has none: the field pointed past what
        the cut left out."""
        merged = _merged_cut(self.payload.get("cut"), cut, stale=self.stale)
        rendered = self.render(next_call) if next_call is not None else None
        if rendered is not None:
            merged["next"] = rendered
            payload = without(payload, self.shape.replaced_by_next)
        rendered_live = self.render(next_live) if next_live is not None else None
        if rendered_live is not None:
            merged["next_live"] = rendered_live
        out = {**payload, "truncated": True, "cut": merged}
        if self.paged is not None and not self.keeps_page:
            out = evidence.as_partial(out)
        if self.shape.resume_field is not None:
            field, argument = self.shape.resume_field
            out[field] = next_call.arguments.get(argument) if next_call is not None else None
        return out

    @property
    def skipped(self) -> list[Any]:
        """The items earlier pages of an answer continued by offset served whole."""
        return self.offset.resumed.skipped if self.offset is not None else []

    def first_clip(self, item: Any, path: str) -> str | None:
        """The field a cut clips in `item`, the first item the reply holds, of the list at
        `path`: of a page continued by offset, the field the uncut item is clipped in on
        every page."""
        if self.offset is not None:
            return self.offset.resumed.first_clip
        return _clip_field(item, path, self.shape)

    def replay_from(self, offset: int, item_offset: int = 0) -> NextCall | None:
        """The replay that serves an answer continued by offset from position `offset`,
        and `item_offset` characters into the item there; None for a `plain` cut."""
        assert self.offset is not None
        if self.plain:
            return None
        return offset_next(
            self.op, self.args, offset=offset, item_offset=item_offset, digest=self.offset.digest
        )

    async def next_call(
        self, items: list[Any], is_live: Sequence[bool], k: int, clipped: int | None = None
    ) -> NextCall | None:
        """The call that reads the stored items a cut that keeps the first `k` of `items`
        leaves out, `is_live` marking the live ones, the last kept clipped to `clipped`
        characters when it was: a parker's, given those items and the count of stored items
        kept, else the resume's from that count. Rows have none, and nor has a cut that
        leaves out live items alone, which only `next_live` reads. An answer continued by
        offset reads on inside a clipped item."""
        stored = [item for item, live in zip(items[k:], is_live[k:], strict=True) if not live]
        if self.shape.kind == "rows" or (not stored and any(is_live[k:])):
            return None
        kept = k - sum(is_live[:k])
        if self.park is not None:
            return await self.park(stored, kept)
        if self.offset is not None:
            if clipped is not None:
                return self.replay_from(
                    self.offset.items_at, self.offset.resumed.item_offset + clipped
                )
            return self.replay_from(self.offset.items_at + kept) if stored else None
        if callable(self.shape.resume):
            return self.shape.resume(self.args, self.result, kept)
        return None

    def text_next(self, kept: int) -> NextCall | None:
        """The call that reads a text on from the `kept` characters a cut keeps: the
        replay of an answer continued by offset, else the resume hook's."""
        if self.offset is not None:
            return self.replay_from(self.offset.at + kept)
        resume = self.shape.resume
        return resume(self.args, self.result, kept) if callable(resume) else None

    def placeholder(self) -> NextCall | None:
        """A continuation at least as long as most real ones, for the skeleton's measure;
        None when the reply can have none."""
        if self.shape.kind == "rows" or (self.park is None and self.shape.resume is None):
            return None
        if self.park is None and self.offset is not None:
            return self.replay_from(REPLY_OFFSET_MAX, REPLY_OFFSET_MAX)
        name, value = _PLACEHOLDER_ARGS.get(self.op, _PLACEHOLDER_ARG)
        return NextCall(op=self.op, arguments={**self.args, name: value})

    def placeholders(
        self, is_live: Sequence[bool], k: int
    ) -> tuple[NextCall | None, NextCall | None]:
        """The `next` and `next_live` placeholders of a cut that keeps the first `k` items,
        as long as the real ones, for a measure; `is_live` marks the live items in serve
        order. No `next` when only live items are left out."""
        live_left_out = sum(is_live[k:])
        stored = len(is_live) - k - live_left_out
        return (
            self.placeholder() if stored or not live_left_out else None,
            self.live_placeholder(live_left_out),
        )

    @cached_property
    def live_reached(self) -> bool:
        """Whether the live items a cut leaves out can be stored: the op has a live parker
        and the connection reaches the read of a live handle. A handle no reply can name is
        never stored."""
        return self.park_live is not None and self.render(_LIVE_READ) is not None

    def live_placeholder(self, live_count: int) -> NextCall | None:
        """A live continuation at least as long as the one `parked.park_live` names for
        `live_count` items, for a measure; None when no live handle can be stored."""
        if not live_count or not self.live_reached:
            return None
        return parked.live_next(self.args, _PLACEHOLDER_ARG[1], live_count)


async def fit_reply(
    payload: dict[str, Any],
    budget: ReplyBudget,
    *,
    op: str,
    args: Arguments,
    shape: ReplyShape,
    measure: Measure,
    park: ParkFn | None = None,
    result: Any = None,
    render: Callable[[NextCall], dict[str, Any] | None] | None = None,
    resume_at: ResumeAt | None = None,
    park_live: ParkFn | None = None,
    pin: PinFn | None = None,
) -> Fitted:
    """`payload` fitted to `budget` by `shape`, measured by `measure`. A call's `reply_chars`
    that a lower bound clamped is named in `applied`. `args` are the call's arguments as
    validated, or the function that dumps them, called only when a cut needs them; `result`
    the handler's answer (a resume hook reads it), `park` the parker of the dropped items,
    or of the rest of an answer that holds part of a list, `park_live` the parker of the
    dropped live items (`ReplyShape.live_paths`), which `park` never gets, `render` the
    continuation as the connection calls it (HTTP's `{op, arguments}` when None),
    `resume_at` where the earlier pages of a call replayed by an `OFFSET` shape stopped,
    from which the answer is served with no budget too, and `pin` the pin of what the call
    ranked, which a cut of an answer continued by offset stores once, its arguments sent by
    every replay; one that cannot store cuts with no `next`. Each list the shape pairs with an
    item list (`ReplyShape.paired`) is cut to the same prefix as those items and, on a
    continuation, skipped past by as many entries. Raises `ReplyBudgetTooSmallError` when
    no cut keeps an item, clipped or whole, or a range's text through its first non-blank
    character or a page of the whitespace before it, or a `whole` reply does not fit."""
    if budget.chars is None and resume_at is None:
        return Fitted(payload)
    if budget.clamped_from is not None:
        payload = with_clamp(payload, budget)
    offset: _Offset | None = None
    if shape.resume == OFFSET and resume_at is not None:
        shape, offset = _resumed(payload, shape, measure, resume_at)
        payload = offset.resumed.payload
    if budget.chars is None:
        return _served(payload, shape, offset)
    size = measure.whole(payload)
    # Given nothing dropped, a parker names the rest of an answer that holds part of a list.
    if size <= budget.chars and (park is None or await park([], 0) is None):
        return _served(payload, shape, offset)
    paged = _paged_text(payload, shape)
    if offset is None:
        shape = resolved_shape(payload, shape, measure)
        if shape.resume == OFFSET:
            shape, offset = _resumed(payload, shape, measure, ResumeAt(0))
    plain = False
    if pin is not None and offset is not None:
        try:
            args = _with_arguments(args, await pin())
        except Exception as e:  # noqa: BLE001 — a failed pin store must not fail the cut reply
            # A replay without its pin would rank again: the cut names no `next`.
            log.warning("%s reply cut pin not stored (fail-open): %s", op, e)
            payload, plain = degradations.noted(payload, op, CUT_NEXT_DROPPED, e), True
    bound_by = budget.bound_by
    assert bound_by is not None  # a budget that holds chars names what set it
    fit = _Fit(
        payload=payload,
        bound_by=bound_by,
        chars=budget.chars,
        reason=budget.cut_reason,
        op=op,
        arguments=args,
        shape=shape,
        measure=measure,
        result=result,
        park=park,
        render=render or (lambda call: {"op": call.op, "arguments": call.arguments}),
        paged=paged,
        offset=offset,
        plain=plain,
        park_live=park_live,
    )
    if shape.kind == "whole":
        raise fit.refuse(size)
    if shape.shed is not None:
        shed = await _shed_fit(fit, size)
        if isinstance(shed, Fitted):
            return shed
        fit = shed
    try:
        return await _cut(fit)
    except ReplyBudgetTooSmallError as refused:
        if fit.offset is None or fit.park is not None or fit.plain or not fit.large_call:
            raise
        # A replay's `next` repeats the call's arguments: a large call whose page has no room
        # for them beside an item, or the least page of its text, is cut with no `next`, and
        # is refused, for the least budget that holds the `next`, only when it holds nothing
        # even so.
        try:
            return await _cut(dataclasses.replace(fit, plain=True))
        except ReplyBudgetTooSmallError:
            raise refused from None


async def _shed_fit(fit: _Fit, size: int) -> _Fit | Fitted:
    """`fit`'s reply, `size` characters as measured whole, with what its items carry beside
    their own fields left out (`ReplyShape.shed`): as much as its items measure it over by,
    then, when the whole reply still measures over, all of it. A reply that then fits is
    served uncut as `fit_reply` serves one, when no parker names the rest of the answer;
    else the fit of the reply as shed, under the arguments already dumped, which the cut
    then names the rest of. A reply whose items carry nothing to shed is left to the cut
    after one pass."""
    shed = fit.payload
    for over in (size - fit.chars, None):
        lean = _shed(fit, over)
        if lean is None:
            return fit
        shed = lean
        if fit.measure.whole(lean) <= fit.chars:
            if fit.park is None or await fit.park([], 0) is None:
                return _served(lean, fit.shape, fit.offset)
            break
    return dataclasses.replace(fit, payload=shed, arguments=fit.args)


def _shed(fit: _Fit, over: int | None) -> dict[str, Any] | None:
    """The reply with what its items carry beside their own fields left out
    (`ReplyShape.shed`) while it is `over` its budget by that many characters as its
    items measure, or wholly when `over` is None: each pass over the items, the last in
    serve order first, sheds one step of each, until a pass sheds nothing. None when no
    item sheds anything."""
    shed = fit.shape.shed
    assert shed is not None
    lists = {path: list(items) for path, items in lists_at(fit.payload, fit.shape.paths)}
    shedding, shed_any = True, False
    while shedding and (over is None or over > 0):
        shedding = False
        for path, items in reversed(lists.items()):
            for i in reversed(range(len(items))):
                if over is not None and over <= 0:
                    break
                lean = shed(fit.args, items[i], fit.render)
                if lean is None:
                    continue
                if over is not None:
                    over -= fit.measure.entry(path, items[i]) - fit.measure.entry(path, lean)
                items[i], shedding, shed_any = lean, True, True
    return with_values(fit.payload, lists) if shed_any else None


def _with_arguments(args: Arguments, pinned: Mapping[str, Any]) -> Arguments:
    """`args` with the `pinned` arguments set over them, still dumped only when a cut needs
    them."""
    if not pinned:
        return args
    return lambda: {**(args() if callable(args) else args), **pinned}


async def _cut(fit: _Fit) -> Fitted:
    """`fit`'s reply cut by its shape: in its lists, or in its text (a range's, or a lead
    that alone overflows)."""
    if fit.shape.kind == "rows" or (fit.shape.kind == "items" and not _lead_overflows(fit)):
        return await _fit_items(fit)
    return await _fit_range(fit, lead=fit.shape.kind == "items")


def _resumed(
    payload: dict[str, Any], shape: ReplyShape, measure: Measure, at: ResumeAt
) -> tuple[ReplyShape, _Offset]:
    """`payload`, an answer of an `OFFSET` shape, served from `at`: the shape resolved on
    the uncut answer, so every page counts the same positions (`resolved_shape`), and the
    page (`read_envelope.skip_served`), with each paired list (`ReplyShape.paired`) past
    the entries of the items earlier pages served. When the digest of the replayed answer
    differs from the one `at` names (`reply_set`), the page says `set_changed`."""
    shape = resolved_shape(payload, shape, measure)
    units = serve_units(payload, kind=shape.kind, paths=shape.paths, lead=shape.lead_of(payload))
    paired_lists = _paired_lists(payload, shape)
    digest = reply_digest(units, shape.per_call, [held for _, _, held in paired_lists])
    resumed = skip_served(
        payload,
        units,
        paths=shape.paths,
        offset=at.offset,
        item_offset=at.item_offset,
        clip=shape.clip if shape.kind == "items" else (),
    )
    page = with_values(
        resumed.payload,
        {
            paired_list: held[resumed.skipped_by_path.get(path, 0) :]
            for path, paired_list, held in paired_lists
        },
    )
    if at.digest is not None and at.digest != digest:
        page["set_changed"] = True
    resumed = dataclasses.replace(resumed, payload=page)
    return shape, _Offset(at.offset, resumed, at.digest or digest)


def _paired_lists(
    payload: Mapping[str, Any], shape: ReplyShape
) -> list[tuple[str, str, list[Any]]]:
    """The lists `shape` pairs with one of its lists (`ReplyShape.paired`), as (that list's
    path, the paired list's, the paired list), each one `payload` holds."""
    return [
        (path, paired_list, held)
        for path, paired_list in shape.paired
        if isinstance(held := value_at(payload, paired_list), list)
    ]


def _with_lists(
    payload: dict[str, Any], shape: ReplyShape, lists: Mapping[str, list[Any]]
) -> dict[str, Any]:
    """`payload` with the list at each path of `lists` replaced by a prefix of it, and each
    list paired with one of them (`ReplyShape.paired`) cut to that prefix's length."""
    paired = {
        paired_list: held[: len(lists[path])]
        for path, paired_list, held in _paired_lists(payload, shape)
        if path in lists
    }
    return with_values(payload, {**lists, **paired})


def _served(payload: dict[str, Any], shape: ReplyShape, offset: _Offset | None) -> Fitted:
    """`payload` sent as it is: of a page continued by offset, with the items earlier pages
    served left out of it (`Fitted.dropped`, `Fitted.kept`)."""
    if offset is None:
        return Fitted(payload)
    lists = lists_at(payload, shape.paths)
    held = sum(len(items) for _, items in lists)
    return _spanned(payload, offset.resumed.skipped, None, lists, held, offset)


def _lead_overflows(fit: _Fit) -> bool:
    """Whether the reply with the shape's lead text whole and every item left out still
    overflows, so the cut falls in the lead."""
    if fit.shape.lead_of(fit.payload) is None:
        return False
    lists = lists_at(fit.payload, fit.shape.paths)
    held = sum(len(items) for _, items in lists)
    empty = _with_lists(fit.payload, fit.shape, {path: [] for path, _ in lists})
    skeleton = fit.with_cut(empty, Cut(reason=fit.reason, dropped=held), fit.placeholder())
    return fit.measure.whole(skeleton) > fit.chars


def _paged_text(payload: Mapping[str, Any], shape: ReplyShape) -> str | None:
    """The text field `payload`'s op paged, when the answer holds the span it names
    (`ReplyShape.span`); None for an answer its op did not page."""
    if shape.span is None or payload.get(shape.span) is None:
        return None
    return shape.paths[0]


def _merged_cut(own: Any, cut: Cut, *, stale: tuple[str, ...]) -> dict[str, Any]:
    """`cut` as the reply carries it, merged with `own`, the cut the answer already
    carried (a dumped `Cut`, or None), without its `stale` parts (`_Fit.stale`): `own`'s
    reason and the items each left out or clipped summed, a null count counting none."""
    out = cut.model_dump(exclude_none=True)
    if not isinstance(own, dict):
        return out
    merged = {k: v for k, v in own.items() if k not in stale}
    for count in ("dropped", "clipped", "remaining"):
        if merged.get(count) is not None or count in out:
            merged[count] = (merged.get(count) or 0) + (out.get(count) or 0)
    return merged


# ------------------------------------------------------------------------- items and rows


def without(payload: dict[str, Any], fields: Sequence[str]) -> dict[str, Any]:
    """`payload` without the field at each dotted path, copying only the dicts on the way;
    a path that is missing is skipped."""
    out = dict(payload)
    for field in fields:
        *parents, last = field.split(".")
        node = out
        for key in parents:
            child = node.get(key)
            if not isinstance(child, dict):
                break
            node[key] = dict(child)
            node = node[key]
        else:
            node.pop(last, None)
    return out


def derived_of(shape: ReplyShape, paths: Iterable[str]) -> list[str]:
    """The fields `shape` renders from the lists at `paths` (`ReplyShape.derived`)."""
    cut = set(paths)
    return [field for path, fields in shape.derived if path in cut for field in fields]


async def _fit_items(fit: _Fit) -> Fitted:
    lists = lists_at(fit.payload, fit.shape.paths)
    flat = [item for _, items in lists for item in items]
    is_live, stored = _live_flags(fit, lists)
    # The list of the first item in serve order, which a clip measures it in.
    first = next((path for path, items in lists if items), "")
    empty = _shortened(fit, lists, flat, 0, False)
    base = _skeleton(fit, empty, is_live, 0)
    key = fit.first_clip(flat[0], first) if flat else None
    # A list's paired entries ride with their items, and its derived fields with its last
    # item: the skeleton left them out.
    riding = _riding_sizes(fit, lists)
    sizes = [size for path, items in lists for size in fit.measure.entries(path, items)]
    lean = _lean_skeleton(fit, empty, is_live, stored)
    # A reply that keeps its one stored item alone, clipped or whole, before live items
    # leaves out live items alone: its first item is measured against the lean skeleton.
    head = lean if lean is not None and stored == 1 else base
    all_stored = _all_stored_size(lean, stored, sizes, riding)
    k, used = 0, base
    if all_stored is not None and all_stored <= fit.chars:
        # Every stored item fits whole: the cut leaves out live items alone, and each live
        # item after them is measured as such a cut is.
        k, used = stored, all_stored
    if k == 0 and head > fit.chars:
        raise await _too_small(fit, lists, is_live, flat, key, head, all_stored)
    for size in sizes[k:]:
        used += size + riding.get(k, 0)
        if used > fit.chars:
            break
        k += 1
    room, clip = fit.chars - head, None
    if k == 0 and flat and head + fit.measure.entry(first, flat[0]) + riding.get(0, 0) <= fit.chars:
        # The first item's size counted the head of a table of every item (`Measure.form`),
        # with columns that only later items carry: a table of it alone may fit, and
        # `whole` decides.
        k = 1
    if k == 0 and flat:
        # The first item does not fit whole: it is clipped, or a page that holds lead text
        # serves that text alone, or the reply of no item that would be left is refused for
        # the least reply that keeps one.
        clip = _clipped(flat[0], key, first, room, fit)
        if clip is None:
            alone = await _lead_alone(fit, lists, is_live, flat)
            if alone is None:
                raise await _too_small(fit, lists, is_live, flat, key, head, all_stored)
            return alone
        k = 1
    while True:
        items = [clip[0], *flat[1:]] if clip is not None else flat
        payload, cut = await _cut_items(fit, lists, is_live, items, k, clip[1] if clip else None)
        size = fit.measure.whole(payload)
        if size <= fit.chars:
            break
        if k > 1:
            # The filled continuation or counts outgrew the placeholder: one item fewer, and
            # the tail parked again from there. A blob an earlier step parked is left to expire.
            k -= 1
            continue
        # The one item left still does not fit: it is clipped shorter by the excess, or the
        # page serves its lead text alone, or the reply of no item that would be left is
        # refused for this one's size.
        if clip is None:
            room = fit.measure.entry(first, flat[0]) if flat else 0
        room -= size - fit.chars
        clip = _clipped(flat[0], key, first, room, fit) if flat else None
        if clip is None:
            alone = await _lead_alone(fit, lists, is_live, flat)
            if alone is None:
                if fit.park is None and flat:
                    # Without a parker the least reply is exact: named rather than this size.
                    size = await _least_kept(fit, lists, is_live, flat, key, head)
                raise fit.refuse(size)
            return alone
    return await _fitted(fit, lists, is_live, flat, k, payload, cut)


def _live_flags(fit: _Fit, lists: list[tuple[str, list[Any]]]) -> tuple[list[bool], int]:
    """Whether each of `lists`' items, in serve order, is live (`ReplyShape.live_paths`),
    and how many are stored. Live lists come last, so the stored items lead."""
    is_live = [path in fit.shape.live_paths for path, items in lists for _ in items]
    return is_live, is_live.count(False)


def _skeleton(fit: _Fit, empty: dict[str, Any], is_live: list[bool], k: int) -> int:
    """The size of `empty`, the reply that keeps no item, marked cut with every item left
    out and the continuations a cut that keeps the first `k` items names, as long as the
    real ones (`_Fit.placeholders`)."""
    marked = Cut(reason=fit.reason, dropped=len(is_live))
    return fit.measure.whole(fit.with_cut(empty, marked, *fit.placeholders(is_live, k)))


def _lean_skeleton(
    fit: _Fit, empty: dict[str, Any], is_live: list[bool], stored: int
) -> int | None:
    """The skeleton of a cut that keeps every one of the `stored` stored items and leaves
    out live ones, which names the live items' continuation alone: such a cut names no
    `next`. None for a reply that holds no stored item before live ones, whose cuts are
    all measured against the skeleton that keeps no item."""
    return _skeleton(fit, empty, is_live, stored) if 0 < stored < len(is_live) else None


def _all_stored_size(
    lean: int | None, stored: int, sizes: list[int], riding: Mapping[int, int]
) -> int | None:
    """The size of the reply that keeps every one of the `stored` stored items whole and
    leaves out every live one: the lean skeleton `lean` (`_lean_skeleton`) and the stored
    items with what rides beside them. None when there is no lean skeleton."""
    if lean is None:
        return None
    return lean + sum(sizes[:stored]) + sum(size for at, size in riding.items() if at < stored)


async def _too_small(
    fit: _Fit,
    lists: list[tuple[str, list[Any]]],
    is_live: list[bool],
    flat: list[Any],
    key: str | None,
    head: int,
    all_stored: int | None,
) -> ReplyBudgetTooSmallError:
    """The refusal of a reply that keeps no item, for the least reply that keeps one: its
    first item alone, clipped in `key` when it can be, over the skeleton `head`, or, when
    `all_stored` names its size, every stored item whole before live ones, if smaller."""
    least = await _least_kept(fit, lists, is_live, flat, key, head) if flat else head
    return fit.refuse(least if all_stored is None else min(least, all_stored))


async def _fitted(
    fit: _Fit,
    lists: list[tuple[str, list[Any]]],
    is_live: list[bool],
    flat: list[Any],
    k: int,
    payload: dict[str, Any],
    cut: Cut,
) -> Fitted:
    """The fit's answer: `payload`, the cut that keeps the first `k` of `flat`, with the
    live placeholder it was measured with replaced by the call that reads the live handle
    holding the live items it left out, stored here once, for the cut the fit settled on,
    or, when no handle is stored, by a note of that in its `degraded`
    (`LIVE_HANDLE_UNSTORED`). Either is no longer than the placeholder, so the reply
    still fits."""
    live = [item for item, flag in zip(flat[k:], is_live[k:], strict=True) if flag]
    park_live = fit.park_live if fit.live_reached else None
    rendered = None
    if live and fit.park_error is None and park_live is not None:
        next_live = await park_live(live, sum(is_live[:k]))
        rendered = fit.render(next_live) if next_live is not None else None
        marks = {name: value for name, value in payload["cut"].items() if name != "next_live"}
        if rendered is None:
            payload = degradations.noted({**payload, "cut": marks}, fit.op, LIVE_HANDLE_UNSTORED)
        else:
            payload = {**payload, "cut": {**marks, "next_live": rendered}}
    return _spanned(
        payload,
        [*fit.skipped, *flat[k:]],
        cut,
        lists,
        k,
        fit.offset,
        live_dropped=len(live),
        live_handle=rendered is not None,
    )


async def _lead_alone(
    fit: _Fit, lists: list[tuple[str, list[Any]]], is_live: list[bool], flat: list[Any]
) -> Fitted | None:
    """The page of an answer continued by offset that holds lead text but no room for its
    first item, clipped or whole: the text with every item left out, and the replay that
    reads from the first item. None, for the caller to refuse, when the page holds no lead
    text, since its continuation would read the same position again, or the text alone
    does not fit."""
    if fit.offset is None or fit.shape.lead_of(fit.payload) is None:
        return None
    payload, cut = await _cut_items(fit, lists, is_live, flat, 0, None)
    if fit.measure.whole(payload) > fit.chars:
        return None
    return await _fitted(fit, lists, is_live, flat, 0, payload, cut)


def _riding_sizes(fit: _Fit, lists: list[tuple[str, list[Any]]]) -> dict[int, int]:
    """For the serve-order index of an item, the room a reply keeping it takes beside it:
    the sum of its `paired` entries, one in each list paired with its list
    (`ReplyShape.paired`), and, for a list's last item, the fields rendered from the list
    (`ReplyShape.derived`)."""
    sizes: dict[int, int] = {}
    paired_lists = _paired_lists(fit.payload, fit.shape)
    end = 0
    for path, items in lists:
        for of, paired_list, held in paired_lists:
            if of == path:
                riding = fit.measure.entries(paired_list, held[: len(items)])
                for i, size in enumerate(riding, start=end):
                    sizes[i] = sizes.get(i, 0) + size
        end += len(items)
        fields = [(f, value_at(fit.payload, f)) for f in derived_of(fit.shape, (path,))]
        size = sum(fit.measure.item({f: v}) for f, v in fields if v is not None)
        if items and size:
            sizes[end - 1] = sizes.get(end - 1, 0) + size
    return sizes


def _spanned(
    payload: dict[str, Any],
    dropped: list[Any],
    cut: Cut | None,
    lists: list[tuple[str, list[Any]]],
    k: int,
    offset: _Offset | None,
    *,
    live_dropped: int = 0,
    live_handle: bool = False,
) -> Fitted:
    """The reply `payload` holding the first `k` of `lists`' items in serve order, with
    its `Fitted.kept` and `Fitted.carried`."""
    return Fitted(
        payload,
        dropped,
        cut,
        kept=_kept_counts(lists, k, offset),
        carried=_kept_counts(lists, k, offset, in_part=True),
        live_dropped=live_dropped,
        live_handle=live_handle,
    )


def _kept_counts(
    lists: list[tuple[str, list[Any]]],
    k: int,
    offset: _Offset | None = None,
    *,
    in_part: bool = False,
) -> dict[str, tuple[int, int, int]]:
    """The path of each list the reply holds less of than the answer, when it holds the
    first `k` of `lists`' items in serve order, with the answer's items it holds, as
    (first, end), and all it held: of a page continued by offset, past the items earlier
    pages served, its first item too when they served it in part, unless `in_part` counts
    the rest of that item the page holds as an item it holds."""
    out: dict[str, tuple[int, int, int]] = {}
    continued = not in_part and offset is not None and offset.resumed.item_offset > 0
    for path, items in lists:
        start = offset.resumed.skipped_by_path.get(path, 0) if offset is not None else 0
        end = start + min(max(k, 0), len(items))
        first = start + 1 if continued and items else start
        continued = continued and not items
        if end < start + len(items) or first:
            out[path] = (min(first, end), end, start + len(items))
        k -= len(items)
    return out


def _shortened(
    fit: _Fit, lists: list[tuple[str, list[Any]]], items: list[Any], k: int, clipped: bool
) -> dict[str, Any]:
    """The reply holding the first `k` of `items` (the lists' items in serve order, the
    first clipped when `clipped`), without the fields rendered from a list it shortened or
    clipped in."""
    at, by_path, cut_paths = 0, {}, []
    for path, held in lists:
        by_path[path] = items[at : at + len(held)][: max(k - at, 0)]
        # The clipped item is the first in serve order: that of the first list with items.
        if len(by_path[path]) < len(held) or (clipped and held and at == 0):
            cut_paths.append(path)
        at += len(held)
    payload = without(
        _with_lists(fit.payload, fit.shape, by_path), derived_of(fit.shape, cut_paths)
    )
    if fit.shape.kind == "rows" and "row_count" in payload:
        payload["row_count"] = k
    return payload


async def _cut_items(
    fit: _Fit,
    lists: list[tuple[str, list[Any]]],
    is_live: list[bool],
    items: list[Any],
    k: int,
    clipped: int | None,
) -> tuple[dict[str, Any], Cut]:
    """The reply holding the first `k` of `items`, `is_live` marking the live ones, the
    first clipped to `clipped` characters when it was, marked cut with the calls that read
    the rest. The stored items' parker is given the stored items alone and the count of
    stored items kept, and names `next`, unless the cut left out live items alone. The
    live items' `next_live` is a placeholder as long as the call `_fitted` stores, once,
    for the cut the fit settles on. A parker that cannot store the stored items cuts the
    reply with no `next` and no `next_live`, which its `degraded` names
    (`CUT_NEXT_DROPPED`), and is not tried again by the cut's later steps."""
    payload = _shortened(fit, lists, items, k, clipped is not None)
    cut = Cut(reason=fit.reason, dropped=len(items) - k, clipped=None if clipped is None else 1)
    next_call = next_live = None
    if fit.park is None:
        next_call = await fit.next_call(items, is_live, k, clipped)
    elif fit.park_error is None:
        try:
            next_call = await fit.next_call(items, is_live, k, clipped)
        except Exception as e:  # noqa: BLE001 — a failed page store must not fail the cut reply
            log.warning("%s reply cut page not stored (fail-open): %s", fit.op, e)
            fit.park_error = e
    if fit.park_error is not None:
        payload = degradations.noted(payload, fit.op, CUT_NEXT_DROPPED, fit.park_error)
    else:
        next_live = fit.live_placeholder(sum(is_live[k:]))
    return fit.with_cut(payload, cut, next_call, next_live), cut


def _clip_field(item: Any, path: str, shape: ReplyShape) -> str | None:
    """The field a cut clips in `item`, of the list at `path`: the longest text of the
    shape's `clip` fields it holds; None for an item of `rows` or of a live list, or one
    that holds none of them."""
    if shape.kind != "items" or path in shape.live_paths:
        return None
    return clip_field(item, shape.clip)


def _clipped(item: Any, key: str | None, path: str, room: int, fit: _Fit) -> tuple[Any, int] | None:
    """`item`, of the list at `path`, with its clip field `key` cut to fit `room` with the
    clip marker, and the characters of the field it keeps; None when it has none or does
    not fit even with that text empty, or, continued by offset, with no character of it,
    since its continuation would read the same character again. Its address and its own
    continuation stay whole."""
    if key is None:
        return None
    room -= _least(item, key, path, fit)
    if room < 0:
        return None
    kept = fit.measure.prefix(item[key], room)
    if kept == 0 and fit.offset is not None:
        return None
    return {**item, key: item[key][:kept] + CLIP_MARKER}, kept


async def _least_kept(
    fit: _Fit,
    lists: list[tuple[str, list[Any]]],
    is_live: list[bool],
    flat: list[Any],
    key: str | None,
    base: int,
) -> int:
    """The size a refusal names for a reply that keeps the first of `flat` at its least
    (clipped in `key` to its marker, or whole). The larger of two sizes: the sum the cut
    checks (`base` plus `_least`, plus the riding entries of an item that cannot be
    clipped) and the whole reply that keeps the item (`_least_reply`); either half of an
    MCP reply can lead."""
    riding = _riding_sizes(fit, lists).get(0, 0) if key is None else 0
    whole = await _least_reply(fit, lists, is_live, flat, key)
    first = next(path for path, items in lists if items)
    return max(base + _least(flat[0], key, first, fit) + riding, whole)


async def _least_reply(
    fit: _Fit,
    lists: list[tuple[str, list[Any]]],
    is_live: list[bool],
    flat: list[Any],
    key: str | None,
) -> int:
    """The size of the least reply that keeps an item: the first of `flat` clipped in `key`
    to its marker, or whole when it cannot be clipped, measured whole, so what an item
    adds to the reply beside its own entry (the line on the fence markers a copied item
    brings to the text block, the cut's clip count) counts. It names the continuation the
    cut would name (a resume's cursor, which the answer may repeat in its own field, or a
    replay); with a parker, which would store a page if asked, the placeholder."""
    first = flat[0] if key is None else {**flat[0], key: CLIP_MARKER}
    payload = _shortened(fit, lists, [first, *flat[1:]], 1, key is not None)
    cut = Cut(reason=fit.reason, dropped=len(flat) - 1, clipped=None if key is None else 1)
    next_call, next_live = fit.placeholders(is_live, 1)
    if fit.park is None:
        next_call = await fit.next_call(flat, is_live, 1, None if key is None else 0)
    return fit.measure.whole(fit.with_cut(payload, cut, next_call, next_live))


def _least(item: Any, key: str | None, path: str, fit: _Fit) -> int:
    """The least room `item`, of the list at `path`, takes in a reply as it is sent
    (`Measure.entry`): clipped in `key` to its marker, measured with the marker in that
    field so a fence of the field counts, or whole when it cannot be clipped."""
    return fit.measure.entry(path, item if key is None else {**item, key: CLIP_MARKER})


# ------------------------------------------------------------------------- ranges


def _text_field(payload: dict[str, Any], shape: ReplyShape) -> str | None:
    """The dotted path of the field a range cut shortens: the shape's, else the longest
    top-level text that is none of `_NOT_CUT`."""
    if shape.paths:
        return shape.paths[0] if isinstance(value_at(payload, shape.paths[0]), str) else None
    texts = [(len(v), k) for k, v in payload.items() if isinstance(v, str) and k not in _NOT_CUT]
    return max(texts)[1] if texts else None


async def _fit_range(fit: _Fit, *, lead: bool = False) -> Fitted:
    """The text field cut to what the rest of the reply leaves, without the fields that
    describe the span it held, with the resume's continuation when the shape has one. With
    `lead`, the text is the shape's lead and every item is left out with it. A cut of a
    page continued by offset counts the characters it leaves in `remaining`."""
    key = fit.shape.lead_of(fit.payload) if lead else _text_field(fit.payload, fit.shape)
    text: str = value_at(fit.payload, key) if key is not None else ""
    if key is None or not text:
        # No text a cut can keep a character of: the reply is refused for its whole size.
        raise fit.refuse(fit.measure.whole(fit.payload))
    lists = lists_at(fit.payload, fit.shape.paths) if lead else []
    flat = [item for _, items in lists for item in items]
    rest = without(
        _with_lists(fit.payload, fit.shape, {path: [] for path, _ in lists}),
        derived_of(fit.shape, (key, *(path for path, _ in lists))),
    )

    def cut_of(kept: int) -> Cut:
        remaining = len(text) - kept if fit.offset is not None else None
        return Cut(reason=fit.reason, dropped=len(flat) or None, clipped=1, remaining=remaining)

    def least_at(kept: int, start: int = 0) -> int:
        return fit.measure.whole(
            fit.with_cut(
                with_values(rest, {key: text[start:kept]}), cut_of(kept), fit.text_next(kept)
            )
        )

    # Keep the text through its first non-blank character (one character of a text of
    # whitespace alone, never fenced): that reply, measured whole with its continuation, is
    # the least a refusal names and the retries' floor.
    one = len(text) - len(text.lstrip()) + 1 if text.strip() else 1
    continues = fit.text_next(1) is not None
    if not continues and not text.strip():
        # A page of whitespace alone that names no continuation is no answer: refused for
        # the whole reply; under `plain`, `fit_reply` raises the refusal of the cut with
        # its `next`.
        raise fit.refuse(fit.measure.whole(fit.payload))
    least, end = least_at(one), len(text)
    if least > fit.chars and one > 1 and continues:
        # Leading whitespace the page cannot hold with the character after it is paged by
        # characters, up to that character, when the page after it fits too: the rest of
        # the text whole, or that character alone with what it brings (its fence and the
        # line on the markers). A blank page is never fenced, so it is measured as sent.
        # Otherwise the cut is refused for the larger of the two pages, so a walk at that
        # budget reads on past the whitespace. A cut with no continuation serves no page
        # of it.
        blank = least_at(1)
        after = min(
            least_at(one, one - 1),
            fit.measure.whole(with_values(fit.payload, {key: text[one - 1 :]})),
        )
        if max(blank, after) > fit.chars:
            raise fit.refuse(max(blank, after))
        end = one - 1
        one, least = 1, blank
    base = least - fit.measure.text(text[:one])
    if least > fit.chars:
        raise fit.refuse(least)
    kept = min(fit.measure.prefix(text, fit.chars - base), end)
    for _ in range(_RANGE_TRIES):
        cut = cut_of(kept)
        payload = fit.with_cut(with_values(rest, {key: text[:kept]}), cut, fit.text_next(kept))
        over = fit.measure.whole(payload) - fit.chars
        if over <= 0:
            return _spanned(payload, [*fit.skipped, *flat], cut, lists, 0, fit.offset)
        # Never below the floor: there the reply is the least one, which fits.
        kept = max(kept - over, one)
    raise fit.refuse(least)


def ledger_cut(cut: Cut | None, *, live: int = 0, live_handle: bool = False) -> str:
    """A cut as the ledger records it, `<reason>:<dropped>:<clipped>`, followed by
    `:<live>:<true|false>` when it left out `live` items of a live list, `live_handle`
    saying whether a live handle holds them; '' for none."""
    if cut is None:
        return ""
    out = f"{cut.reason}:{cut.dropped or 0}:{cut.clipped or 0}"
    return f"{out}:{live}:{str(live_handle).lower()}" if live else out


async def fit_answer(
    op: Operation,
    result: Any,
    payload: Any,
    *,
    input_obj: BaseModel,
    auth: AuthInfo | None,
    measure: Measure,
    render: Callable[[NextCall], dict[str, Any] | None] | None = None,
    shape: ReplyShape | None = None,
) -> Fitted:
    """`payload`, the reply a transport sends for `result`, fitted to the request's budget
    by `shape`, else `op`'s, with the parkers `PARKERS` and `LIVE_PARKERS` and the pin
    `PINNERS` name for it. The ledger row records the budget and the cut, the fit's or else
    the one an op that fits itself made (`request_work.note_reply`), and the items of each
    list the reply carried (`request_work.narrow_reply_carried`). A cut the op made, or
    one that left out or clipped an item, is counted: a page within its budget that names
    the rest of its list is no cut to the budget. A reply that is no object, or of an op
    with no shape, is sent as it is, and so is one with no budget unless its call continues
    a cut answer (`resume_point`)."""
    budget, at = current_budget(), resume_point(input_obj)
    shape = shape or shape_of(op)
    if shape is None or not isinstance(payload, dict) or (budget.chars is None and at is None):
        return Fitted(payload)
    if budget.chars is not None:
        request_work.note_reply(budget.chars)
    factory, live_factory = PARKERS.get(op.name), LIVE_PARKERS.get(op.name)
    pinner = PINNERS.get(op.name)
    spare = {path: value for path in shape.spare if (value := value_at(payload, path))}
    own = without(payload, list(spare)) if spare else payload
    fitted = await fit_reply(
        own,
        budget,
        op=op.name,
        args=lambda: input_obj.model_dump(mode="json", exclude_unset=True),
        shape=shape,
        measure=measure,
        park=factory(result, auth, input_obj) if factory is not None else None,
        result=result,
        render=render,
        resume_at=at,
        park_live=live_factory(result, auth, input_obj) if live_factory is not None else None,
        pin=pinner(result, auth, input_obj) if pinner is not None else None,
    )
    cut = fitted.cut or (_own_cut(payload) if shape.kind == "self" else None)
    carried, filed = fitted.carried, cut
    if private_notes.team_part(result) is not result:
        cut_by = resolved_shape(own, shape, measure)
        carried, filed = _team_counts(fitted, own, cut_by, getattr(input_obj, "namespace", ""))
    if spare:
        fitted = _with_spare(fitted, spare, shape, op.name, budget.chars, measure)
    # The items the reply carried any of, which the ledger row counts (`out_served_n`).
    request_work.narrow_reply_carried(op.name, carried)
    if cut is not None and budget.chars is not None:
        ledger = ledger_cut(filed, live=fitted.live_dropped, live_handle=fitted.live_handle)
        request_work.note_reply(budget.chars, ledger)
        if fitted.cut is None or fitted.cut.dropped or fitted.cut.clipped:
            metrics.record_reply_cut(
                shape.kind if op.reply_shape is not None else "default", cut.reason
            )
    return fitted


def _with_spare(
    fitted: Fitted,
    spare: dict[str, Any],
    shape: ReplyShape,
    op: str,
    chars: int | None,
    measure: Measure,
) -> Fitted:
    """`fitted`, an answer fitted without its `spare` parts, with those parts put back: all
    of them, or, where `chars` has no room, the first items of the shape's `spare` list that
    fit and the fields about it, saying that some are missing: in its `spare_left_out`
    count, else in `degraded`. A budget with no room for that either gets `fitted` as it is:
    nothing of the answer's own gives way."""
    whole = with_values(fitted.payload, spare)
    if chars is None or measure.whole(whole) <= chars:
        return dataclasses.replace(fitted, payload=whole)
    path, left_out = shape.spare[0], shape.spare_left_out
    items = spare.get(path, [])
    about = {field: value for field, value in spare.items() if field != path}

    def holding(n: int) -> dict[str, Any]:
        held = {**about, path: items[:n]} if n else {**about}
        if left_out:
            held[left_out] = int(about.get(left_out) or 0) + len(items) - n
            return with_values(fitted.payload, held)
        return degradations.noted(with_values(fitted.payload, held), op, "private_notes_unread")

    n, payload = 0, fitted.payload
    if (room := chars - measure.whole(holding(0))) >= 0:
        n = bisect_right(list(accumulate(measure.entries(path, items))), room)
        while measure.whole(payload := holding(n)) > chars:
            n -= 1
    kept = {**fitted.kept, path: (0, n, len(items))}
    return dataclasses.replace(fitted, payload=payload, kept=kept)


def _team_counts(
    fitted: Fitted, payload: dict[str, Any], shape: ReplyShape, namespace: str
) -> tuple[dict[str, tuple[int, int, int]], Cut | None]:
    """`fitted`'s spans (`Fitted.carried`) and cut for a ledger row filed in `namespace`:
    they count the team's rows of `payload`, the answer fitted, and no private note ranked
    among them. No cut when it left out or clipped none of the team's. A cut of a text
    (`ranges`, a memory.for_file block) is filed as it was made: the text holds the notes'
    lines too."""

    def count(rows: Sequence[Any]) -> int:
        return len(private_notes.team_rows(rows, namespace))

    carried = {}
    for path, (first, end, _) in fitted.carried.items():
        rows = value_at(payload, path)
        carried[path] = count(rows[:first]), count(rows[:end]), count(rows)
    cut = fitted.cut
    if cut is None or shape.kind == "ranges" or not (cut.dropped or cut.clipped):
        return carried, cut
    dropped = count(fitted.dropped[-cut.dropped :]) if cut.dropped else 0
    # A clipped item is the one item its reply holds.
    held = [row for _, rows in lists_at(fitted.payload, shape.paths) for row in rows]
    clipped = cut.clipped if count(held) else None
    if not (dropped or clipped):
        return carried, None
    return carried, cut.model_copy(update={"dropped": dropped, "clipped": clipped})


def resume_point(input_obj: BaseModel) -> ResumeAt | None:
    """Where the earlier pages of a call that continues a cut answer stopped, from its
    `ReplyResume` fields; None for a call that names no position they served
    (`read_envelope.continues`)."""
    if not continues(input_obj):
        return None
    # A call that names a position is of a `ReplyResume` input, which has all three and
    # holds a `reply_offset` whenever it holds a `reply_item_offset`.
    offset, item_offset, digest = (getattr(input_obj, name) for name in RESUME_ARGS)
    return ResumeAt(offset, item_offset or 0, digest)


def _own_cut(payload: dict[str, Any]) -> Cut | None:
    """The cut an answer carries, without its continuations, which the transport has
    rendered for the connection in a form `NextCall` does not read."""
    own = payload.get("cut")
    if not isinstance(own, dict):
        return None
    return Cut.model_validate({k: v for k, v in own.items() if k not in ("next", "next_live")})
