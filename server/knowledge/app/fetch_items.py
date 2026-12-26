"""`knowledge.get` of several documents (`items`): each item read as a read of one document
is, in the order the call named them, and fitted together to the reply budget.

Each item's namespace is authorized alone (`authorize_items`): the transport checked the
call's `namespace` only. An item in a namespace the caller cannot read, or the request's
audience does not read (`server.auth.reach`), is answered as a missing document is, before
any read of it, so neither its row nor the document that replaces it is looked up. Each
other namespace the caller reads leaves what a call that names it leaves, before any item
is read: the audit row of a restricted one, and the judgement of its history rules, whose
denial refuses the call. So does the namespace of the entity record each entity address
among the items reads, found in one batched read before any item is read
(`entity_fetch.gated_records`), each namespace asked once for the call
(`NamespaceGate`); an item whose record's namespace it refuses answers as missing. A
call is refused before any item is read for an item that names a catalogue card the
reader is shown beside a field a card refuses (`catalog_fetch.check_shown`). Under a
reply budget the items are served in order while they fit beside what the rest take as
deferred items; the first is served, a page of it when it is long (its own `cut.next`
reads on), or the call is refused, and the rest answer `deferred: true`, read by the
answer's `cut.next`. Each item, its page too, is measured with every null, on MCP too,
and without what the reply adds beside the answer, which the answer holds once
(`ReplyBudget.as_sent`). A deferred item read in a batch keeps nothing of its read: its
publication proofs are dropped with it.
With `links`, one graph walks from every item the caller may read, read or deferred,
before the items are read, so they are fitted beside the least graph the answer serves,
and takes what the budget leaves beside them; those past `knowledge_fetch_max_items` are
deferred under a `cap` cut, and a call that asks for the graph alone reads no document.
Each item is masked for the caller's field classes as its read masks it, and the graph
each node by its own item (`field_masking.mask_graph`). Each item is labelled as its read
labels it, after one label lookup of every namespace the items name, made before they are
read (`audience_label.look_up`); an item stored in another namespace, a mirror or a shadow,
adds a lookup of that namespace when it is read.
With `fresh` (`fresh_reads`) and no budget, each item is read once with it. Under a
budget the items are chosen by their reads without it, each holding the room its read
with it takes, and only those served are read again with it, each under that room: an
item the answer defers is not read from its source, and only a served read keeps its
proofs. Every read with `fresh` of a call starts at once, so each source read has the
whole of its time. The handler of one read is passed in (`read_one`), so this module
imports nothing of it."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import Any, Final, NamedTuple

from server.auth import audience_label, reach
from server.code.domain import units
from server.core import request_tail
from server.core.errors import ReplyBudgetTooSmallError
from server.core.escaped_text import escaped_len
from server.core.read_envelope import (
    PAGE_MARGIN_CHARS,
    Cut,
    CutReason,
    NextCall,
    ReplyBudget,
    bind_budget,
    budget_share,
    current_budget,
)
from server.identity.app import policy_gate
from server.identity.app.restricted_access import named_namespaces
from server.knowledge.api.models_knowledge import (
    DocumentAnswer,
    FetchItem,
    FetchItemOut,
    KnowledgeGetInput,
    KnowledgeGetOutput,
)
from server.knowledge.api.models_links import Graph
from server.knowledge.app import field_masking, fresh_reads, item_links_read
from server.knowledge.app.item_links_read import LinkWalk
from server.knowledge.domain.addresses import parse_entity
from server.memory.app import person_identity
from server.memory.app.entity_read import Served
from server.observability.budget_shape import note_budget_shape
from server.operations.reply_shape import REPLY_CHARS_WIRE_MAX
from server.settings import settings

OP: Final = "knowledge.get"
# not a setting: the reads one call runs side by side; the ClickHouse pool bounds the total.
# The reads with `fresh` of a call, at most `knowledge_fetch_fresh_max_items`, all run at
# once.
_ITEM_READS_AT_ONCE: Final = 8
# The budget shapes of a call of several documents (`OP_SHAPE_BUDGETS_P99_MS`), the second
# for one in which an item's read looked up its participants' persons.
ITEMS_SHAPE: Final = "items"
ITEMS_PERSONS_SHAPE: Final = "items_persons"
# The input fields a refusal of a call of several documents offers to narrow by: the top
# level's `chars` and `lines` are refused beside `items`, so the text names each item's.
_ITEMS_NARROW: Final = ("items", "fields")
_ITEMS_HINTS: Final = {"items": "items (fewer, or each with its own chars or lines)"}
# What an item's read gets back of the room the budget leaves beside the rest: the margin
# its page keeps for what the sent reply adds, which `_held` holds once for the answer,
# less what a served item adds to the answer its page was fitted in (`"deferred": false`).
_SHARE_GIVEN_BACK: Final = (
    PAGE_MARGIN_CHARS
    - units.reply_chars({"found": True, "deferred": False})
    + units.reply_chars({"found": True})
)

ReadOne = Callable[[KnowledgeGetInput], Awaitable[KnowledgeGetOutput]]


class Read(NamedTuple):
    """An item's answer and what keeps the publication proofs its read retained, called
    once the answer is served."""

    answer: FetchItemOut
    keep_proofs: Callable[[], None]


ReadItem = Callable[[FetchItem], Awaitable[Read]]


def item_input(
    input: KnowledgeGetInput, item: FetchItem, *, fresh: bool = False
) -> KnowledgeGetInput:
    """The read of one document `item` names: the call with the item's address, namespace
    and range in place of its list, read from its source too with `fresh`, and without
    `links`, which one graph of every item holds (`_walk`)."""
    return input.model_copy(
        update={
            "items": None,
            "source_uri": item.source_uri,
            "namespace": _namespace(input, item),
            "lines": item.lines,
            "chars": item.chars,
            "fresh": fresh,
            "links": None,
        }
    )


async def authorize_items(org: str, namespaces: Iterable[str]) -> frozenset[str]:
    """The namespaces among `namespaces` the caller reads, each checked alone as a
    namespace a reference names is (`restricted_access.named_namespaces`): a mirror's
    name, one past its bound and one the request's audience does not read (the gate's
    audience step, which notes it withheld) are left out; so is one whose check failed
    or could not be verified, which alone marks the request unverified; and a restricted
    one that passes leaves its audit row. Then the history rules of each judge the call,
    one after the other (`policy_gate.gate_namespace`): an enforcing denial raises
    `PolicyForbiddenError`, refusing the call as it refuses a call that names that
    namespace."""
    readable = await named_namespaces(org, namespaces, op=OP, transport="op")
    for name in sorted(readable):
        await policy_gate.gate_namespace(OP, org, name)
    return readable


class NamespaceGate:
    """The namespaces a `knowledge.get` may serve from: the one the transport admitted,
    and each other one, whether an item names it or it holds an entity record the call
    reads, authorized once for the call (`authorize_items`): a verdict is kept, so a later
    check asks only for the namespaces no earlier one asked for."""

    def __init__(self, org: str, admitted: str) -> None:
        self._org = org
        self._verdicts = {admitted: True}

    async def among(self, namespaces: Collection[str]) -> frozenset[str]:
        """The namespaces of `namespaces` the call may serve from."""
        if asked := set(namespaces) - self._verdicts.keys():
            readable = await authorize_items(self._org, asked)
            self._verdicts.update((name, name in readable) for name in asked)
        return frozenset(name for name in namespaces if self._verdicts[name])


async def handle_items(
    input: KnowledgeGetInput, read_one: ReadOne, keep: frozenset[str] | None
) -> KnowledgeGetOutput:
    """The answer of a call that names `items` (checked and counted by the caller): each
    item served, read by `read_one` and projected to `keep`, then each deferred, with the
    `cut.next` that reads the deferred ones, and with `links` their graph (`_walk`).
    Raises `ReplyBudgetTooSmallError` when the budget serves neither the first item nor a
    page of it beside the rest held as deferred."""
    from server.knowledge.app import catalog_fetch, entity_fetch  # each imports this module

    # In the request's own context: a shape an item's read notes in its gathered task is
    # lost to the transport, so the reads' person lookups are lifted from their answers
    # (`one`). A call with `fresh` waits on its sources, priced as a read of one document
    # with it is.
    note_budget_shape(fresh_reads.FRESH_SHAPE if input.fresh else ITEMS_SHAPE)
    persons_read = False
    items = input.items or []
    gate = NamespaceGate(input.org, input.namespace)
    readable = await gate.among({input.namespace, *(_namespace(input, item) for item in items)})
    shown = [item for item in items if _namespace(input, item) in readable]
    # Before any item is read, so a refusal does not depend on where the budget defers.
    records = await entity_fetch.gated_records(input.org, [i.source_uri for i in shown], gate)
    for item in shown:
        await catalog_fetch.check_shown(item_input(input, item))
    budget = current_budget()
    walk = None
    if input.links is not None:
        walk = await _walk(input, readable, records)
        if item_links_read.graph_only(input.fields):
            # The graph alone, as a cut graph's `next` asks: no document is read or
            # deferred, and the answer is found when one item is a live item it reads.
            out = KnowledgeGetOutput(found=bool(walk.seeds), source_uri="")
            out._projection = keep
            _set_graph(out, input, walk, budget, graph_only=True)
            await field_masking.mask_graph(input.org, out)
            return out
    # One label lookup of every namespace the items name: each item's read labels it
    # before its page is measured (`item_labels.label_answer`), from this lookup unless the
    # item is stored in another namespace (a mirror, a shadow).
    await audience_label.look_up(input.org, readable)
    # The items' person lookups read each key's holders once, whichever item asks first;
    # each item's answer is still fitted with its own persons.
    holders = person_identity.HoldersMemo()

    async def one(item: FetchItem, *, fresh: bool = False) -> Read:
        """The item's answer, read from its source too with `fresh`, and what keeps the
        publication proofs its read retained; notes whether its read looked up persons, as
        its answer's discussion marks it (`_persons_read`)."""
        nonlocal persons_read
        with request_tail.publication_group() as publication:
            namespace = _namespace(input, item)
            if namespace not in readable:
                return Read(_missing(item.source_uri, namespace, keep), publication.commit)
            read = item_input(input, item, fresh=fresh)
            read._person_holders = holders
            read._entity_records = records
            answer = await read_one(read)
            if answer.discussion is not None:
                persons_read |= answer.discussion._persons_read
            return Read(_as_item(answer, namespace), publication.commit)

    # Read once, so the items read and the cut's `next` follow one bound. With `links` a
    # call may name more items than it reads: the rest are deferred.
    max_items = settings.knowledge_fetch_max_items
    reading = items[:max_items]
    try:
        served = await _served(
            input, budget, items, reading, max_items, walk, one, partial(one, fresh=True)
        )
    finally:
        holders.release()
    if persons_read and not input.fresh:  # a deferred item's read made its lookup too
        note_budget_shape(ITEMS_PERSONS_SHAPE)
    for read in served:
        read.keep_proofs()
    capped = len(served) == len(reading) < len(items)
    rest = items[len(served) :]
    out = _answer(input, [read.answer for read in served], rest, budget, max_items, capped=capped)
    if walk is not None:
        _set_graph(out, input, walk, budget)
        await field_masking.mask_graph(input.org, out)
    return out


async def _served(
    input: KnowledgeGetInput,
    budget: ReplyBudget,
    items: Sequence[FetchItem],
    reading: Sequence[FetchItem],
    max_items: int,
    walk: LinkWalk | None,
    read: ReadItem,
    read_fresh: ReadItem,
) -> list[Read]:
    """The reads the answer serves of `reading`, the call's first `max_items` `items`, by
    `read`, or by `read_fresh` for a call with `fresh`: with no budget every one, a few at
    a time; else the first that fit `budget` beside the rest held as deferred (`_held`,
    `_fitted`). Each item is measured as dumped, every null with it, on MCP too: whether
    MCP drops an answer's empty values turns on the depth of every item it serves
    (`lean_results.answer_as_sent`), which no item's read knows. What the reply adds
    beside the answer (`ReplyBudget.sent_adds`, a clamp of `reply_chars`) is held once,
    by the room `_held` keeps, and not again by each item."""
    if budget.chars is None:  # nothing but the items past the bound is deferred
        at_once = len(reading) if input.fresh else _ITEM_READS_AT_ONCE
        return await _a_few_at_a_time(read_fresh if input.fresh else read, reading, at_once)
    held = _held(input, items, budget, walk, max_items)
    budget = replace(budget, sent_form=None, sent_adds=None, clamped_from=None)
    with bind_budget(budget):
        return await _fitted(input, reading, budget, held, read, read_fresh)


async def _walk(
    input: KnowledgeGetInput, readable: Collection[str], records: Mapping[str, Served]
) -> LinkWalk:
    """The walk from every item of `input` in a namespace the caller reads, read or
    deferred, an entity item from the record `records` holds for its address; each
    `next` repeats what every continuation of the call sends again."""
    seeds = [
        (namespace, item.source_uri)
        for item in input.items or []
        if (namespace := _namespace(input, item)) in readable
    ]
    return await item_links_read.read_item_links(
        input, seeds, call=carried_arguments(input), records=records
    )


def _set_graph(
    out: KnowledgeGetOutput,
    input: KnowledgeGetInput,
    walk: LinkWalk,
    budget: ReplyBudget,
    *,
    graph_only: bool = False,
) -> None:
    """Note on `out` how `walk` served `input.links`, and set its graph in what `budget`
    leaves beside the rest of `out` (`_graph_room`)."""
    item_links_read.note_walk(out, walk, input)
    room = _graph_room(out, budget)
    out.graph = item_links_read.answer_graph(walk, room, graph_only=graph_only)


def _graph_room(out: KnowledgeGetOutput, budget: ReplyBudget) -> item_links_read.Room | None:
    """What `budget` leaves the graph of `out`, an answer of several documents, once every
    other field it serves is measured as the reply sends it (`_sent_size`), with room for
    what the sent reply adds; None with no budget."""
    if budget.chars is None:
        return None
    empty = Graph(nodes=[], edges=[])
    bare = out.model_copy(update={"graph": empty})
    rest = budget.chars - _sent_size(bare, budget) - PAGE_MARGIN_CHARS
    return item_links_read.Room(
        rest + units.reply_chars(empty.model_dump(mode="json")),
        lambda graph: item_links_read.graph_chars(graph, None, budget),
        budget.cut_reason,
    )


async def _fitted(
    input: KnowledgeGetInput,
    items: Sequence[FetchItem],
    budget: ReplyBudget,
    held: int,
    read: ReadItem,
    read_fresh: ReadItem,
) -> list[Read]:
    """The reads of the first `items` that fit `budget`, in order. Each is read by `read`
    under what the budget leaves beside the rest of the answer held as deferred (`held`),
    with its page's margin given back, so a page of a long first item fits. With `fresh`,
    each holds the room its read with it takes (`_room_with_fresh`), and those served are
    then read again by `read_fresh` (`_read_fresh`), its proofs in place of its first
    read's."""
    assert budget.chars is not None  # the caller reads every item once without a budget
    room = budget.chars - held
    served: list[Read] = []
    sizes: list[int] = []
    used = 0
    with budget_share(room + _SHARE_GIVEN_BACK):
        for start in range(0, len(items), _ITEM_READS_AT_ONCE):
            chunk = items[start : start + _ITEM_READS_AT_ONCE]
            for got in await asyncio.gather(*map(read, chunk), return_exceptions=True):
                if isinstance(got, ReplyBudgetTooSmallError) and served:
                    break  # a later item no page of which fits waits for its own call
                if isinstance(got, BaseException):
                    raise _widened(got, held, budget)
                size = _sent_size(got.answer, budget)
                if not served and size > room:
                    # A first item with no text to page (a missing one, `fields` without
                    # `content`) is served whole or not at all.
                    raise _too_small(held + size, budget)
                if input.fresh:
                    size = _room_with_fresh(got.answer, size)
                if served and used + size > room:
                    break
                served.append(got)
                sizes.append(size)
                used += size
            if len(served) < start + len(chunk):
                break  # an item did not fit: it and the rest are deferred
    if not input.fresh:
        return served
    return await _read_fresh(read_fresh, items, served, _grants(sizes, room), held, budget)


def _room_with_fresh(answer: FetchItemOut, size: int) -> int:
    """The reply room the read with `fresh` of a found item takes, given `answer`, its read
    without it, which takes `size`: for a page cut to the budget, what the page planner
    held beside its text, the text and `FRESH_CHARS`, less the margin its read is given
    back, so the read serves the same text; for any other, `size` and `FRESH_CHARS`."""
    if not answer.found:
        return size
    if answer._beside_page is None:  # no page cut to a budget: no text, or no budget
        return size + fresh_reads.FRESH_CHARS
    text = escaped_len(answer.content or "")
    return answer._beside_page + text + fresh_reads.FRESH_CHARS - _SHARE_GIVEN_BACK


def _grants(sizes: Sequence[int], room: int) -> list[int]:
    """The room each served item's read with `fresh` may take, given `sizes`, what each
    held: its own, and for the first, served whatever it takes, also the room the others
    leave."""
    grants = list(sizes)
    if sizes:
        grants[0] = min(sizes[0] + max(room - sum(sizes), 0), room)
    return grants


async def _read_fresh(
    read: ReadItem,
    items: Sequence[FetchItem],
    served: Sequence[Read],
    grants: Sequence[int],
    held: int,
    budget: ReplyBudget,
) -> list[Read]:
    """Each found item of `served` read again with `fresh` (`read`), all at once, each
    under its grant, which holds what that read takes. A later item whose read no longer
    fits (its document rewritten since its first read) and those after it are deferred;
    a first one that does not is refused as a first item that does not fit is."""
    jobs = zip(items, served, grants, strict=False)
    reads = await asyncio.gather(*(_again(read, *job) for job in jobs), return_exceptions=True)
    out: list[Read] = []
    for again, grant in zip(reads, grants, strict=True):
        if isinstance(again, ReplyBudgetTooSmallError) and out:
            break
        if isinstance(again, BaseException):
            raise _widened(again, held, budget)
        size = _sent_size(again.answer, budget)
        if size > grant:
            if out:
                break
            raise _too_small(held + size, budget)
        out.append(again)
    return out


async def _again(read: ReadItem, item: FetchItem, first: Read, grant: int) -> Read:
    """`first`, the read of `item` without `fresh`; for a found item, its read with it, under
    at most `grant` of the reply, its page's margin given back as to the first read."""
    if not first.answer.found:
        return first
    with budget_share(grant + _SHARE_GIVEN_BACK):
        return await read(item)


def _sent_size(answer: DocumentAnswer, budget: ReplyBudget) -> int:
    """What `answer` takes in the reply sent under `budget`, as dumped, with the lines MCP's
    text block writes before the JSON (`units.text_block_chars`): a document copied from
    outside Loom measured fenced, with the line that says what the markers mean, as its
    page was fitted (`document_reads._without_text`)."""
    return units.text_block_chars(answer.model_dump(mode="json"), budget)


def _missing(source_uri: str, namespace: str, keep: frozenset[str] | None) -> FetchItemOut:
    """The item of an address that holds no document the caller may read: a missing one
    and one in a namespace the caller cannot read answer alike."""
    out = FetchItemOut(found=False, source_uri=source_uri, namespace=namespace)
    out._projection = keep
    return out


def _as_item(answer: KnowledgeGetOutput, namespace: str) -> FetchItemOut:
    """`answer`, a read of one document, as an item read in `namespace`, with what it keeps
    unserved: its projection and what its read receipt names. An entity record's keeps
    the namespace that holds the record, which a read of its address alone names."""
    if answer.found and answer.namespace and parse_entity(answer.source_uri) is not None:
        namespace = answer.namespace
    values = {name: getattr(answer, name) for name in DocumentAnswer.model_fields}
    item = FetchItemOut.model_construct(
        answer.model_fields_set | {"namespace"}, **{**values, "namespace": namespace}
    )
    item.__pydantic_private__ = dict(answer.__pydantic_private__ or {})
    return item


def _namespace(input: KnowledgeGetInput, item: FetchItem) -> str:
    return item.namespace or input.namespace


def _answer(
    input: KnowledgeGetInput,
    served: list[FetchItemOut],
    rest: Sequence[FetchItem],
    budget: ReplyBudget,
    max_items: int,
    *,
    capped: bool = False,
) -> KnowledgeGetOutput:
    """The answer of `served` then `rest` deferred, with the cut whose `next` reads `rest`:
    reason `cap` when `rest` is past the `max_items` documents one call reads (`capped`),
    else the budget's."""
    deferred = [
        FetchItemOut(source_uri=item.source_uri, namespace=_namespace(input, item), deferred=True)
        for item in rest
    ]
    cut = None
    if rest:
        reason: CutReason = "cap" if capped else budget.cut_reason
        cut = Cut(reason=reason, remaining=len(rest), next=_next_call(input, rest, max_items))
    return KnowledgeGetOutput(
        found=any(item.found for item in served),
        source_uri="",
        items=[*served, *deferred],
        truncated=bool(rest),
        cut=cut,
    )


def carried_arguments(input: KnowledgeGetInput) -> dict[str, Any]:
    """The arguments every continuation of `input` sends again, each only when set: those
    that select which text of a document is read, `fields`, the call's own `reply_chars`
    and the `audience` the request reads for, named by its argument, header or token
    (`reach.sent_argument`), so the next call is cut to the same audience."""
    arguments: dict[str, Any] = reach.sent_argument()
    if input.include_superseded:
        arguments["include_superseded"] = True
    if input.include_hidden:
        arguments["include_hidden"] = True
    if input.machine_authored != "demote":
        arguments["machine_authored"] = input.machine_authored
    if input.reply_chars is not None:
        arguments["reply_chars"] = input.reply_chars
    if input.fields:
        arguments["fields"] = list(input.fields)
    return arguments


def _next_call(input: KnowledgeGetInput, rest: Sequence[FetchItem], max_items: int) -> NextCall:
    """The call that reads `rest`: the same call with them as its items, and `fresh` when
    it was sent, so each deferred item is read from its source once it is served. The
    graph of a call with `links` walked from every item it names, `rest` included, so the
    call leaves `links` out, unless `rest` is more than the `max_items` a call without
    `links` may name: then it keeps them, takes as many items as the first call took,
    defers its own rest and walks their graph again."""
    items = [item.model_dump(exclude_none=True) for item in rest]
    arguments = {"namespace": input.namespace, "items": items, **carried_arguments(input)}
    if input.fresh:
        arguments["fresh"] = True
    if input.links is not None and len(rest) > max_items:
        arguments["links"] = input.links.model_dump(
            mode="json", exclude_defaults=True, exclude={"cursor"}
        )
    return NextCall(op=OP, arguments=arguments)


def _held(
    input: KnowledgeGetInput,
    items: Sequence[FetchItem],
    budget: ReplyBudget,
    walk: LinkWalk | None,
    max_items: int,
) -> int:
    """What the answer takes beside the items it serves, at most, under `budget`, the
    call's: every item deferred, the cut that reads them all, with `walk` how it served
    the links and the least graph it serves (the items read and no link), measured as
    `_graph_room` fits it, and room for what the sent reply adds, as the reply is measured
    (`_sent_size`). Every continuation names `reply_chars` at the widest a call may send
    (`item_links_read.widest_continuations`), so the least budget a refusal names serves
    the call when it is sent back as `reply_chars`, whatever its digits, and the least
    graph fits beside the items."""
    input = input.model_copy(update={"reply_chars": REPLY_CHARS_WIRE_MAX})
    skeleton = _answer(input, [], items, budget, max_items)
    if walk is None:
        return _sent_size(skeleton, budget) + PAGE_MARGIN_CHARS
    item_links_read.note_walk(skeleton, walk, input)
    room = _graph_room(skeleton, budget)
    assert budget.chars is not None and room is not None  # only a bounded read holds room
    least = item_links_read.widest_continuations(walk.graph(0, room.reason))
    return budget.chars - room.chars + room.measure(least)


def _widened(error: BaseException, held: int, budget: ReplyBudget) -> BaseException:
    """`error`, raised reading the first item; a budget refusal, which names the least
    share the item's read pages it under, names the least budget that leaves that share
    beside the rest (`held`)."""
    if not isinstance(error, ReplyBudgetTooSmallError):
        return error
    return _too_small(int(error.extra["min_reply_chars"]) - _SHARE_GIVEN_BACK + held, budget)


def _too_small(min_reply_chars: int, budget: ReplyBudget) -> ReplyBudgetTooSmallError:
    """The refusal of a budget that serves no page of the first item beside the rest:
    it names the least that does and offers to send fewer items."""
    assert budget.chars is not None and budget.bound_by is not None  # a refusal had a budget
    return ReplyBudgetTooSmallError(
        min_reply_chars=min_reply_chars,
        bound_by=budget.bound_by,
        chars=budget.chars,
        narrow=_ITEMS_NARROW,
        hints=_ITEMS_HINTS,
    )


async def _a_few_at_a_time[A, T](
    run: Callable[[A], Awaitable[T]], args: Sequence[A], at_once: int
) -> list[T]:
    """`run` over `args` in order, `at_once` side by side."""
    out: list[T] = []
    for i in range(0, len(args), at_once):
        out.extend(await asyncio.gather(*map(run, args[i : i + at_once])))
    return out
