"""Validate citations against structured results delivered during this answer."""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterator, Mapping, Sequence
from typing import Any

from pydantic import TypeAdapter, ValidationError

from server.assistant.api.models import AssistantCitation
from server.assistant.app.tools import Receipt
from server.assistant.domain import live_cites
from server.assistant.domain import support as rule
from server.assistant.domain.citation_fields import SNIPPET_CHARS, display_fields
from server.assistant.domain.citations import (
    Citation,
    parse,
    plan_params,
    query_statement,
    section_path,
)
from server.assistant.domain.feedback import MAX_CITED_ITEMS, CitedItem
from server.knowledge.api.models_docset import DocSetSpec
from server.live.app.query import parse_address
from server.llm.agent import CitationSpan
from server.observability.event_args import project_result
from server.operations.toolsets import ASSISTANT_CITABLE_OPS, ASSISTANT_NO_NAMESPACE_DATA_OPS

log = logging.getLogger(__name__)
# An `insights.query` call's document sets, read as the op reads them.
_DOC_SETS = TypeAdapter(dict[str, DocSetSpec])


def call_row(receipt: Receipt) -> rule.CallRow:
    """`receipt` as its ledger row records whether it found anything (`out_found`,
    `out_hits`): a miss, an empty found list and an abstention found nothing."""
    projected = project_result(receipt.result, op_name=receipt.op)
    return rule.CallRow(receipt.op, projected.get("out_found", ""), projected.get("out_hits", ""))


def support(
    text: str,
    receipts: list[Receipt],
    citations: list[AssistantCitation],
    *,
    unknown_names: list[str] | None = None,
) -> str:
    return rule.support_of(
        [rule.VERIFIED if c.verified else rule.UNREAD for c in citations],
        text=text,
        calls=rule.derive([call_row(r) for r in receipts if _read(r)]),
        citable=ASSISTANT_CITABLE_OPS,
        no_data=ASSISTANT_NO_NAMESPACE_DATA_OPS,
        unknown_names=unknown_names,
    )


def _read(receipt: Receipt) -> bool:
    """Whether a receipt is a read the support counts: a live request is one only when a
    citation may name one of its calls (`live_cites.succeeded`), so neither one every call
    of which was refused nor one that answered estimates alone, which carry no receipt."""
    return receipt.op != live_cites.LIVE_OP or any(
        map(live_cites.succeeded, live_cites.calls(receipt.result))
    )


# Only structured result containers are walked. Text, snippets, arbitrary records
# and memory values cannot fabricate a second source by containing JSON or a citation.
_CONTAINERS = frozenset(
    {
        "results",
        "rows",
        "hits",
        "definitions",
        "memories",
        "sections",
        "listed",
        "lines",
        "memory",
        "document",
        "unit",
        "data",
    }
)


def result_nodes(value: Any) -> Iterator[dict[str, Any]]:
    """Every dict of a structured result, the result itself first, walking only its
    containers (`_CONTAINERS`), depth first."""
    if isinstance(value, dict):
        yield value
        for key in _CONTAINERS & value.keys():
            yield from result_nodes(value[key])
    elif isinstance(value, list):
        for item in value:
            yield from result_nodes(item)


def _cited_version(citation: Citation) -> str:
    """The version a memory citation names, as written after its `@v`."""
    return citation.text.rsplit("@v", 1)[-1][:-1]


# The section of a `search.query` result whose hits a citation of each kind names.
_SEARCH_SECTION = {"memory": "memory", "doc": "knowledge"}
# The reads whose results `_matching_node` walks (`result_nodes`) for a memory citation's version.
_MEMORY_WALKED = frozenset({"memory.search", "memory.get", "memory.list", "memory.inspect"})
# Those and the reads it finds the version in directly: a `search.query` section's hit and
# a `memory.history` row.
_MEMORY_READS = _MEMORY_WALKED | {"search.query", "memory.history"}


def _memory_node(citation: Citation, node: dict[str, Any], key: object = None) -> bool:
    """Whether `node` is the memory version `citation` names: its key (`key` where the
    node names none) and its version."""
    key = node.get("memory_key", node.get("key")) or key
    version = node.get("version_text") or node.get("version")
    return key == citation.key and str(version) == _cited_version(citation)


def _doc_node(citation: Citation, node: dict[str, Any], result: dict[str, Any]) -> bool:
    """Whether `node` is the passage `citation` names: its document (`result`'s where the
    node names none), the revision and the section the citation names, if any."""
    if node.get("source_uri", result.get("source_uri")) != citation.source_uri:
        return False
    if citation.revision and str(node.get("revision")) != citation.revision:
        return False
    section = node.get("section", node.get("heading_path", ""))
    if isinstance(section, list):
        section = " > ".join(map(str, section))
    return not citation.section or section_path(str(section)) == citation.section


def _search_hit(citation: Citation, result: dict[str, Any]) -> dict[str, Any] | None:
    """The hit of a `search.query` result that `citation` names: a memory citation's in
    its `memory` section, a document citation's in its `knowledge` section; None for one
    of another kind. The section's hits themselves, never their text or nested
    containers: a citation found only inside a hit's snippet or body names no hit of this
    answer."""
    section = result.get(_SEARCH_SECTION.get(citation.kind, ""))
    hits = section.get("results") if isinstance(section, dict) else None
    for hit in hits if isinstance(hits, list) else ():
        if not isinstance(hit, dict):
            continue
        if (
            _memory_node(citation, hit)
            if citation.kind == "memory"
            else _doc_node(citation, hit, {})
        ):
            return hit
    return None


def _matching_node(citation: Citation, receipt: Receipt) -> dict[str, Any] | None:
    """The item of `receipt`'s result that `citation` names, or None when it names none:
    the `memory.history` row of its version, a `search.query` section's hit, the document
    a `knowledge.get` read, else the walked node (a memory, a search hit, a grep line, a
    code unit). A statement is bound across every receipt (`_sql_match`)."""
    result, op = receipt.result, receipt.op
    if op == "search.query":
        return _search_hit(citation, result)
    if citation.kind == "memory" and op == "memory.history":
        rows = result.get("rows")
        if receipt.arguments.get("memory_key") != citation.key or not isinstance(rows, list):
            return None
        return next(
            (
                row
                for row in rows
                if isinstance(row, dict)
                and "value" in row
                and row.get("redacted_at") is None
                and str(row.get("version_text") or row.get("version")) == _cited_version(citation)
            ),
            None,
        )
    for node in result_nodes(result):
        if citation.kind == "memory" and op in _MEMORY_WALKED:
            key = None
            if op == "memory.get" and node is result and result.get("found"):
                key = result.get("canonical_key") or receipt.arguments.get("memory_key")
            if _memory_node(citation, node, key):
                return node
        if citation.kind == "doc" and op in ("knowledge.search", "knowledge.get"):
            # A read that names `fields`, a links read's `next` that asks for the graph
            # alone, holds no text of its document to cite.
            if op == "knowledge.get" and (
                result.get("found") is not True or "fields" in receipt.arguments
            ):
                continue
            if _doc_node(citation, node, result):
                # A read's sections carry no fields of their document: its result does.
                return result if op == "knowledge.get" else node
        # A grep line carries no section and no revision: it verifies a citation of the
        # document alone.
        if citation.kind == "doc" and op == "knowledge.grep":
            if (
                node.get("source_uri") == citation.source_uri
                and not citation.section
                and not citation.revision
            ):
                return node
        if citation.kind == "code" and op in ("code.symbol", "code.search"):
            if node.get("path") == citation.path:
                line = int(citation.text.rsplit(":", 1)[-1][:-1])
                start, end, body = node.get("start_line"), node.get("end_line"), node.get("body")
                # Cards and skeletons retain source bounds for code the answer did not read.
                if (
                    node.get("elided", False) is not False
                    or node.get("granularity", "unit") not in ("unit", "file")
                    or node.get("kind") == "class_skeleton"
                    or not isinstance(body, str)
                    or not body.strip()
                ):
                    continue
                if (
                    type(start) is int
                    and type(end) is int
                    and 0 < start <= line <= end
                    and len(body.splitlines()) == end - start + 1
                ):
                    return node
    return None


def cited_nodes(text: str, receipts: Sequence[Receipt]) -> list[dict[str, Any]]:
    """The item each citation of `text` names, in citation order: a statement's result
    from the call it binds to (`_sql_match`), else the node of the first receipt that
    verifies it (`_matching_node`). A help citation, or one no receipt verifies, names
    none, and a match that cannot be read (a line number that is not one) is skipped."""
    out: list[dict[str, Any]] = []
    for citation in parse(text):
        if citation.kind == "help":
            continue
        if citation.kind == "sql":
            bound, _ = _sql_match(citation, receipts)
            if bound is not None:
                out.append(bound.result)
            continue
        for receipt in receipts:
            try:
                node = _matching_node(citation, receipt)
            except (ValueError, TypeError):
                continue
            if node is not None:
                out.append(node)
                break
    return out


def _matched(citation: Citation, receipts: list[Receipt]) -> tuple[dict[str, Any] | None, str]:
    """The display fields of the item `citation` names (`display_fields`), from the
    receipt it binds to: a statement's own call (`_sql_match`), else the first receipt
    that holds the item. A memory citation's decision is read off every receipt that
    holds its version, since a later read can serve its quote more fully. None and the
    reason when no receipt holds the item."""
    if citation.kind == "sql":
        bound, reason = _sql_match(citation, receipts)
        if bound is None:
            return None, reason
        return display_fields(bound.op, bound.result, bound.result, _applied(bound.arguments)), ""
    if citation.kind != "memory":
        for receipt in receipts:
            node = _matching_node(citation, receipt)
            if node is not None:
                return display_fields(receipt.op, node, receipt.result, receipt.arguments), ""
        return None, _UNREAD
    matches = [
        (receipt, node)
        for receipt in receipts
        if receipt.op in _MEMORY_READS and (node := _matching_node(citation, receipt)) is not None
    ]
    if not matches:
        return None, _UNREAD
    receipt, node = matches[0]
    reads = [node for _, node in matches]
    return display_fields(receipt.op, node, receipt.result, receipt.arguments, reads), ""


def _applied(arguments: dict[str, Any]) -> dict[str, Any]:
    """A statement call's `arguments` with its document sets as the op applied them, the
    filters its statement's comment lines name: blank tags dropped, each prefix stripped
    and named once. The op refuses a call whose sets do not validate, so a call that ran
    has none; a receipt that holds one anyway names no set."""
    try:
        sets = _DOC_SETS.validate_python(arguments.get("doc_sets") or {})
    except ValidationError:
        sets = {}
    return {**arguments, "doc_sets": {name: spec.model_dump() for name, spec in sets.items()}}


def _sql_match(citation: Citation, receipts: Sequence[Receipt]) -> tuple[Receipt | None, str]:
    """The one query receipt (`query_statement`) a sql citation binds to, or None and why
    not.

    Only calls that ran count: a refused call read nothing and left no receipt. A citation
    whose text is a statement a call returned binds to that call: an `insights.query`
    statement, or the one a `knowledge.query` plan ran (`receipt.sql`). That statement
    writes its values as parameters, so it binds only when every call that returned it
    ran with the same ones (`plan_params`): the same plan shape run with different values
    is ambiguous. Otherwise one whose text is the SQL an `insights.query` call sent binds
    only when every call that sent it ran the same statement: the same SQL run with
    different document sets is ambiguous. Texts compare exactly once their outer
    whitespace is stripped, so a statement with a comment line reordered or rewritten, or
    with only some of them dropped, matches nothing; with all of them dropped it is the
    SQL the call sent."""
    text = citation.sql.strip()
    # Another op's receipt, or a result whose statement could not be read (an empty one),
    # binds no citation.
    runs = [
        (receipt, statement)
        for receipt in receipts
        if (statement := query_statement(receipt.op, receipt.arguments, receipt.result).strip())
    ]
    ran = [receipt for receipt, statement in runs if statement == text]
    if ran:
        if len({plan_params(r.result) for r in ran if r.op == "knowledge.query"}) > 1:
            return None, _PARAMS_AMBIGUOUS
        return ran[0], ""
    sent = [
        (receipt, statement)
        for receipt, statement in runs
        if receipt.op == "insights.query" and str(receipt.arguments.get("sql", "")).strip() == text
    ]
    if not sent:
        return None, _UNREAD
    if len({statement for _, statement in sent}) > 1:
        return None, _SQL_AMBIGUOUS
    return sent[0][0], ""


def _int_or(value: Any, default: int) -> int:
    """`value` as an integer; `default` when it is none or not an integer."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def cited_items(
    text: str, receipts: list[Receipt], *, home: str, verified: Collection[str]
) -> tuple[CitedItem, ...]:
    """The memory and document citations of `text` that `verify` verified, whose texts
    are `verified`, so one whose provider span failed its quote check is left out: one
    item per (kind, namespace, key, version), at most MAX_CITED_ITEMS, in citation order,
    each read from the receipt that holds it. A document's revision comes from the
    citation, else from the node that verified it, and its `doc_id` only from a
    `knowledge.get` read; a memory's version from the citation, digits by its pattern. A
    revision that is no integer reads as 0, unknown."""
    items: dict[tuple[str, str, str, int], CitedItem] = {}
    for citation in parse(text):
        if citation.kind not in ("memory", "doc") or citation.text not in verified:
            continue
        for receipt in receipts:
            node = _matching_node(citation, receipt)
            if node is None:
                continue
            ns = str(node.get("namespace") or receipt.arguments.get("namespace") or home)
            if citation.kind == "memory":
                version = int(_cited_version(citation))
                item = CitedItem("memory", ns, citation.key, version, -1, True)
            else:
                revision = _int_or(citation.revision or node.get("revision"), 0)
                doc_id = str(node.get("doc_id") or "") if receipt.op == "knowledge.get" else ""
                chunk = _int_or(node.get("chunk_idx", -1), -1)
                item = CitedItem("document", ns, citation.source_uri, revision, chunk, True, doc_id)
            items.setdefault((item.kind, item.namespace, item.item_key, item.version), item)
            break
        if len(items) == MAX_CITED_ITEMS:
            break
    return tuple(items.values())


def _help(citation: Citation, receipts: list[Receipt]) -> tuple[str, str] | None:
    path = citation.path.removeprefix("docs/")
    candidates: dict[tuple[str, ...], str] = {}
    without_title: dict[tuple[str, ...], str] = {}
    for receipt in receipts:
        result = receipt.result
        if receipt.op != "help.get" or not result.get("found") or result.get("path") != path:
            continue
        if not isinstance(result.get("text"), str) or not result["text"].strip():
            continue
        if not citation.section:
            return path, ""
        nodes = [result]
        if (
            result.get("truncated") is False
            and not receipt.arguments.get("offset", 0)
            and not receipt.arguments.get("section")
            and not receipt.arguments.get("anchor")
        ):
            nodes.extend(result.get("sections", []))
        for node in nodes:
            section = section_path(str(node.get("section", "")))
            anchor = node.get("anchor")
            if section and isinstance(anchor, str) and anchor:
                candidates.setdefault(section, anchor)
                title = section_path(str(result.get("title", "")))
                if title and section[: len(title)] == title:
                    without_title.setdefault(section[len(title) :], anchor)
    exact = candidates.get(citation.section) or without_title.get(citation.section)
    if exact is not None:
        return path, exact
    matches = [
        anchor
        for section, anchor in candidates.items()
        if section[-len(citation.section) :] == citation.section
    ]
    return (path, matches[0]) if len(matches) == 1 else None


_UNREAD = "this answer did not read this source"
_NOT_QUOTED = "the cited text is not in what this answer read"
_SQL_AMBIGUOUS = (
    "this SQL ran more than once with different document sets; cite the statement the "
    "result returned, comment lines included"
)
_PARAMS_AMBIGUOUS = (
    "this statement ran more than once with different parameters, which its text does not "
    "show; count them in one call"
)
_NO_LIVE = "this answer ran no such live operation"
_AMBIGUOUS = "the live citation is ambiguous"


def _live(citation: Citation, receipts: list[Receipt]) -> AssistantCitation:
    """A live citation, verified when the calls of this answer's `live.query` receipts
    that answered (`ok` or `partial`) under a receipt digest starting with the cited one
    share one digest: it then carries what the first of them answered, never its rows,
    and the title of its operation the host gave the call when the answer offered it
    ('' for one it did not, `live_cites.annotate`). An ad hoc statement's call
    (`generated`) names its live source in `ref` and `namespace`, no operation, and the
    statement's digest as its parameter digest."""
    pool = [
        call
        for receipt in receipts
        if receipt.op == live_cites.LIVE_OP
        for call in live_cites.calls(receipt.result)
    ]
    hits = live_cites.matches(pool, citation.digest)
    if len(hits) != 1:
        return AssistantCitation(
            kind="live", text=citation.text, reason=_AMBIGUOUS if hits else _NO_LIVE
        )
    (hit,) = hits.values()
    op, named = str(hit.get("op") or ""), hit.get("source")
    source: Mapping[str, Any] = named if isinstance(named, Mapping) else {}
    if hit.get("generated") is True:
        namespace, operation, title = str(source.get("namespace") or ""), "", ""
        digest = str(hit.get("statement_digest") or "")
    else:
        address, offered = parse_address(op), hit.get("title")
        namespace, operation = (address[0] if address else ""), op
        title = offered if isinstance(offered, str) else ""
        digest = str(hit.get("operation_digest") or "")
    return AssistantCitation(
        kind="live",
        text=citation.text,
        verified=True,
        ref=op,
        namespace=namespace,
        operation=operation,
        operation_title=title,
        parameter_digest=digest,
        fetched_at=hit.get("as_of"),
        row_count=hit.get("row_count"),
        source=str(source.get("name") or ""),
        complete=hit.get("status") == "ok" and not hit.get("truncated"),
    )


def cited_live_calls(
    receipts: Sequence[Receipt], cited: Sequence[AssistantCitation]
) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    """The (request entry, reply entry) of each `live.query` call a verified live citation
    of `cited` names, once per call (`live_cites.cited_calls`)."""
    prefixes = [
        c.digest
        for citation in cited
        if citation.kind == "live" and citation.verified
        for c in parse(citation.text)
    ]
    requests = [(r.arguments, r.result) for r in receipts if r.op == live_cites.LIVE_OP]
    return live_cites.cited_calls(requests, prefixes)


def _cited_text(span: CitationSpan) -> str | None:
    """The read text of the blocks the span cites, when it names the address of a result
    its request sent, a block range inside it, and text those blocks hold; else None."""
    result = span.result
    if result is None or span.source != result.source:
        return None
    return result.quoted(span.start_block, span.end_block, span.cited_text)


def verify(
    text: str,
    receipts: list[Receipt],
    spans: Sequence[CitationSpan] = (),
    *,
    run_id: str = "",
) -> list[AssistantCitation]:
    """Each citation in `text`, verified when one of `receipts` holds what it names, with
    the display fields of the item it matched; an unverified or help citation carries
    none.

    Each provider citation span in `spans` is checked as well. A span that fails marks the
    citation of its result's marker unverified, and one that names no result of its
    request adds an unverified `[doc:]` citation. A span that holds gives its citation
    the read text of the blocks it cites as its snippet, never the provider's quote,
    which only has to fold to a part of them."""
    failed: set[str] = set()
    quoted: dict[str, str] = {}
    for position, span in enumerate(spans):
        marker = span.result.marker if span.result else ""
        cited = _cited_text(span)
        if cited is None:
            log.debug("assistant citation span failed: run=%s index=%s", run_id, position)
            failed.add(marker)
        else:
            quoted.setdefault(marker, cited)
    out = []
    for citation in parse(text):
        if citation.kind == "live":
            out.append(_live(citation, receipts))
            continue
        help_source = _help(citation, receipts) if citation.kind == "help" else None
        fields, reason = (
            (None, _UNREAD) if citation.kind == "help" else _matched(citation, receipts)
        )
        unquoted = citation.text in failed
        if unquoted:
            fields = None
        elif fields is not None and citation.text in quoted:
            fields["snippet"] = _snippet(quoted[citation.text])
        verified = help_source is not None or fields is not None
        out.append(
            AssistantCitation(
                kind=citation.kind,
                text=citation.text,
                ref=help_source[0] if help_source else citation.ref,
                anchor=help_source[1] if help_source else "",
                verified=verified,
                reason="" if verified else (_NOT_QUOTED if unquoted else reason),
                **(fields or {}),
            )
        )
    if "" in failed:
        out.append(AssistantCitation(kind="doc", text="[doc:]", reason=_NOT_QUOTED))
    return out


def _snippet(cited: str) -> str:
    return " ".join(cited.split())[:SNIPPET_CHARS]
