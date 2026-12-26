"""code.symbol: definitions by name, id or location, with the bodies, enrichment,
uses, hierarchy and neighbour legs read beside them.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections import Counter, defaultdict
from collections.abc import Awaitable
from typing import TYPE_CHECKING, Any, Literal

from server.code.api.models_symbol import (
    DIFF_NAMES_LISTED,
    EDIT_CONTEXT_MAX_NAMES,
    EDIT_NAME_CHARS,
    EDIT_TEST_CONTEXT_LINES,
    CodeEditContextInput,
    CodeEditContextTarget,
    CodeSymbolInput,
    CodeSymbolOutput,
)
from server.code.app import lead as code_lead
from server.code.app import shipments
from server.code.app import symbol_uses as _uses_brief
from server.code.app.common import (
    answer_args,
    new_trace_run_id,
    require_code_intel,
    resolve_code_identity,
    schedule_code_trace,
    tier_of,
)
from server.code.app.grep_source import GREP_MATCH_TEXT_CHARS
from server.code.app.index.pr_overlay import (
    WORKING_SHAPE,
    has_working,
    index_alone,
    reads_post_image,
)
from server.code.app.index.sent_text import sent_tree
from server.code.app.index.symbol_forms import resolved_by_of
from server.code.app.registrations import SeedRegistrations, seed_registrations
from server.code.app.spans import (
    code_span,
    current_stage_ms,
    set_code_span_attributes,
    span_attrs,
    start_stage_wall,
)
from server.code.app.symbol.edit_calls import edit_calls, merge_calls
from server.code.app.symbol.edit_lessons import (
    attach_current_lessons,
    attach_verified_caller_lessons,
)
from server.code.app.symbol.edit_reads import read_sources_for_definitions
from server.code.app.symbol.edit_reads_gate import gather_edit_reads
from server.code.app.symbol.hierarchy import _symbol_hierarchy
from server.code.app.symbol.named_examples import named_test_examples, owning_type
from server.code.app.symbol.neighbours import (
    _attach_enclosing_neighbours,
    _soft,
    documented_in_for,
)
from server.code.app.symbol.numbered import numbered_bundle, numbered_sources, numbered_unit
from server.code.app.symbol.outline import _container_skeleton, _is_large_container, sent_unit
from server.code.app.symbol.resolve import (
    _indexed_commit,
    _parse_file_symbol,
    _parse_location,
    _resolve_symbols,
    _seed_ids_of,
    line_candidates,
    near_misses,
    symbol_body,
    symbols_at_locations,
)
from server.code.app.symbol.sent import SentLookup, sent_lookup
from server.code.app.symbol.test_links import LINK_DEPTH, definition_gate, mirror_tests
from server.code.app.symbol.uses import _mention_leg, _symbol_uses
from server.code.domain.index.overlay_merge import OVERLAY_TIER, OverlayChange
from server.code.domain.lesson import code_lessons
from server.code.store.index import CodeRepo
from server.core.errors import ValidationError
from server.identity.app.request_scope import request_narrowed
from server.memory.app.code_plane_reads import fit_symbol_lessons
from server.memory.domain import code_change
from server.observability import degradations
from server.observability.budget_shape import note_budget_shape
from server.settings import settings

if TYPE_CHECKING:
    from server.code.app.at_commit import AtCommit
    from server.code.app.symbol.edit_target import EditTarget
    from server.code.domain.units import CodeUnit

logger = logging.getLogger(__name__)

# The definitions a name returns source for, and the candidates a placed name lists.
# not a setting: the operations page states this cap
MAX_DEFINITIONS = 10


async def _symbol_neighbours(
    repo: CodeRepo, org: str, ns: str, rows: list[dict[str, Any]], input: CodeSymbolInput
) -> tuple[list[dict[str, Any]], int]:
    """The neighbours block (as code.grep serves it) with the resolved definitions as
    anchors (distinct qualified names, both tiers' ids joined from the rows in hand): k
    callers, callees, tests and citing documents each. Only when the request sets
    `neighbours` (unset = off, the measured default); fail-open."""
    if not input.neighbours or not rows:
        return [], 0
    anchors: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in rows[:20]:
        qn = str(r.get("qualified_name") or "")
        if not qn or qn in seen or not r.get("symbol_id"):
            continue
        seen.add(qn)
        anchors.append(
            {
                "symbol_id": str(r["symbol_id"]),
                "qualified_name": qn,
                "symbol": str(r.get("name") or qn.rsplit("::", 1)[-1]),
                "path": str(r.get("path") or ""),
                "kind": str(r.get("kind") or "function"),
            }
        )
    try:
        entries, _capped, tokens = await _attach_enclosing_neighbours(
            repo, org, ns, anchors, rows, input.neighbour_k
        )
    except Exception as e:  # the definitions are served without the block
        logger.warning("code.symbol: neighbours block failed for %r", input.name, exc_info=True)
        degradations.partial("code_index", "neighbours_dropped", e)
        return [], 0
    return entries, tokens


async def _dependency_presence(
    input: CodeSymbolInput, org: str, ns: str
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """When the namespace defines no such symbol and its entry names `depends_on`
    namespaces, the definition's presence per dependency the caller may read (the shared
    presence run, one deadline). Loom added those namespaces, so one the caller cannot
    read is left out unnamed; one whose grant could not be read is noted, unnamed, as a
    possibly short answer. A location, a symbol_id or an entry without dependencies asks
    nothing. The files a request sent are of this namespace alone."""
    if input.symbol_id or not input.name or _parse_location(input.name):
        return [], {}
    from server.code.domain.index.repos import repo_for_namespace

    cfg = repo_for_namespace(org, ns)
    deps = tuple(d for d in cfg.depends_on if d != ns) if cfg is not None else ()
    if not deps:
        return [], {}
    from server.auth.authz import row_reach
    from server.code.app import presence as code_presence
    from server.operations.base import Role

    def sub_for(dep: str) -> CodeSymbolInput:
        return input.model_copy(
            update={
                "namespace": dep,
                "namespaces": [],
                "presence": False,
                "include_body": False,
                "include_history": False,
                "include_examples": False,
                "include_lessons": False,
                "uses": False,
                "lead": False,
                "working_files": {},
                "working_deleted": [],
                "working_diff": "",
            }
        )

    try:
        verdicts = await asyncio.gather(*(row_reach(org, d, Role.VIEWER) for d in deps))
        if None in verdicts:  # a grant read failed: a dependency may be missing, unnamed
            degradations.partial("identity", "dependency_unverified")
        readable = [d for d, ok in zip(deps, verdicts, strict=True) if ok]
        if not readable:
            return [], {}
        with code_span("symbol.dependency", seeds=len(readable)), index_alone():
            rows = await code_presence.run(
                input,
                readable,
                sub_for,
                handle_code_symbol,
                row_of=code_presence._symbol_row,
                op="code.symbol",
            )
    except Exception as e:  # the miss is served without its dependency rows
        logger.info("code.symbol: dependency presence declined for %s/%s", org, ns, exc_info=True)
        degradations.partial("code_index", "dependency_presence_unread", e)
        return [], {}
    return rows, code_presence.summarize(rows)


async def _staged(name: str, coro: Any) -> Any:
    """A leg's wall under its own stage name, so the trace row says which side read grew
    when a namespace did."""
    with code_span(name):
        return await coro


async def _pinned_leads(
    org: str,
    ns: str,
    head: list[dict[str, Any]],
    input: CodeSymbolInput,
    *,
    indexed: list[dict[str, Any]],
    started: float,
    shape: str,
) -> code_lead.Block:
    """The lead block as of `input.at_commit`. A commit that does not resolve raises, so the
    call is refused where the block is joined, as on code.test_gate; one the wall leaves no
    time to place serves no block. With no definition to lead with, the commit is not
    read."""
    at = input.at_commit if code_lead.lead_definition(head) is not None else ""
    limit = code_lead.wall_s("code.symbol", started, shape) if at else 0.0
    try:
        pin = await code_lead.pin(org, ns, at, op="code.symbol", limit_s=limit)
    except TimeoutError:
        degradations.partial("code_index", "lead_at_commit_deadline", "lead_wall")
        return code_lead.Block([], ran=False)
    return await code_lead.definition_leads(
        "code.symbol",
        org,
        ns,
        head,
        indexed=indexed,
        agent=input.agent,
        user_id=input.user_id,
        started=started,
        shape=shape,
        pin=pin,
    )


class _SymbolLegs:
    """The reads of a code.symbol answer that need only the resolved definitions, started
    together the moment the rows are in hand and awaited where their result is joined. Every
    leg is fail-open on its own (a missing block never fails the definitions), but for the
    lead's `at_commit` refusal; `cancel()` reaps the ones still running when the handler
    fails before joining them."""

    def __init__(
        self,
        repo: CodeRepo,
        org: str,
        ns: str,
        input: CodeSymbolInput,
        rows: list[dict[str, Any]],
        *,
        for_edit: bool,
        matched_members: bool,
        related_test_names: tuple[str, ...],
        started: float,
        sent: SentLookup | None,
    ) -> None:
        served = rows if matched_members else rows[:MAX_DEFINITIONS]
        # every read but the lead's is of what is kept about the indexed code
        rows = sent.as_indexed(rows) if sent is not None else rows
        head = rows[: len(served)]
        self.hashes = asyncio.ensure_future(
            _chunk_hashes(repo, org, ns, [r for r in served if r.get("tier") != OVERLAY_TIER])
        )
        # uses leg: the grep for the name's mentions runs beside the body reads, never
        # after them; additive, never fatal.
        self.uses = (
            asyncio.ensure_future(_symbol_uses(repo, org, ns, head, limit=input.uses_limit))
            if input.uses
            else None
        )
        # the compact block: asked for; one declaration only; an explicit `uses`
        # (the full list) wins.
        want_brief = input.uses_brief and not input.uses
        self.brief_declined = want_brief and not _uses_brief.one_declaration(head)
        self.brief = (
            asyncio.ensure_future(
                _uses_brief.uses_brief(
                    repo,
                    org,
                    ns,
                    head,
                    mention_leg=_mention_leg,
                )
            )
            if want_brief and not self.brief_declined
            else None
        )
        # an edit read's production callers and own callees
        self.calls = (
            asyncio.ensure_future(_staged("symbol.edit_calls", edit_calls(repo, org, ns, head)))
            if for_edit
            else None
        )
        # the budget shape the call is priced by, known before the lead legs start
        self.shape = _call_shape(input, brief_started=self.brief is not None)
        # the lead block (callers through overrides, coverage, the PRs that changed it)
        # under that shape's wall. An edit read builds no block.
        self.lead = (
            asyncio.ensure_future(
                _staged(
                    "symbol.lead",
                    _pinned_leads(
                        org,
                        ns,
                        served,
                        input,
                        indexed=head,
                        started=started,
                        shape=self.shape,
                    ),
                )
            )
            if input.lead and not for_edit
            else None
        )
        self.leads = self.lead is not None and code_lead.lead_definition(served) is not None
        if self.lead is not None:
            # read when it is dropped unjoined, so a refused commit is not logged as lost
            self.lead.add_done_callback(code_lead.retrieved)
        self.enrich = asyncio.ensure_future(
            _enrichment(
                repo,
                org,
                ns,
                input,
                head,
                for_edit=for_edit,
                matched_members=matched_members,
                related_test_names=related_test_names,
            )
        )
        self.documented_in = (
            asyncio.ensure_future(
                _staged("symbol.documented_in", _soft(documented_in_for(repo, org, ns, rows), []))
            )
            if input.include_relationships
            else None
        )
        self.block = asyncio.ensure_future(
            _staged("symbol.block", _symbol_neighbours(repo, org, ns, rows, input))
        )
        # a type's supertypes / subtypes (inherits edges); {} for functions
        self.hierarchy = (
            asyncio.ensure_future(
                _staged("symbol.hierarchy", _symbol_hierarchy(repo, org, ns, rows))
            )
            if input.include_relationships
            else None
        )
        # where the first definition, a function, is registered; an edit read's when the name
        # resolved to one declaration, as its calls
        self.registrations = (
            asyncio.ensure_future(
                _with_own_notes(
                    _staged(
                        "symbol.registrations",
                        seed_registrations(
                            repo,
                            org,
                            ns,
                            served[:1],
                            sent=sent.tree.registrations() if sent is not None else {},
                            unread=sent.tree.registrations_unread() if sent is not None else (),
                            defined=sent.tree.symbols() if sent is not None else (),
                            linked=(),
                        ),
                    )
                )
            )
            if input.include_relationships and (not for_edit or _uses_brief.one_declaration(head))
            else None
        )

    def drop_lead_unless_served(self, head: list[dict[str, Any]], units: list[CodeUnit]) -> None:
        """Cancel the lead legs when `units` (after `min_fan_in`) leave out the definition
        they read: `code_lead.fit` would withhold the block, so the call neither waits for
        the legs nor is priced by them."""
        picked = code_lead.lead_definition(head)
        if self.lead is not None and not (picked and code_lead.served([picked], units)):
            self.lead.cancel()
            self.lead, self.leads = None, False

    async def lead_block(self) -> code_lead.Block:
        return await self.lead if self.lead is not None else code_lead.Block([], ran=False)

    async def registered(self) -> SeedRegistrations:
        """Where the first definition is registered. An edit read says it only where its
        `callers` block counts none: beside callers, or without that block, neither the
        registrations nor what their read noted are in the answer."""
        if self.registrations is None:
            return SeedRegistrations()
        if self.calls is not None and (await self.calls).get("callers", {}).get("count") != 0:
            self.registrations.cancel()
            return SeedRegistrations()
        found: SeedRegistrations
        found, notes = await self.registrations
        degradations.restore(notes)
        return found

    def cancel(self) -> None:
        for t in (
            self.hashes,
            self.lead,
            self.uses,
            self.brief,
            self.calls,
            self.enrich,
            self.documented_in,
            self.block,
            self.hierarchy,
            self.registrations,
        ):
            if t is not None and not t.done():
                t.cancel()


async def _chunk_hashes(
    repo: CodeRepo, org: str, ns: str, head: list[dict[str, Any]]
) -> dict[str, str]:
    """Defining retrieval chunk hashes, including when the response elides a body.

    Memory links use complete normalized declaration fingerprints. A repository
    without this helper, or a failed read, leaves the retrieval hash unknown.
    """
    try:
        return await repo.chunk_hashes_for_symbols(
            org, ns, [str(r.get("symbol_id") or "") for r in head], rows=head
        )
    except Exception as err:  # noqa: BLE001 — additive, never fatal
        degradations.partial("code_index", "body_hash_unread", err)
        return {}


async def _symbol_bodies(
    repo: CodeRepo,
    org: str,
    ns: str,
    input: CodeSymbolInput,
    head: list[dict[str, Any]],
    *,
    expected_commit: str | None = None,
    sent: SentLookup | None = None,
) -> list[tuple[str, list[dict[str, Any]], str, str]]:
    """Complete bodies by default; explicitly capped large containers use outlines. A
    definition of a file in `sent` is read from its text."""

    async def one(r: dict[str, Any]) -> tuple[str, list[dict[str, Any]], str, str]:
        if sent is not None and r.get("tier") == OVERLAY_TIER:
            return sent_unit(
                sent.tree.files[r["path"]],
                r,
                include_body=input.include_body,
                token_budget=input.token_budget,
            )
        if input.include_body:
            if not input.token_budget or not _is_large_container(r):
                if expected_commit is None:
                    text = await symbol_body(repo, org, ns, r)
                else:
                    row = {
                        **r,
                        "_extent_commit": r.get("extent_commit") or r.get("indexed_commit"),
                        "_tier_ids": r.get("tier_ids"),
                    }
                    text = await symbol_body(repo, org, ns, row, expected_commit=expected_commit)
                if text:
                    return text, [], "", "unit"
            if expected_commit is None and _is_large_container(r):
                body, outline, outline_next = await _container_skeleton(
                    repo, org, ns, r, input.token_budget
                )
                if body or outline or outline_next:
                    return body, outline, outline_next, "skeleton" if body else "card"
            start = int(r.get("start_line") or 1)
            span = max(1, int(r.get("end_line") or start) - start + 1)
            return "", [], f"Read {r['path']} offset={start} limit={span}", "card"
        return "", [], "", "unit"

    return list(await asyncio.gather(*(one(r) for r in head)))


def _unit_with_body(r: dict[str, Any], body: tuple[str, list[dict[str, Any]], str, str]) -> Any:
    from server.code.domain.units import unit_from_symbol

    text, outline, next_step, granularity = body
    u = unit_from_symbol(r, body=text)
    if granularity == "skeleton":
        u.outline = outline
        u.granularity = "skeleton"
        u.next = next_step
    elif granularity == "card":
        u.elided = True
        u.granularity = "card"
        u.outline = outline
        start = max(1, u.start_line)
        span = max(1, u.end_line - start + 1)
        u.next = next_step or f"Read {u.path} offset={start} limit={span}"
    return u


async def _owner_context(
    repo: CodeRepo,
    org: str,
    ns: str,
    input: CodeSymbolInput,
    method: dict[str, Any],
    direct: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    from server.code.app import enrich as code_enrich

    want_examples = input.include_examples and not direct.get("examples")
    want_lessons = (
        input.include_lessons
        and not request_narrowed()
        # a lesson the token cap leaves out is not served, so the owner's stand in for it
        and not fit_symbol_lessons(direct.get("lessons") or [])
    )
    if not (want_examples or want_lessons):
        return {}
    owner = await owning_type(repo, org, ns, method)
    if owner is None:
        return {}
    # an owner read cut off (None) is dropped like an empty one: owner lessons only stand in
    # for the method's own, so they do not set lessons_unread
    reads: dict[str, Awaitable[list[dict[str, Any]] | None]] = {}
    if want_examples:
        reads["examples"] = named_test_examples(repo, org, ns, owner, input.example_context_lines)
    if want_lessons:
        reads["lessons"] = code_enrich.lessons_for_symbol(
            org,
            ns,
            symbol_name=owner["qualified_name"],
            paths=[owner["path"]],
            extra_namespaces=input.lesson_namespaces,
        )
    values = await asyncio.gather(*(_soft(read, []) for read in reads.values()))
    return {
        key: [{**row, "owner_symbol": owner["qualified_name"]} for row in rows]
        for key, rows in zip(reads, values, strict=True)
        if rows
    }


async def _no_enrichment() -> None:
    return None


async def _with_own_notes(coro: Awaitable[Any]) -> tuple[Any, list[degradations.Entry]]:
    """`coro`'s result and the degradation notes it recorded, kept out of the request's
    until the caller lists them (`degradations.restore`)."""
    with degradations.scoped() as notes:
        result = await coro
    return result, notes


def _member_lessons(
    names: list[str], groups: list[list[dict[str, Any]] | None], unread: list[str]
) -> list[dict[str, Any]]:
    """The lessons of the matched members `names`, one read each (`groups`), as one
    list: a memory linked to several members in the same state is one lesson that names
    them in `linked_symbols`, carries each member's relocated link in `code_moved` and
    what any of them relies on that changed, unless another of them changed itself.
    A member whose read was cut off or failed (None) is added to `unread`."""
    notes: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    joined: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for name, group in zip(names, groups, strict=True):
        if group is None:
            unread.append(name)
            continue
        for note in group:
            key = (
                note["namespace"],
                note["memory_key"],
                note.get("code_state") or "",
                note.get("changed_since") or "",
                note.get("suggestion") or "",
            )
            joined[key].append(note)
            linked = notes.setdefault(key, {**note, "linked_symbols": []})
            linked["linked_symbols"].append(name)
            listed = linked.get("code_moved", [])
            if more := [m for m in note.get("code_moved", []) if m not in listed]:
                linked["code_moved"] = [*listed, *more]
    stale = {key[:2] for key in notes if key[2] in code_change.STALE}
    return [
        code_change.without_dependencies(note)
        if key[:2] in stale
        else note | code_change.joined_dependency_fields(joined[key])
        for key, note in notes.items()
    ]


async def _owner_and_test_links(
    repo: CodeRepo,
    org: str,
    ns: str,
    input: CodeSymbolInput,
    row: dict[str, Any],
    out: dict[str, Any],
    *,
    read_owner: bool,
    read_links: bool,
) -> None:
    """Add the owning type's context and, when no test example turned up, the test links
    to `out`. The links read starts beside the owner's and is cancelled once the owner
    supplies an example."""
    from server.code.app import enrich as code_enrich

    links_read = (
        asyncio.create_task(
            _with_own_notes(
                _staged(
                    "enrich.test_links", code_enrich.bounded(_test_links(repo, org, ns, row), {})
                )
            )
        )
        if read_links
        else None
    )
    try:
        if read_owner:
            with code_span("enrich.owner_context"):
                out.update(
                    await code_enrich.bounded(_owner_context(repo, org, ns, input, row, out), {})
                )
        if links_read is not None and not out["examples"]:
            test_links, link_notes = await links_read
            out.update(test_links)
            degradations.restore(link_notes)
    finally:
        if links_read is not None and not links_read.done():
            links_read.cancel()


async def _enrichment(
    repo: CodeRepo,
    org: str,
    ns: str,
    input: CodeSymbolInput,
    head: list[dict[str, Any]],
    *,
    for_edit: bool = False,
    matched_members: bool = False,
    related_test_names: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Enrichment of the first definition (recent PRs, usage examples, lessons), the
    three reads gathered, each bounded and degradable; {} when not asked. Keyed on the
    resolved rows, which is what the units carry: their paths, their symbol ids, the
    first definition's qualified name."""
    if not head or not (input.include_history or input.include_examples or input.include_lessons):
        return {}
    from server.code.app import enrich as code_enrich

    paths = list(dict.fromkeys(str(r.get("path") or "") for r in head if r.get("path")))
    sids = _seed_ids_of(head)
    symbol = str(head[0].get("qualified_name") or "") or input.name

    # members whose lessons read was cut off or failed; non-empty sets lessons_unread
    unread: list[str] = []

    async def lessons() -> list[dict[str, Any]] | None:
        if request_narrowed():
            return []  # a token that may not read every user's lessons

        async def read(name: str) -> list[dict[str, Any]] | None:
            return await code_enrich.lessons_for_symbol(
                org, ns, symbol_name=name, paths=paths, extra_namespaces=input.lesson_namespaces
            )

        if not matched_members:
            return await read(symbol)
        names = list(dict.fromkeys(row["qualified_name"] for row in head))
        groups = await asyncio.gather(*(read(name) for name in names))
        return _member_lessons(names, groups, unread)

    ready_examples: list[dict[str, Any]] = []

    async def examples_for_definition() -> list[dict[str, Any]]:
        mirrors: dict[str, list[str]] = (
            await code_enrich.bounded(mirror_tests(repo, org, ns, paths, limit=None), {})
            if input.test_examples_only
            else {}
        )
        callers = code_enrich.usage_examples(
            repo,
            org,
            ns,
            sids,
            context_lines=input.example_context_lines,
            tests_only=input.test_examples_only,
            ready=ready_examples,
            related_names=related_test_names,
            mirror_paths=list(dict.fromkeys(p for tests in mirrors.values() for p in tests)),
        )
        if not (input.test_examples_only and _uses_brief.single_declaration(head)):
            return await callers
        named, sites = await asyncio.gather(
            code_enrich.bounded(
                named_test_examples(repo, org, ns, head[0], input.example_context_lines), []
            ),
            callers,
        )
        if for_edit and len(head) == 1 and not (named or sites):
            definition = head[0]
            revision = _indexed_commit(
                definition.get("extent_commit") or definition.get("indexed_commit")
            )
            with code_span("enrich.indirect_examples"):
                return await code_enrich.bounded(
                    code_enrich.indirect_test_examples(
                        repo,
                        org,
                        ns,
                        sids,
                        definition,
                        revision,
                        input.example_context_lines,
                        ready=ready_examples,
                        related_names=related_test_names,
                    ),
                    ready_examples,
                )
        by_line = {(site["path"], site["line"]): site for site in sites}
        named = [by_line.pop((site["path"], site["line"]), site) for site in named]
        if by_line and all(site.get("evidence") == "name_reference" for site in named):
            named = named[:2]
        return (named + list(by_line.values()))[:3]

    with code_span("symbol.enrich"):
        # Each enrichment read is its own stage, so a regression names the read (one
        # `symbol.enrich` wall would hide which of the three grew).

        prs, examples, lessons_out = await asyncio.gather(
            _staged("enrich.prs", _soft(code_enrich.recent_prs(repo, org, ns, paths), None))
            if input.include_history
            else _no_enrichment(),
            _staged(
                "enrich.examples",
                _soft(
                    examples_for_definition(), ready_examples if input.test_examples_only else None
                ),
            )
            if input.include_examples
            else _no_enrichment(),
            _staged("enrich.lessons", _soft(lessons(), None))
            if input.include_lessons
            else _no_enrichment(),
        )
    out: dict[str, Any] = {}
    if prs is not None:
        out["recent_prs"] = prs
    if examples is not None:
        out["examples"] = examples
    if lessons_out is not None:
        out["lessons"] = lessons_out
    if input.include_lessons and (lessons_out is None or unread):
        out["lessons_unread"] = True  # cut off or failed: not "no lessons"
    # the test links stand in when neither the definition nor its owner has a test example
    read_owner = for_edit and (matched_members or _uses_brief.single_declaration(head))
    read_links = for_edit and input.test_examples_only and examples is not None and not examples
    if read_owner or read_links:
        await _owner_and_test_links(
            repo, org, ns, input, head[0], out, read_owner=read_owner, read_links=read_links
        )
    if out.get("lessons"):
        out["lessons"] = fit_symbol_lessons(out["lessons"])
    return out


# Test files named beside a definition with no test call site.
# not a setting: the block stands in for the example list and has its length
_LINK_ROWS = 3


async def _test_links(
    repo: CodeRepo, org: str, ns: str, definition: dict[str, Any]
) -> dict[str, Any]:
    """`tests` and `test_link_state` of a definition with no test call site to show: what
    code.test_gate answers for an edit of it, so the two ops agree. {} for a definition in
    a test file."""
    gate = await definition_gate(repo, org, ns, [definition], depth=LINK_DEPTH, limit=_LINK_ROWS)
    state = next(iter(gate.states.values()), "")
    if not state:
        return {}
    keys = ("test_path", "why", "evidence", "hop", "run")
    rows = [{k: t[k] for k in keys if t.get(k) not in (None, "")} for t in gate.tests]
    return {"tests": rows, "test_link_state": state}


def _apply_enrichment(units: list[Any], enrichment: dict[str, Any]) -> None:
    """The enrichment rides on the first definition served."""
    if not units or not enrichment:
        return
    for field, value in enrichment.items():
        setattr(
            units[0], field, code_lessons.validate_python(value) if field == "lessons" else value
        )


def _alternatives(input: CodeSymbolInput, units: list[Any]) -> set[tuple[str, str]]:
    """The distinct definitions the answer leaves the caller to choose between. A
    `path:line` answers the definition at the line, served with the ones around it: a
    definition whose span holds another one of another name in the same file, such as the
    function around a lambda or an inner function, is that one's context, not an
    alternative to it. Overloads of one name stay alternatives, and a name's matches are
    all alternatives."""
    if input.symbol_id or _parse_location(input.name) is None:
        return {(u.symbol, u.signature) for u in units}

    def encloses(outer: Any, inner: Any) -> bool:
        return (
            outer.path == inner.path
            and outer.symbol != inner.symbol
            and outer.start_line <= inner.start_line
            and inner.end_line <= outer.end_line
            and (outer.start_line, outer.end_line) != (inner.start_line, inner.end_line)
        )

    return {
        (u.symbol, u.signature) for u in units if not any(encloses(u, other) for other in units)
    }


def _budget_definitions(units: list[Any], token_budget: int) -> tuple[list[Any], int, int]:
    """Reserve definitions and site metadata before optional context and lessons, and those
    before the changed code a lesson names."""
    from server.code.domain.units import budget_units, estimate_unit_tokens

    if not token_budget or not any(
        u.lessons or any("context" in site for site in u.examples) for u in units
    ):
        kept, tokens = budget_units(units, token_budget)
        return kept, tokens, 0
    bare = [
        u.model_copy(
            update={
                "lessons": [],
                "examples": [
                    {k: v for k, v in site.items() if k != "context"} for site in u.examples
                ],
            }
        )
        for u in units
    ]
    kept, tokens = budget_units(bare, token_budget)

    def give(unit: Any, field: str, rows: list[Any]) -> bool:
        """Set `field` of `unit` to `rows` when the budget holds them, and say if it did."""
        nonlocal tokens
        candidate = unit.model_copy(update={field: rows})
        extra = estimate_unit_tokens(candidate) - estimate_unit_tokens(unit)
        if tokens + extra > token_budget:
            return False
        setattr(unit, field, rows)
        tokens += extra
        return True

    left_out = sum(len(u.lessons) for u in units)
    marked: list[tuple[Any, int, Any]] = []
    for unit, original in zip(kept, units, strict=False):
        for lesson in original.lessons:
            alone = code_change.without_dependencies(lesson)
            if give(unit, "lessons", [*unit.lessons, alone]):
                left_out -= 1
                if alone != lesson:
                    marked.append((unit, len(unit.lessons) - 1, lesson))
        for index, site in enumerate(original.examples):
            if "context" in site:
                give(unit, "examples", _with_row(unit.examples, index, site))
    for unit, index, lesson in marked:
        give(unit, "lessons", _with_row(unit.lessons, index, lesson))
    return kept, tokens, left_out


def _of_first(
    registered: SeedRegistrations, head: list[dict[str, Any]], served: list[Any]
) -> SeedRegistrations:
    """`registered`, read for the first of `head`, when it is still the first definition of the
    answer: `min_fan_in`, `sort_by` and `token_budget` can put another there."""
    read_for = (head[0]["path"], int(head[0]["start_line"]))
    if served and (served[0].path, served[0].start_line) == read_for:
        return registered
    return SeedRegistrations()


def _tokens_of(*blocks: Any) -> int:
    """The estimated tokens of those of `blocks` that hold something."""
    from server.code.domain.units import estimate_json_tokens

    return sum(estimate_json_tokens(b) for b in blocks if b)


def _with_row(rows: list[Any], index: int, row: Any) -> list[Any]:
    return [*rows[:index], row, *rows[index + 1 :]]


def _attach_calls(budgeted: list[Any], calls: dict[str, Any]) -> int:
    """Put an edit read's calls on the definition served first (they are read for one
    declaration, whose tiers can be served as several rows) and answer their tokens.
    A single edit with an allowance prices these calls again with the final result."""
    from server.code.domain.units import estimate_json_tokens

    if not (budgeted and calls):
        return 0
    for field, value in calls.items():
        setattr(budgeted[0], field, value)
    return estimate_json_tokens(calls)


async def handle_code_edit_context(input: CodeEditContextInput) -> CodeSymbolOutput:
    require_code_intel()
    local = input.source_mode == "local_read"
    numbered = input.source_mode == "numbered"
    if local:
        if input.names or input.diff:
            raise ValidationError("local_read needs a single edit or a flow")
        input = input.model_copy(update={"include_related_source": False})
    if input.flow_to:
        from server.code.app.symbol.flow import edit_flow

        return await edit_flow(input)
    if input.diff:
        return await _edit_context_for_diff(input)
    if input.names:
        if input.name or input.clues:
            raise ValidationError("code.edit_context names cannot be combined with name or clues")
    elif not input.name and not input.clues:
        raise ValidationError("code.edit_context requires a name or literal clues")
    # File validation and packing can still change the cost or refuse the answer.
    pending: dict[str, Any] | None = (
        {} if (local or numbered or input.token_budget) and not input.names else None
    )
    if input.at_commit:
        answer = await _edit_context_at_commit(input, pending)
    elif input.names:
        return await _batched_edit_context(input)
    else:
        answer = await _single_edit_context(input, pending)
    if pending is not None:
        from server.code.app.symbol.edit_budget import _price, local_read, pack_edit

        if local:
            local_read(answer, input.name)
        if numbered and answer.definitions and not answer.edit_targets:
            # Source verification and clue matching require the unmodified text.
            org, ns = resolve_code_identity(input.org, input.namespace)
            answer.definitions = await numbered_bundle(CodeRepo(), org, ns, answer.definitions)
            if answer.read_sources:
                answer.read_sources = numbered_sources(answer.read_sources)
        budget = input.token_budget
        if input.reply_chars and (local or input.token_budget):
            ceiling = max(1, (input.reply_chars - 3) // 4)
            budget = min(budget or ceiling, ceiling)
        packed = pack_edit(answer, input.name, budget)
        if numbered and not budget:
            _price(packed)
        if pending:
            pending["tokens_returned"] = packed.tokens_returned
            if local or numbered:
                pending["args"] = dict(pending.get("args") or {}, source_mode=input.source_mode)
            schedule_code_trace(**pending)
        set_code_span_attributes(tokens_returned=packed.tokens_returned)
        return packed
    return answer


async def _edit_context_for_diff(input: CodeEditContextInput) -> CodeSymbolOutput:
    """The answer for a diff: the changed-line names of its first
    `code_edit_context_diff_reads` files (`_runs_in_files`) are read as one batch, which
    answers the first `code_edit_context_diff_reads` definitions, each by its first run
    (`_cut_to_reads`), as many as fit in `token_budget` (`_cut_to_budget`). The rest are
    listed in `names_not_read` (at most `DIFF_NAMES_LISTED`) and counted in
    `names_not_listed`, as are the runs in no definition past the bound."""
    from server.code.app.symbol.diff import changed_line_names

    if input.name or input.names or input.clues:
        raise ValidationError("code.edit_context diff cannot be combined with name, names or clues")
    org, ns = resolve_code_identity(input.org, input.namespace)
    changed = changed_line_names(input.diff)
    if not changed:
        raise ValidationError(
            "code.edit_context diff changes no line of a file it keeps that a path:line name "
            "can spell: it only adds, copies, deletes or renames files, or changes only paths "
            "a name cannot spell (one without an extension such as Makefile, with a space, or "
            "quoted), or it is not a unified diff with file headers (--- a/path, +++ b/path) "
            "and hunks"
        )
    names = await _source_lines(CodeRepo(), org, ns, changed)
    if not names:
        raise ValidationError(
            "code.edit_context diff changes only files the index reads no definitions from "
            "(docs, plain config, a language it does not parse, or a path the repository "
            "entry leaves out)"
        )
    if long := next((name for name in names if len(name) > EDIT_NAME_CHARS), ""):
        raise ValidationError(
            f"code.edit_context diff names {long[:200]!r}, longer than the "
            f"{EDIT_NAME_CHARS} characters a name allows"
        )
    diff_reads = settings.code_edit_context_diff_reads
    taken = _runs_in_files(names, diff_reads)
    # model_copy skips validation: a diff's batch may pass the eight names a caller may send
    asked = input.model_copy(update={"diff": "", "names": taken})
    if input.at_commit:
        out = await _diff_at_commit(asked, diff_reads)
    else:
        out = await _batched_edit_context(asked, diff_reads=diff_reads)
    # the runs of the files past the ones taken are listed each by its own name
    listed = out.names_not_read + names[len(taken) :]
    out.names_not_read = listed[:DIFF_NAMES_LISTED]
    out.names_not_listed += len(listed) - len(out.names_not_read)
    if out.at_commit:
        # only the runs this answer reads or lists keep an entry
        shown = {target.name for target in out.edit_targets} | set(out.names_not_read)
        rows = [row for row in out.at_commit["names"] if row["name"] in shown]
        out.at_commit = {**out.at_commit, "names": rows} if rows else {}
    return out


async def _diff_at_commit(input: CodeEditContextInput, diff_reads: int) -> CodeSymbolOutput:
    """A diff's batch read at `at_commit`: the head names answered as `_read_batch` cuts
    them, under the diff's names. Only the first run of each read, and of each file gone
    at the head, gets a target, and an unread head name is listed by its first run. The
    definitions carry head spans, so the `at_commit` row of a first run that stands for
    later runs gives the last of them as `last`."""
    from server.code.app.symbol.lines_at import at_head_row

    at, at_head, differs = await _names_at_head(input)
    # the head can move several runs onto one line: a head name counts its runs
    runs_of = Counter(head for head in at_head if head)
    out = CodeSymbolOutput(definitions=[])
    read_of: dict[str, str] = {}
    if runs_of:
        out, read_of = await _read_batch(
            input.model_copy(update={"names": list(runs_of)}),
            diff_reads=diff_reads,
            runs_of=runs_of,
        )
    await _confirm_at(at)
    first_run, last_run = _runs_by_read(input.names, at_head, read_of)
    by_head = {target.name: target for target in out.edit_targets}
    differ = {row["name"]: row for row in differs}
    targets: list[CodeEditContextTarget] = []
    rows = []
    for name, head in zip(input.names, at_head, strict=True):
        if name not in last_run:
            continue  # a later run, answered and shown by its first
        if not head:
            targets.append(CodeEditContextTarget(name=name, status="not_found"))
        elif head in by_head:
            targets.append(by_head[head].model_copy(update={"name": name}))
        row = differ.get(name)
        if last_run[name] != name:
            # a first run names its last run even where the head did not move it
            row = {**(row or at_head_row(name, head)), "last": last_run[name]}
        if row:
            rows.append(row)
    out.edit_targets = targets
    out.names_not_read = [first_run[head] for head in out.names_not_read]
    if at.past and rows:
        out.at_commit = {"sha": at.sha, "head": at.head, "names": rows}
    return out


def _runs_by_read(
    names: list[str], at_head: list[str], read_of: dict[str, str]
) -> tuple[dict[str, str], dict[str, str]]:
    """A diff's runs grouped by the read that answers them: each read mapped to its first
    run, and each first run to its last run. A run's read is the head name that reads its
    definitions first (`read_of`), or the path of a file the head no longer holds."""
    first_run: dict[str, str] = {}
    last_run: dict[str, str] = {}
    for name, head in zip(names, at_head, strict=True):
        first = first_run.setdefault(read_of[head] if head else _name_path(name), name)
        last_run[first] = name
    return first_run, last_run


def _name_path(name: str) -> str:
    """The path of a `path:line` name."""
    return name.rsplit(":", 1)[0]


def _runs_in_files(names: list[str], max_files: int) -> list[str]:
    """The names up to the first name of a file past the first `max_files`. Each file
    taken costs one definitions read and, under `at_commit`, one git diff, whatever its
    run count."""
    seen: set[str] = set()
    taken: list[str] = []
    for name in names:
        path = _name_path(name)
        if path not in seen and len(seen) == max_files:
            break
        seen.add(path)
        taken.append(name)
    return taken


async def _source_lines(repo: CodeRepo, org: str, ns: str, names: list[str]) -> list[str]:
    """The `path:line` names in files the index reads definitions from (`is_lane`): by the
    language the index recorded for the file, or by its path for a file whose last ingest
    failed (a file over the size cap records no language) and for a file the index does
    not hold, which counts only where the namespace's repository entry takes it
    (`takes_path`: its path prefixes and its config's denylist, without the ignore and
    attributes files; a file refused only as generated is kept, since the ingest still
    declares its definitions). Docs, plain config and paths the repository entry leaves
    out take none of the reads a diff's names get."""
    from server.code.app.index.denylist import default_denylist, denylist_for, takes_path
    from server.code.app.index.ingest_parse import detect_lang, is_lane
    from server.code.domain.index.repos import repo_for_namespace

    paths = {name: _name_path(name) for name in names}
    rows = await repo.file_rows_for_paths(org, ns, list(dict.fromkeys(paths.values())))
    cfg = repo_for_namespace(org, ns)
    deny = denylist_for(cfg) if cfg is not None else default_denylist()
    prefixes = tuple(cfg.path_prefixes) if cfg is not None else ()

    def source(path: str) -> bool:
        if path in rows and not rows[path].get("index_error"):
            return is_lane(path, rows[path]["lang"])
        in_scope = path in rows or takes_path(prefixes, deny, path, declared=True)
        return in_scope and is_lane(path, detect_lang(path, b""))

    kept = {path for path in set(paths.values()) if source(path)}
    return [name for name in names if paths[name] in kept]


async def _names_at_head(
    input: CodeEditContextInput,
) -> tuple[AtCommit, list[str], list[dict[str, Any]]]:
    """`at_commit` resolved, each name as the head reads it ('' for a file the head no
    longer holds) and the `at_commit.names` rows of the names that differ (`lines_at`)."""
    from server.code.app import at_commit
    from server.code.app.symbol.lines_at import names_at_head

    org, ns = resolve_code_identity(input.org, input.namespace)
    if input.clues:
        raise ValidationError(
            "code.edit_context at_commit reads `names` or a `path:line` / `path:symbol` "
            "name; clues are text of the indexed head"
        )
    at = await at_commit.resolve(CodeRepo(), org, ns, input.at_commit, op="code.edit_context")
    assert at is not None  # resolve answers None only for an empty at_commit
    at_head, differs = await names_at_head(at, input.names or [input.name])
    return at, at_head, differs


async def _confirm_at(at: AtCommit) -> None:
    """The names were read at the head they were resolved at (`at_commit.confirm`): the
    answer's reads of index rows are done."""
    from server.code.app import at_commit

    await at_commit.confirm(at, op="code.edit_context")


async def _edit_context_at_commit(
    input: CodeEditContextInput, pending: dict[str, Any] | None
) -> CodeSymbolOutput:
    """The answer for a caller's names read at `at_commit`: each name as the head reads
    it, the targets and the names `token_budget` cut under the caller's own names."""
    at, at_head, differs = await _names_at_head(input)
    # a name of a file the head no longer holds ('') is answered not found, unresolved
    kept = [name for name in at_head if name]
    out = CodeSymbolOutput(definitions=[])
    if kept and input.names:
        out = await _batched_edit_context(
            input.model_copy(update={"names": list(dict.fromkeys(kept))})
        )
    elif kept:
        try:
            out = await _single_edit_context(input.model_copy(update={"name": kept[0]}), pending)
        except ValidationError:
            if input.token_budget or input.source_mode == "local_read":
                # A shipment can explain the mismatch. Return its retry before a 422.
                await _confirm_at(at)
            raise
    await _confirm_at(at)
    if input.names:
        out.edit_targets = _caller_targets(out.edit_targets, input.names, at_head)
        cut = set(out.names_not_read)
        out.names_not_read = [
            name for name, head in zip(input.names, at_head, strict=True) if head in cut
        ]
    if differs:
        out.at_commit = {"sha": at.sha, "head": at.head, "names": differs}
    return out


def _caller_targets(
    answered: list[CodeEditContextTarget], asked: list[str], at_head: list[str]
) -> list[CodeEditContextTarget]:
    """Rename the batch's targets to the caller's names. A name whose file is gone at the
    head is not_found, and one whose head name `token_budget` cut has no target."""
    by_head = {target.name: target for target in answered}
    targets: list[CodeEditContextTarget] = []
    for name, head in zip(asked, at_head, strict=True):
        if not head:
            targets.append(CodeEditContextTarget(name=name, status="not_found"))
        elif head in by_head:
            targets.append(by_head[head].model_copy(update={"name": name}))
    return targets


async def _single_edit_context(
    input: CodeEditContextInput, pending: dict[str, Any] | None
) -> CodeSymbolOutput:
    from server.code.app.symbol.edit_target import EditTarget, locate_edit_target

    started = time.monotonic()
    compact = bool(input.token_budget or input.source_mode == "local_read")
    # Defer memory until the file read verifies the edit and identifies its revision.
    lookup = input.model_copy(update={"include_lessons": False}) if compact else input
    if input.clues:
        target = await locate_edit_target(lookup)
        if target.declarations:
            answer, _ = await _read_batch(
                lookup.model_copy(update={"token_budget": 0}),
                located=target,
                started=started,
                pending=pending,
            )
            return answer
    else:
        target = EditTarget(name=input.name)
    answer = await _edit_context_for_target(lookup, target, pending=pending)
    if (
        compact
        and len(answer.definitions) == 1
        and not answer.ambiguous
        and not answer.edit_targets
    ):
        from server.code.app.symbol.edit_budget import pin_source

        # The file revision is an index read. It must precede the shipment check.
        org, ns = resolve_code_identity(input.org, input.namespace)
        await pin_source(answer, CodeRepo(), org, ns)
        await attach_current_lessons(
            input,
            org,
            ns,
            answer.definitions[0],
            answer.edit_budget.get("indexed_commit", ""),
            started=started,
        )
    return answer


async def _edit_context_for_target(
    input: CodeEditContextInput,
    target: EditTarget,
    *,
    in_batch: bool = False,
    pending: dict[str, Any] | None = None,
    related_test_names: tuple[str, ...] = (),
) -> CodeSymbolOutput:
    if not target.name:
        return CodeSymbolOutput(
            definitions=[], ambiguous=len(target.candidates) > 1, candidates=target.candidates
        )
    out = await handle_code_symbol(
        CodeSymbolInput(
            **input.model_dump(
                exclude={
                    "name",
                    "clues",
                    "names",
                    "include_related_source",
                    "source_mode",
                    "at_commit",
                    "token_budget",
                }
            ),
            name=target.name,
            include_history=False,
            lead=False,
            test_examples_only=True,
            example_context_lines=EDIT_TEST_CONTEXT_LINES,
        ),
        op_name="code.edit_context",
        expected_commit=target.revision,
        matched_rows=target.rows,
        matched_members=target.grouped,
        match_witnesses=target.matches,
        related_test_names=related_test_names,
        standalone_edit=not in_batch,
        pending=pending,
        include_related_source=input.include_related_source,
    )
    if (
        (input.token_budget or input.source_mode == "local_read")
        and not in_batch
        and len(out.definitions) == 1
    ):
        for match in target.matches:
            if _matches_source(out.definitions[0], [match]):
                out.edit_budget["match_line"] = match["line"]
                break
    if target.picked_by:
        out.picked_by, out.candidates = target.picked_by, target.candidates
    if target.revision is not None:
        if not out.definitions:
            out.candidates = target.candidates
            out.ambiguous = len(target.candidates) > 1
        else:
            scope = "file" if input.name else "repository"
            basis = "argument" if target.recovered_argument else "clues"
            out.resolved_by = f"{scope}_{basis}"
            out.candidates = [
                candidate
                for candidate in target.candidates
                if not any(
                    unit.path == candidate["path"]
                    and unit.start_line <= candidate["start_line"] <= unit.end_line
                    for unit in out.definitions
                )
            ]
    return out


def _edit_batch_names(names: list[str]) -> tuple[str, ...]:
    """Give every spelling in the batch the same ranking context."""
    if len(names) < 2:
        return ()
    return tuple(
        local[1] if (local := _parse_file_symbol(name)) else name
        for name in names
        if not _parse_location(name)
    )


def _batch_near_paths(resolved: dict[str, list[dict[str, Any]]], spelled: set[str]) -> list[str]:
    """The files that place a named batch: those of the definitions a name resolved to,
    when the name spells a path or has one definition. A bare name several files define
    names no file, and neither does a spelled path that holds no definition of its name."""
    return [
        str(row["path"])
        for name, rows in resolved.items()
        if name in spelled or _uses_brief.single_declaration(rows)
        for row in rows
    ]


# a `path:line` in no definition: its file's rows and its line, for `line_candidates`
_OutsideLine = tuple[list[dict[str, Any]], int]


async def _named_edit_targets(
    input: CodeEditContextInput, names: list[str]
) -> tuple[dict[str, EditTarget], dict[str, _OutsideLine]]:
    """Every name of a batch resolved once, before any body is read, and for each
    `path:line` in no definition its file's rows and line, which give its candidates. A
    bare name several files define keeps the one definition that shares a file or a
    directory with the batch's other names, and the rest are its candidates: an agent that
    meant another asks for it by `path:line`."""
    from server.code.app.symbol.edit_target import EditTarget
    from server.code.app.symbol_context import placed_definition

    org, ns = resolve_code_identity(input.org, input.namespace)
    repo = CodeRepo()
    # The changed lines of one hunk share a file: each file's rows are read once.
    lines = {name: loc for name in names if (loc := _parse_location(name))}
    named = [name for name in names if name not in lines]
    with code_span("edit_context.resolve", seeds=len(names)):
        at_lines, found = await asyncio.gather(
            symbols_at_locations(repo, org, ns, list(lines.values())),
            asyncio.gather(
                *(_resolve_symbols(repo, org, ns, symbol_id="", name=name) for name in named)
            ),
        )
    named_rows = dict(zip(named, found, strict=True))
    resolved = {
        name: at_lines[lines[name]].rows if name in lines else named_rows[name] for name in names
    }
    # `path:line` and `path:symbol` name their file; every other name is bare.
    spelled = {name for name in names if name in lines or _parse_file_symbol(name)}
    near = _batch_near_paths(resolved, spelled)
    outside = {
        name: (at_lines[loc].file_rows, loc[1])
        for name, loc in lines.items()
        if not at_lines[loc].rows
    }
    targets: dict[str, EditTarget] = {}
    for name, rows in resolved.items():
        target = targets[name] = EditTarget(name=name, rows=rows)
        if name in spelled:
            continue
        target.rows, others, target.picked_by = placed_definition(rows, near)
        target.candidates = [
            {
                "path": str(row["path"]),
                "qualified_name": str(row["qualified_name"]),
                "start_line": int(row.get("start_line") or 0),
            }
            for row in others[:MAX_DEFINITIONS]
        ]
    return targets, outside


async def _batched_edit_context(
    input: CodeEditContextInput,
    *,
    located: EditTarget | None = None,
    started: float | None = None,
    diff_reads: int | None = None,
) -> CodeSymbolOutput:
    """The answer for a batch of names (`_read_batch`)."""
    out, _ = await _read_batch(input, located=located, started=started, diff_reads=diff_reads)
    return out


async def _read_batch(
    input: CodeEditContextInput,
    *,
    located: EditTarget | None = None,
    started: float | None = None,
    diff_reads: int | None = None,
    runs_of: Counter[str] | None = None,
    pending: dict[str, Any] | None = None,
) -> tuple[CodeSymbolOutput, dict[str, str]]:
    """The answer for a batch of names, each resolved once before any read, and each name
    mapped to the first name that shares its read (`_shared_read_key`). `diff_reads` is
    None for a caller's batch, which reads every name. A diff's batch sets it to the
    bound, and only the names `_cut_to_reads` keeps are read. With `token_budget`, only
    the names read that `_cut_to_budget` fits are answered. The rest get no target and
    are listed in `names_not_read`. `runs_of` counts the diff's runs behind each name,
    one where it is not set."""
    from server.code.app.enrich import deduplicate_indirect_caller_sources
    from server.code.app.symbol.edit_reads import batch_read_sources
    from server.code.domain.units import estimate_json_tokens, estimate_unit_tokens

    if started is None:
        started = time.monotonic()
        start_stage_wall()
    declarations = {target.name: target for target in located.declarations} if located else {}
    requested = list(declarations) if declarations else input.names
    names = list(dict.fromkeys(requested))
    outside: dict[str, _OutsideLine] = {}
    if declarations:
        lookups = declarations
    else:
        lookups, outside = await _named_edit_targets(input, names)
    keys = {name: _shared_read_key(lookups[name]) for name in names}
    read: list[str] = names
    unread: list[str] = []
    outside_left = 0
    if diff_reads is not None:
        read, unread, outside_left = _cut_to_reads(names, keys, outside, diff_reads, runs_of)
    near = {
        name: CodeSymbolOutput(definitions=[], candidates=line_candidates(*outside[name]))
        for name in read
        if name in outside
    }
    rest = [name for name in read if name not in near]
    by_name = near | await _read_edit_targets(input, rest, lookups, keys)
    if input.token_budget:
        read, unread, by_name = _cut_to_budget(
            names,
            keys,
            read,
            unread,
            by_name,
            input.token_budget,
            numbered=input.source_mode == "numbered",
        )
    definitions, targets = _placed_definitions(requested, by_name)
    deduplicate_indirect_caller_sources(definitions)
    org, ns = resolve_code_identity(input.org, input.namespace)
    await attach_verified_caller_lessons(input, org, ns, definitions, started=started)
    if located:
        shape = "declaration_batch"
    elif len(names) > EDIT_CONTEXT_MAX_NAMES:  # only a diff's batch, priced for its reads
        shape = "diff_batch"
    else:
        shape = "named_batch"
    note_budget_shape(shape)
    candidates = located.candidates if located else []
    read_sources = (
        await batch_read_sources(org, ns, definitions, targets)
        if input.include_related_source
        else []
    )
    if input.source_mode == "numbered":
        definitions = await numbered_bundle(
            CodeRepo(), org, ns, definitions, capped_batch=bool(input.token_budget)
        )
        read_sources = numbered_sources(read_sources)
    tokens = (
        sum(estimate_unit_tokens(unit) for unit in definitions)
        + estimate_json_tokens([target.model_dump() for target in targets])
        + estimate_json_tokens(candidates)
        + estimate_json_tokens([source.model_dump() for source in read_sources])
    )
    # only a diff's batch, or one with a token_budget, answers fewer names than it holds
    cut = (
        {"read_n": len(read), "unread_n": len(unread) + outside_left}
        if diff_reads is not None or input.token_budget
        else {}
    )
    route = f"edit_context_{shape}"
    trace_id = _symbol_trace(
        input,
        org,
        ns,
        route,
        definitions,
        tokens,
        started,
        op_name="code.edit_context",
        query="\n".join(input.clues if located else read),
        pending=pending,
        args={
            "names_n": len(names),
            "shape": shape,
            "placed_n": sum(bool(target.picked_by) for target in targets),
            **({"source_mode": input.source_mode} if input.source_mode == "numbered" else {}),
            **cut,
        },
    )
    set_code_span_attributes(
        route=route,
        results=len(definitions),
        tokens_returned=tokens,
        abstain=not definitions,
        consumer=input.consumer,
    )
    out = CodeSymbolOutput(
        definitions=definitions,
        edit_targets=targets,
        read_sources=read_sources or None,
        ambiguous=located is not None,
        candidates=candidates,
        names_not_read=unread,
        names_not_listed=outside_left,
        tokens_returned=tokens,
        trace_run_id=trace_id,
    )
    first_by_key: dict[str, str] = {}
    read_of = {name: first_by_key.setdefault(keys[name], name) for name in names}
    return out, read_of


def _placed_definitions(
    requested: list[str], by_name: dict[str, CodeSymbolOutput]
) -> tuple[list[CodeUnit], list[CodeEditContextTarget]]:
    """A batch's definitions, each once, and an `edit_targets` entry for each answered
    name pointing at its definitions."""
    definitions: list[CodeUnit] = []
    positions: dict[str, int] = {}
    targets: list[CodeEditContextTarget] = []
    for name in requested:
        if name not in by_name:
            continue
        result = by_name[name]
        indices: list[int] = []
        for unit in result.definitions:
            index = positions.setdefault(_unit_key(unit), len(definitions))
            if index == len(definitions):
                definitions.append(unit)
            else:
                definitions[index] = _merge_edit_unit(definitions[index], unit)
            indices.append(index)
        targets.append(_edit_target_entry(name, result, indices))
    return definitions, targets


def _merge_edit_unit(first: CodeUnit, later: CodeUnit) -> CodeUnit:
    """Previewing a later read must not change what an earlier budget can return."""
    from server.code.app.enrich import merge_indirect_caller_sources

    if first is later:
        return first
    merged = first.model_copy(update={"examples": [example.copy() for example in first.examples]})
    merge_indirect_caller_sources(merged, later)
    merge_calls(merged, later)
    # Test links describe one gate result. Keep its rows and state together.
    if not (first.test_link_state or first.tests) and (later.test_link_state or later.tests):
        merged.tests = later.tests
        merged.test_link_state = later.test_link_state
    return merged


def _unit_key(unit: CodeUnit) -> str:
    """What makes two reads' units one definition of a batch's answer. Optional enrichment
    and calls can complete for one spelling of the same definition: the key leaves them
    out and the merge keeps either's."""
    return unit.model_dump_json(
        exclude={
            "examples": {"__all__": {"via": {"context"}}},
            "callers": True,
            "callees": True,
            "callees_truncated": True,
            "tests": True,
            "test_link_state": True,
        }
    )


def _edit_target_entry(
    name: str, result: CodeSymbolOutput, indices: list[int]
) -> CodeEditContextTarget:
    """A batch name's entry in `edit_targets`, from its read and the indices of the
    definitions it returned."""
    status: Literal["resolved", "ambiguous", "dependency", "not_found"]
    if result.resolved_by == "dependency":
        status = "dependency"
    elif result.ambiguous:
        status = "ambiguous"
    else:
        status = "resolved" if indices else "not_found"
    return CodeEditContextTarget(
        name=name,
        status=status,
        definition_indices=indices,
        candidates=result.candidates,
        resolved_by=result.resolved_by,
        presence=result.presence,
        hierarchy=result.hierarchy,
        documented_in=result.documented_in,
        trace_run_id=result.trace_run_id,
        picked_by=result.picked_by,
        registrations=result.registrations,
        registrations_more=result.registrations_more,
    )


def _cut_to_reads(
    names: list[str],
    keys: dict[str, str],
    outside: dict[str, _OutsideLine],
    limit: int,
    runs_of: Counter[str] | None,
) -> tuple[list[str], list[str], int]:
    """The names answered, the names left unread in diff order, and how many runs in no
    definition (`outside`) are left, each name counting its `runs_of`. Names with one read
    key (`_shared_read_key`) share a read, and only the first of them is kept. The first
    `limit` reads are answered and the rest are unread. A run in no definition takes no
    read, and sent back it would answer as here: the first `limit` of them are answered
    and the rest are only counted."""
    reads: set[str] = set()
    outside_seen = 0
    outside_left = 0
    read: list[str] = []
    unread: list[str] = []
    for name in names:
        if name in outside:
            outside_seen += 1
            if outside_seen <= limit:
                read.append(name)
            else:
                outside_left += runs_of[name] if runs_of else 1
        elif keys[name] not in reads:
            reads.add(keys[name])
            if len(reads) <= limit:
                read.append(name)
            else:
                unread.append(name)
    return read, unread, outside_left


def _cut_to_budget(
    names: list[str],
    keys: dict[str, str],
    read: list[str],
    unread: list[str],
    by_name: dict[str, CodeSymbolOutput],
    token_budget: int,
    *,
    numbered: bool = False,
) -> tuple[list[str], list[str], dict[str, CodeSymbolOutput]]:
    """The `read` names whose definitions and candidates fit in `token_budget`, each
    definition counted once. The first name is always kept, and so is a later name that
    shares a kept name's read (`_shared_read_key`) and has no candidates. Returns the names
    kept, `unread` with the cut names in `names` order, and the kept names' reads."""
    from server.code.domain.units import estimate_json_tokens, estimate_unit_tokens

    def cost(unit: CodeUnit) -> int:
        return estimate_unit_tokens(numbered_unit(unit) if numbered else unit)

    seen: dict[str, CodeUnit] = {}
    tokens = 0
    fits = len(read)
    for index, name in enumerate(read):
        result = by_name[name]
        for unit in result.definitions:
            key = _unit_key(unit)
            prior = seen.get(key)
            if prior is unit:
                continue
            if prior is not None:
                unit = _merge_edit_unit(prior, unit)
                tokens -= cost(prior)
            seen[key] = unit
            tokens += cost(unit)
        tokens += estimate_json_tokens(result.candidates)
        if tokens > token_budget:
            fits = max(index, 1)
            break
    kept_keys = {keys[name] for name in read[:fits]}
    # each name's target repeats its read's candidates, so only a name without any is free
    kept = read[:fits] + [
        name for name in read[fits:] if keys[name] in kept_keys and not by_name[name].candidates
    ]
    left = set(read) - set(kept) | set(unread)
    return kept, [name for name in names if name in left], {name: by_name[name] for name in kept}


async def _read_edit_targets(
    input: CodeEditContextInput,
    names: list[str],
    lookups: dict[str, EditTarget],
    keys: dict[str, str],
) -> dict[str, CodeSymbolOutput]:
    """Each name's read, at most eight at a time; names with one read key
    (`_shared_read_key`) read their definitions once. A failed read cancels the others
    (their shared example reads are shielded) and fails the batch."""
    from server.code.app.enrich import share_edit_example_reads

    related = _edit_batch_names(input.names)  # once: a diff's batch holds thousands of runs

    async def read_target(name: str) -> CodeSymbolOutput:
        with code_span("edit_context.target"):
            return await _edit_context_for_target(
                input, lookups[name], in_batch=True, related_test_names=related
            )

    first: dict[str, str] = {}
    for name in names:
        first.setdefault(keys[name], name)
    readers = list(first.values())
    with code_span("edit_context.batch", seeds=len(readers)):
        failed: Exception | None = None
        async with share_edit_example_reads():
            # Raised inside the example-read group, the error would come out wrapped in an
            # ExceptionGroup, and in place of a cancel that lands while the group's reads stop.
            try:
                results = await gather_edit_reads(readers, read_target)
            except Exception as e:  # noqa: BLE001 — raised once the example-read group has closed
                failed = e
        if failed is not None:
            raise failed
    read = dict(zip(readers, results, strict=True))
    return {name: read[first[keys[name]]] for name in names}


def _shared_read_key(target: EditTarget) -> str:
    """What a target's read depends on besides the batch: every field of the target but
    its name, and whether the name is a `path:line`. A name that resolved nothing keeps
    its own read, since its candidates come from the name."""
    if not target.rows:
        return f"name:{target.name}"
    rest = dataclasses.replace(target, name="")
    return repr((_parse_location(target.name) is not None, rest))


def _matches_source(unit: Any, matches: list[dict[str, Any]]) -> bool:
    """A resolved span must contain a literal match at its original source line."""
    lines = unit.body.split("\n")
    return any(
        match["path"] == unit.path
        and 0 <= (offset := match["line"] - unit.start_line) < len(lines)
        and lines[offset].strip()[:GREP_MATCH_TEXT_CHARS] == match["text"]
        for match in matches
    )


async def _unresolved_symbol(
    repo: CodeRepo, org: str, ns: str, input: CodeSymbolInput, sent: SentLookup | None
) -> CodeSymbolOutput:
    with code_span("symbol.resolve", route="symbol_fuzzy") as sp:
        near = await near_misses(repo, org, ns, input.name, fallback=input.symbol_id)
        near = sent.candidates(near) if sent is not None else near
        span_attrs(sp, results=len(near))
    dep_rows, dep_summary = await _dependency_presence(input, org, ns)
    set_code_span_attributes(
        route="symbol_fuzzy" + ("+dependency" if dep_rows else ""),
        results=0,
        abstain=True,
        retrieval_risk="abstain",
        consumer=input.consumer,
    )
    return CodeSymbolOutput(
        definitions=[],
        ambiguous=False,
        candidates=near,
        presence=dep_rows,
        summary=dep_summary,
        resolved_by="dependency" if dep_summary.get("present") else "",
        **_overlay_fields(sent),
    )


def _overlay_fields(
    sent: SentLookup | None, callers: Any = None, *, led: bool = False
) -> dict[str, Any]:
    """The answer's overlay fields: what the edits changed among its definitions, then among
    the `callers` its `lead` block read, and the files either did not use. A block that leads
    with a definition (`led`) and did not read them leaves the changes unknown."""
    if sent is None:
        return {}
    if callers is None:
        return sent.tree.disclosure(sent.changes, known=sent.known and not led)
    changes = [*sent.changes, *(OverlayChange(**dict(c)) for c in callers.overlay_changes)]
    fields = sent.tree.disclosure(changes, known=sent.known and callers.overlay_changes_known)
    fields["overlay_changes_more"] += callers.overlay_changes_more
    # a file whose definitions were read, but not its calls
    more = (u for u in callers.overlay_unused if u.path not in sent.tree.unused)
    fields["overlay_unused"] += more
    return fields


async def _rank_symbol_rows(
    repo: CodeRepo, org: str, ns: str, input: CodeSymbolInput, rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], str]:
    if not (input.near_paths or input.pr_number):
        return rows, ""

    from server.code.app import symbol_context as code_symbol_context

    if _uses_brief.single_declaration(rows):
        return rows, code_symbol_context.NONE
    with code_span("symbol.context", results=len(rows)):
        return await code_symbol_context.rank_by_context(
            repo,
            org,
            ns,
            rows,
            near_paths=input.near_paths,
            pr_number=input.pr_number,
        )


async def _rank_by_fan_in(
    repo: CodeRepo,
    org: str,
    ns: str,
    units: list[CodeUnit],
    input: CodeSymbolInput,
    stats: dict[str, dict[str, Any]] | None,
) -> list[CodeUnit]:
    from server.code.app import fan_in as code_fan_in

    if not units or (
        not input.include_relationships and not input.min_fan_in and input.sort_by != "fan_in"
    ):
        return units
    with code_span("symbol.fan_in") as sp:
        span_attrs(sp, results=await code_fan_in.annotate_units(repo, org, ns, units, stats=stats))
    if input.min_fan_in:
        units = [unit for unit in units if unit.fan_in >= input.min_fan_in]
    return code_fan_in.order_by_fan_in(units) if input.sort_by == "fan_in" else units


def _unverified_clues(
    input: CodeSymbolInput, org: str, ns: str, started: float, op_name: str
) -> CodeSymbolOutput:
    """The answer when a matched definition's source does not hold a literal match at its
    line (`_matches_source`): no definition, traced and counted as an abstention."""
    route = "file_clues_unverified"
    trace_id = _symbol_trace(input, org, ns, route, [], 0, started, op_name=op_name)
    set_code_span_attributes(
        route=route,
        results=0,
        abstain=True,
        retrieval_risk="abstain",
        consumer=input.consumer,
    )
    return CodeSymbolOutput(definitions=[], trace_run_id=trace_id)


async def _definition_rows(
    repo: CodeRepo, org: str, ns: str, input: CodeSymbolInput
) -> tuple[list[dict[str, Any]], SentLookup | None]:
    """The definitions the input names, and the lookup that found them when the request sent
    edited files."""
    tree = await sent_tree(org, ns)
    if tree is None:
        rows = await _resolve_symbols(repo, org, ns, symbol_id=input.symbol_id, name=input.name)
        return rows, None
    sent = await sent_lookup(repo, org, ns, tree, symbol_id=input.symbol_id, name=input.name)
    return sent.rows, sent


@reads_post_image
async def handle_code_symbol(
    input: CodeSymbolInput,
    *,
    op_name: str = "code.symbol",
    expected_commit: str | None = None,
    matched_rows: list[dict[str, Any]] | None = None,
    matched_members: bool = False,
    match_witnesses: list[dict[str, Any]] | None = None,
    related_test_names: tuple[str, ...] = (),
    standalone_edit: bool = False,
    pending: dict[str, Any] | None = None,
    include_related_source: bool = True,
) -> CodeSymbolOutput:
    require_code_intel()
    if input.repo_group.strip() and not input.presence:
        raise ValidationError(
            "code.symbol: repo_group works with presence: true (which repositories define "
            "it); for the definition, call code.symbol with namespace set to one member"
        )
    # Presence on several namespaces or a repository group's members: one verdict per
    # namespace, no bodies. Unset: the plain single-namespace lookup below.
    if input.presence:
        from server.code.app import presence as code_presence

        return await code_presence.symbol_presence(input, handle_code_symbol)
    started = time.monotonic()
    start_stage_wall()
    org, ns = resolve_code_identity(input.org, input.namespace)
    repo = CodeRepo()
    await shipments.begin(repo, org, [ns])  # a shipped entry's state, before any index read

    with code_span("symbol.resolve") as sp:
        rows, sent = matched_rows, None
        if rows is None:
            rows, sent = await _definition_rows(repo, org, ns, input)
        span_attrs(sp, results=len(rows), tier=tier_of(rows))
    if not rows:
        return await _unresolved_symbol(repo, org, ns, input, sent)

    rows, picked_by = await _rank_symbol_rows(repo, org, ns, input, rows)

    # Start independent reads before the bodies. Only the lead can refuse `at_commit`.
    head = rows if matched_members else rows[:MAX_DEFINITIONS]
    legs = _SymbolLegs(
        repo,
        org,
        ns,
        input,
        rows,
        for_edit=op_name == "code.edit_context",
        matched_members=matched_members,
        related_test_names=related_test_names,
        started=started,
        sent=sent,
    )
    try:
        with code_span("symbol.bodies", results=len(head)):
            bodies = await _symbol_bodies(
                repo, org, ns, input, head, expected_commit=expected_commit, sent=sent
            )
        units = [_unit_with_body(r, b) for r, b in zip(head, bodies, strict=True)]
        if match_witnesses and not all(_matches_source(u, match_witnesses) for u in units):
            legs.cancel()
            return _unverified_clues(input, org, ns, started, op_name)

        # Fan-in only needs the ids, so its read can overlap the chunk hashes.
        brief: dict[str, Any] = {}
        brief_stats: dict[str, dict[str, Any]] | None = None
        if legs.brief is not None:
            brief, brief_stats = await legs.brief
        units = await _rank_by_fan_in(repo, org, ns, units, input, brief_stats)
        hashes = await legs.hashes
        for unit in units:
            if unit.tier != OVERLAY_TIER:  # an edit can share an indexed body's id
                unit.body_hash = hashes.get(unit.unit_id, "")
        legs.drop_lead_unless_served(head, units)
        _apply_enrichment(units, await legs.enrich)  # PRs, examples, lessons
        documented_in = await legs.documented_in if legs.documented_in is not None else []
        hierarchy = await legs.hierarchy if legs.hierarchy is not None else {}
        registered = await legs.registered()
        # the neighbours block on the definitions themselves
        block, block_tokens = await legs.block
        lead_rows, lead_ran, lead_callers = await legs.lead_block()
        uses_leg = legs.uses
        uses_read = await uses_leg if uses_leg is not None else (None, False, "")
        calls: dict[str, Any] = await legs.calls if legs.calls is not None else {}
    except BaseException:
        legs.cancel()
        raise

    if standalone_edit:
        await attach_verified_caller_lessons(input, org, ns, units, started=started)

    from server.code.domain.units import estimate_json_tokens, remaining_token_budget

    # the uses brief is budgeted first, the definitions in what it leaves and the lead
    # block in what both leave
    uses_tokens = estimate_json_tokens(brief) if brief else 0
    brief_omitted = bool(input.token_budget and uses_tokens > input.token_budget)
    if brief_omitted:
        brief, uses_tokens = {}, 0
    if input.source_mode == "numbered":
        units = await numbered_bundle(repo, org, ns, units)
    with code_span("symbol.budget"):
        budgeted, tokens, lessons_left_out = _budget_definitions(
            units, remaining_token_budget(input.token_budget, uses_tokens)
        )
    lead, lead_tokens = code_lead.fit(lead_rows, budgeted, input.token_budget, uses_tokens + tokens)
    tokens += uses_tokens + lead_tokens + _attach_calls(budgeted, calls)
    registered = _of_first(registered, head, budgeted)
    ambiguous = not matched_members and len(_alternatives(input, budgeted)) > 1
    read_sources = (
        await read_sources_for_definitions(org, ns, budgeted, set(range(len(budgeted))))
        if standalone_edit and include_related_source and not ambiguous
        else []
    )
    models = [m.model_dump() for m in (*registered.facts, *read_sources)]
    tokens += block_tokens + _tokens_of(documented_in, hierarchy, models)
    # `uses` stays off the wire unless a read answered: an empty list says it found none
    uses: list[dict[str, Any]] | dict[str, Any] | None
    uses, uses_truncated, uses_skipped = uses_read
    uses_truncated |= brief_omitted
    if uses is not None:
        tokens += estimate_json_tokens(uses)
    elif brief:
        uses = brief
    elif legs.brief_declined:
        uses_skipped = "several_definitions"
    route = _symbol_route(input, brief, matched_members)
    shape = legs.shape if lead_ran else _served_shape(input, brief)
    note_budget_shape(shape)
    trace_run_id = _symbol_trace(
        input,
        org,
        ns,
        route,
        budgeted,
        tokens,
        started,
        op_name=op_name,
        pending=pending,
        args=answer_args(
            input,
            "pr_number",
            "uses_brief",
            "uses",
            "at_commit",
            test_examples_only=(
                True if input.include_examples and input.test_examples_only else None
            ),
            example_context_lines=(
                (input.example_context_lines or None) if input.include_examples else None
            ),
            near_paths_n=len(input.near_paths) or None,
            source_mode=input.source_mode if input.source_mode == "numbered" else None,
            picked_by=picked_by or None,
            shape=shape or None,
            lead=False if not input.lead else None,
            include_relationships=False if not input.include_relationships else None,
            lead_unread=code_lead.unread_of(lead_rows) or None,
        ),
    )
    set_code_span_attributes(
        route=route,
        tier=tier_of(budgeted),
        results=len(budgeted),
        tokens_returned=tokens,
        ambiguous=ambiguous,
        abstain=not budgeted,
        retrieval_risk="low" if budgeted else "abstain",
        consumer=input.consumer,
        lead_unread=code_lead.unread_of(lead_rows) or None,
    )
    return CodeSymbolOutput(
        lead=lead,
        definitions=budgeted,
        read_sources=read_sources or None,
        lessons_left_out=lessons_left_out,
        ambiguous=ambiguous,
        candidates=[],
        tokens_returned=tokens,
        trace_run_id=trace_run_id,
        uses=uses,
        uses_truncated=uses_truncated,
        uses_skipped=uses_skipped,
        uses_tokens=uses_tokens,
        picked_by=picked_by,
        resolved_by=resolved_by_of(rows),
        hierarchy=hierarchy,
        registrations=list(registered.facts),
        registrations_more=registered.more,
        documented_in=documented_in,
        neighbours=block,
        anchors=len(block),
        neighbour_tokens=block_tokens,
        **_overlay_fields(sent, lead_callers, led=legs.leads),
    )


def _call_shape(input: CodeSymbolInput, *, brief_started: bool) -> str:
    """The shape a lookup is priced by: it bounds the lead legs' wall, prices the request's
    budget and is written on the trace row, so each shape's p99 is measurable. A ranked
    lookup and one that reads the compact uses block keep their own budgets, which cover
    the lead legs they run; any other prices the `lead` shape when its legs ran. A request
    that sent edited files has the shape of their parse, which it is priced by in the end."""
    if has_working():
        return WORKING_SHAPE
    if input.near_paths or input.pr_number:
        return "ranked"
    return "uses_brief" if brief_started else code_lead.LEAD_SHAPE


def _served_shape(input: CodeSymbolInput, brief: dict[str, Any]) -> str:
    """The shape of a lookup whose lead legs did not run (`lead: false`, no time left,
    their definition filtered out, or every leg refused, denied or unresolved at once),
    priced as without the block: a ranked lookup `ranked`, one that serves the uses brief
    `uses_brief`, any other the op's base budget. A brief withheld by `token_budget` or
    empty prices nothing. Edited files keep the shape of their parse."""
    if has_working():
        return WORKING_SHAPE
    if input.near_paths or input.pr_number:
        return "ranked"
    return "uses_brief" if brief else ""


def _symbol_route(input: CodeSymbolInput, brief: dict[str, Any], members: bool) -> str:
    if members:
        return "edit_context_members"
    if input.uses:
        return "symbol_exact+uses"
    return "symbol_exact+uses_brief" if brief else "symbol_exact"


def _symbol_trace(
    input: Any,
    org: str,
    ns: str,
    route: str,
    budgeted: list[Any],
    tokens: int,
    started: float,
    *,
    op_name: str = "code.symbol",
    args: dict[str, Any] | None = None,
    query: str | None = None,
    pending: dict[str, Any] | None = None,
) -> str:
    """The code.symbol trace row; returns its run id. `args` are the knobs that shaped the
    answer (pr_number, near_paths_n, uses_brief, picked_by, shape); the bare lookup writes
    none."""

    trace_run_id = new_trace_run_id()
    emit = schedule_code_trace if pending is None else pending.update
    emit(
        org=org,
        ns=ns,
        op=op_name,
        query=query if query is not None else input.name or input.symbol_id,
        route=route,
        args=args or None,
        returned_ids=[u.unit_id for u in budgeted],
        returned_paths=[u.path for u in budgeted],
        returned_scores=[1.0] * len(budgeted),
        top_k=len(budgeted),
        tokens_returned=tokens,
        abstain=not budgeted,
        retrieval_risk="low" if budgeted else "abstain",
        embedding_model="",
        started_monotonic=started,
        trace_run_id=trace_run_id,
        stage_ms=current_stage_ms(),
        consumer=input.consumer,
        agent=input.agent,
        user_id=input.user_id,
    )
    return trace_run_id
