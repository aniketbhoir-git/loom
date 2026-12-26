"""code.review_brief's reading order: the served symbol rows as steps in call order, then
the PR's test files, the first step on each file with the decisions the rationale's read
found there and the evidence of the conventions the PR breaks or bends there.

Nothing is stored. Beside the rationale's memory read, `reading_inputs` reads the rows'
definitions, the calls among them and one `code.conventions` call; once the token budget
has served the rows, `add_steps` orders them over those reads."""

from __future__ import annotations

import asyncio
import bisect
import functools
import logging
from collections import Counter
from typing import TYPE_CHECKING, Any, NamedTuple

from server.auth.context import org_quota_key
from server.code.api.models_common import DECISION_LINE_CHARS, CodeDecisionRef
from server.code.api.models_conventions import CONVENTIONS_FILES_MAX
from server.code.app.index import pr_overlay as po
from server.code.app.index import review_brief as rb
from server.code.app.index import review_brief_build
from server.code.app.spans import code_span, span_attrs
from server.code.domain.reading_order import Node, reading_order
from server.core.background import detached_task, register_deferred_task
from server.core.ch import set_query_tag, set_quota_key
from server.core.ttl_cache import TtlCache
from server.observability import degradations, roots
from server.settings import settings

if TYPE_CHECKING:
    from server.code.app.review_brief import RationaleRead
    from server.code.store.index import CodeRepo

logger = logging.getLogger(__name__)

# A call past the cut runs on, and its answer serves the next read (`_CONVENTIONS`).
# not a setting: the `reading` budget shape is the base budget plus this cut
_CONVENTIONS_WAIT_S = 1.5
# How long a call's answer serves the reads after it.
# not a setting: it bounds how stale a process-local answer gets between index passes
_CONVENTIONS_TTL_S = 600.0
# The same for an answer with a rule that answered `unknown`: the PR ledger, the mirror or
# the coverage control can decide that rule without a new index.
# not a setting: it bounds how stale a process-local answer gets between index passes
_CONVENTIONS_UNDECIDED_TTL_S = 60.0
# The conventions calls running at once, those past every read's cut included. A call runs
# git diffs and the PR ledger, census and coverage reads outside any request's admission;
# at the cap, a read that would start another serves its steps without conventions
# (`conventions_busy`).
# not a setting: a bound on the work reads leave running, not a throughput to tune
_CONVENTIONS_CALLS_MAX = 8
# The caller and callee pairs read among a brief's touched definitions.
# not a setting: past it, a callee reads as an entry point (`edges_cut`)
_EDGE_ROWS = 2000
# The decisions and conventions a step carries.
_STEP_REFS = 3


class ReadingInputs(NamedTuple):
    """What the reading order reads beside the stored brief: the calls among its touched
    definitions, their last lines, the conventions the PR breaks or bends by path, and
    what was not read (`reading_causes`)."""

    edges: set[tuple[Node, Node]]
    ends: dict[Node, int]
    conventions: dict[str, list[dict[str, Any]]]
    causes: list[str]


def _node(row: dict[str, Any]) -> Node:
    return Node(str(row["path"]), int(row.get("start_line") or 0), str(row["qualified_name"]))


async def reading_inputs(
    repo: CodeRepo,
    org: str,
    ns: str,
    payload: dict[str, Any],
    *,
    pr_number: int,
    is_open: bool,
) -> ReadingInputs:
    """The call graph among the stored symbol rows and the PR's conventions, read side by
    side; each read that fails or is cut is a cause, and the steps serve without it."""
    rows = ((payload.get("sections") or {}).get("symbols") or {}).get("rows") or []
    with code_span("review_brief.reading") as sp:
        (edges, ends, graph_causes), (conventions, conventions_causes) = await asyncio.gather(
            _call_graph(repo, org, ns, rows),
            _conventions(org, ns, payload, pr_number=pr_number, is_open=is_open),
        )
        span_attrs(sp, results=len(edges))
    return ReadingInputs(edges, ends, conventions, [*graph_causes, *conventions_causes])


async def _call_graph(
    repo: CodeRepo, org: str, ns: str, rows: list[dict[str, Any]]
) -> tuple[set[tuple[Node, Node]], dict[Node, int], list[str]]:
    """(the `(caller, callee)` calls among `rows`, each row's last line where its
    definition is known, causes): the rows' definitions from one read of their files'
    functions, then one read of the calls among their ids. A function an open PR adds is
    not in the indexed head, so it has no id, and the calls the PR adds are not edges."""
    from server.code.store.index.edges import EDGE_READ_IDS_MAX
    from server.code.store.index.symbols import FUNCTION_KINDS

    indexed = [r for r in rows if r.get("via") != "added"]
    paths = list(dict.fromkeys(str(r["path"]) for r in indexed))
    if not paths:
        return set(), {}, []
    try:
        fn_rows = await repo.functions_for_paths(
            org, ns, paths, kinds=FUNCTION_KINDS, per_statement=len(paths)
        )
    except Exception as e:  # noqa: BLE001 — the steps serve in file order
        degradations.partial("code_index", "reading_ids_unread", e)
        logger.info("code.review_brief: reading order's definitions unread: %s", e)
        return set(), {}, ["ids_unread"]
    nodes_of: dict[str, list[Node]] = {}
    ends: dict[Node, int] = {}
    for r, (ids, end) in zip(
        indexed, review_brief_build.definition_ids(indexed, fn_rows), strict=True
    ):
        node = _node(r)
        if end:
            ends[node] = end
        for sid in ids:
            nodes_of.setdefault(sid, []).append(node)
    cut = len(nodes_of) > EDGE_READ_IDS_MAX
    try:
        # one pair past the cap tells a full read from a cut one
        pairs = await repo.call_edges_among(org, ns, list(nodes_of), limit=_EDGE_ROWS + 1)
    except Exception as e:  # noqa: BLE001 — the steps serve in file order
        degradations.partial("code_index", "reading_edges_unread", e)
        logger.info("code.review_brief: reading order's calls unread: %s", e)
        return set(), ends, ["edges_unread"]
    if len(pairs) > _EDGE_ROWS:
        pairs, cut = pairs[:_EDGE_ROWS], True
    edges = {
        (caller, callee)
        for p in pairs
        for caller in nodes_of.get(str(p["from_symbol_id"]), ())
        for callee in nodes_of.get(str(p["to_symbol_id"]), ())
        if caller != callee
    }
    return edges, ends, ["edges_cut"] if cut else []


class _Conventions(NamedTuple):
    """One `code.conventions` answer as the steps read it: the evidence rows that show where
    the PR breaks or bends a convention, as `{rule, verdict, line}` by the PR's file they
    show it on or the prefix a lead names, and how many rules answered `unknown`."""

    by_path: dict[str, list[dict[str, Any]]]
    unknown: int


# (org, ns, the PR's source, the brief's indexed commit)
_ConventionsKey = tuple[str, str, str, str]
# An answer whose call noted nothing: the next read of the brief in call order serves it
# without the call. A noted answer is not kept, so each read asks again.
_CONVENTIONS: TtlCache[_ConventionsKey, _Conventions] = TtlCache(
    _CONVENTIONS_TTL_S, name="code.brief_conventions", maxsize=256
)
# The calls in flight: a read joins one, and a call past a read's cut runs on to fill
# `_CONVENTIONS` for the next read.
_CONVENTIONS_RUNNING: dict[_ConventionsKey, asyncio.Task[tuple[_Conventions, list[Any]]]] = {}


async def _conventions(
    org: str, ns: str, payload: dict[str, Any], *, pr_number: int, is_open: bool
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    """(the PR's convention breaks by path, causes) from one `code.conventions` call, waited
    on for at most `_CONVENTIONS_WAIT_S`: of a merged PR by number, of a sent post-image
    by its files and diff, else of the open PR's head, over the rules that can show a break
    (`BREAK_RULES`). A rule that answers `unknown` shows no row, so such rules are counted
    in a cause: without the PR's files or diff (no ledger row, no mirror) every rule
    answers it."""
    from server.code.domain.index.conventions_rules import BREAK_RULES

    body: dict[str, Any] = {"org": org, "namespace": ns, "rules": list(BREAK_RULES)}
    img = po.sent_image(org, ns, pr_number) if is_open else None
    if img is not None:
        body |= {"files": img.changed_paths()[:CONVENTIONS_FILES_MAX], "diff": img.diff}
        source = f"posted:{img.digest}"
    elif is_open:
        body["head_sha"] = str(payload.get("head_sha") or "")
        source = f"head:{body['head_sha']}"
    else:
        body["pr_number"] = pr_number
        source = f"pr:{pr_number}"
    key = (org, ns, source, str(payload.get("indexed_commit") or ""))
    if (got := _CONVENTIONS.get(key)) is None:
        if (call := _conventions_call(key, body)) is None:
            degradations.partial(
                "code.review_brief", "conventions_busy", f"{_CONVENTIONS_CALLS_MAX} running"
            )
            return {}, ["conventions_busy"]
        try:
            fresh, noted = await asyncio.wait_for(asyncio.shield(call), _CONVENTIONS_WAIT_S)
        except TimeoutError:
            degradations.partial(
                "code.review_brief", "conventions_timed_out", f"{_CONVENTIONS_WAIT_S}s"
            )
            return {}, ["conventions_timed_out"]
        except Exception as e:  # noqa: BLE001 — the steps serve without conventions
            degradations.partial("code.review_brief", "conventions_failed", e)
            logger.info("code.review_brief: conventions of PR %s unread: %s", pr_number, e)
            return {}, ["conventions_failed"]
        degradations.restore(noted)
        got = fresh
    return got.by_path, [f"conventions_unknown:{got.unknown}"] if got.unknown else []


def _conventions_call(
    key: _ConventionsKey, body: dict[str, Any]
) -> asyncio.Task[tuple[_Conventions, list[Any]]] | None:
    """The call in flight for `key`, else one started now, else None when
    `_CONVENTIONS_CALLS_MAX` calls run. It is registered before any await, so a concurrent
    read joins it, and a read's cut does not stop it. Its answer is every read's, so it
    starts with an empty context: no read's request, tag or ClickHouse block."""
    if (task := _CONVENTIONS_RUNNING.get(key)) is None:
        if len(_CONVENTIONS_RUNNING) >= _CONVENTIONS_CALLS_MAX:
            return None
        task = register_deferred_task(
            detached_task(_read_conventions(key, body), name="code.review_brief.conventions")
        )
        _CONVENTIONS_RUNNING[key] = task
        task.add_done_callback(functools.partial(_conventions_done, key))
    return task


async def _read_conventions(
    key: _ConventionsKey, body: dict[str, Any]
) -> tuple[_Conventions, list[Any]]:
    """(the call's answer, the notes it made), the answer kept in `_CONVENTIONS` when the
    call noted nothing. Its statements are charged to the org, as every read shares them."""
    from server.code.app.review_brief import call_code_op
    from server.code.domain.index.conventions import UNKNOWN
    from server.code.domain.index.conventions_rules import break_lines

    set_query_tag("code.review_brief.conventions")
    set_quota_key(org_quota_key(key[0]))
    # A read every caller shares: a trace root of its own.
    with roots.background("review_brief_conventions"), degradations.scoped() as noted:
        out = await call_code_op("code.conventions", body)
        kept = degradations.keepable()
    rules: list[dict[str, Any]] = out.get("rules") or []
    by_path: dict[str, list[dict[str, Any]]] = {}
    for rule in rules:
        for path, line in break_lines(rule):
            by_path.setdefault(path, []).append(
                {"rule": rule["rule"], "verdict": rule["verdict"], "line": line}
            )
    got = _Conventions(by_path, sum(rule.get("verdict") == UNKNOWN for rule in rules))
    if kept:
        _CONVENTIONS.put(key, got, ttl_s=_CONVENTIONS_UNDECIDED_TTL_S if got.unknown else None)
    return got, noted


def _conventions_done(key: _ConventionsKey, task: asyncio.Task[Any]) -> None:
    """Forget a finished call. Its failure is each waiter's; reading it here keeps a call
    every read left at its cut from being logged as a failure nobody retrieved."""
    _CONVENTIONS_RUNNING.pop(key, None)
    if not task.cancelled():
        task.exception()


def add_steps(
    symbols: dict[str, Any],
    payload: dict[str, Any],
    read: RationaleRead,
    extras: ReadingInputs,
    *,
    room: int | None,
) -> int:
    """Adds the reading order's steps to the served symbols section and returns their
    tokens. The steps cover the rows the budget served, so a step never names a row the
    answer trimmed, and the rows stay as served. Steps past `room` tokens (None: no
    budget) give way: their decisions and conventions first, last step first
    (`step_refs_cut`), then the last steps (`steps_cut`), as a reader starts at the top."""
    steps, causes = _steps(symbols, payload, extras, read)
    if room is not None and rb.estimate_tokens(steps) > room:
        if refs_cut := _drop_refs(steps, room):
            causes.append(f"step_refs_cut:{refs_cut}")
        # the longest run of first steps that fits
        keep = bisect.bisect_right(
            range(1, len(steps) + 1), room, key=lambda n: rb.estimate_tokens(steps[:n])
        )
        if cut := len(steps) - keep:
            causes.append(f"steps_cut:{cut}")
            del steps[keep:]
    tokens = rb.estimate_tokens(steps)
    symbols |= {
        "order": "reading",
        "steps": steps,
        "reading_causes": causes,
        "tokens": int(symbols["tokens"]) + tokens,
    }
    return tokens


def _drop_refs(steps: list[dict[str, Any]], room: int) -> int:
    """Empties the steps' decisions and conventions, last step first, until the steps fit
    in `room` tokens; how many it dropped."""
    carrying = [i for i, step in enumerate(steps) if step["decisions"] or step["conventions"]]

    def fits(emptied: int) -> bool:
        # the steps with the last `emptied` of `carrying` emptied
        trial = list(steps)
        for i in carrying[len(carrying) - emptied :]:
            trial[i] = steps[i] | {"decisions": [], "conventions": []}
        return rb.estimate_tokens(trial) <= room

    # the fewest emptied that fit, else all: emptying more never adds tokens
    emptied = bisect.bisect_left(range(len(carrying)), True, key=fits)
    dropped = 0
    for i in carrying[len(carrying) - emptied :]:
        step = steps[i]
        dropped += len(step["decisions"]) + len(step["conventions"])
        step["decisions"], step["conventions"] = [], []
    return dropped


def _steps(
    symbols: dict[str, Any],
    payload: dict[str, Any],
    extras: ReadingInputs,
    read: RationaleRead,
) -> tuple[list[dict[str, Any]], list[str]]:
    """(the reading order's steps over the served symbol rows and the PR's test files,
    each with the decisions and conventions on its file; `reading_causes`)."""
    from server.code.domain.index.verdicts import PATH_CLASS_TEST

    paths_rows = ((payload.get("sections") or {}).get("paths") or {}).get("rows") or []
    tests = [str(r["path"]) for r in paths_rows if r.get("class") == PATH_CLASS_TEST]
    nodes = [_node(r) for r in symbols.get("rows") or []]
    order = reading_order(nodes, extras.edges, tests)
    on_steps = {s.path for s in order}
    decisions = _decisions_by_path(read, on_steps)
    # a file's decisions and conventions ride on its first step, not on each step there
    refs = {p: (decisions.get(p, []), _conventions_on(extras.conventions, p)) for p in on_steps}
    # the break rows no step shows: on a file with no step, or past a step's `_STEP_REFS`;
    # a lead's row reaches each file under its prefix, so a row is counted by identity
    shown = {id(row) for _, rows in refs.values() for row in rows}
    left_out = sum(map(len, extras.conventions.values())) - len(shown)
    steps: list[dict[str, Any]] = []
    for i, s in enumerate(order, start=1):
        file_decisions, file_conventions = refs.pop(s.path, ([], []))
        steps.append(
            {
                "step": i,
                "kind": s.kind,
                "path": s.path,
                "qualified_name": s.qualified_name,
                "start_line": s.start_line,
                "end_line": extras.ends.get(Node(s.path, s.start_line, s.qualified_name), 0),
                "depth": s.depth,
                "role": s.role,
                "called_by": list(s.called_by),
                "decisions": file_decisions,
                "conventions": file_conventions,
            }
        )
    causes = list(extras.causes)
    if left_out:
        causes.append(f"conventions_left_out:{left_out}")
    if read.error is not None or read.rows is None or read.rows.refused or read.rows.narrowed:
        # failed, refused, not made for a narrowed request, or no repository is configured
        # for the namespace to read from
        causes.append("decisions_unread")
    else:
        # the read stops at the first `code_review_brief_rationale_paths` changed paths
        unread = on_steps.difference(read.paths[: settings.code_review_brief_rationale_paths])
        if unread:
            causes.append(f"decisions_paths_left:{len(unread)}")
    left = sum(int(g.get("definitions_left_out") or 0) for g in symbols.get(rb.NOT_READ) or [])
    if left:
        causes.append(f"not_ordered:{left}")
    return steps, causes


def _conventions_on(by_path: dict[str, list[dict[str, Any]]], path: str) -> list[dict[str, Any]]:
    """Up to `_STEP_REFS` evidence rows on `path` and on each directory above it (a lead
    names the directory prefix the PR touches most, not a file): each rule's first row
    ahead of any rule's second, a violated rule's row ahead of a lead's, then nearest
    first."""
    from server.code.domain.index.conventions import VIOLATED

    rows = list(by_path.get(path, ()))
    while "/" in path:
        path = path.rpartition("/")[0]
        rows += by_path.get(path, ())
    seen: Counter[str] = Counter()
    ranked: list[tuple[tuple[int, bool], dict[str, Any]]] = []
    for row in rows:
        ranked.append(((seen[row["rule"]], row["verdict"] != VIOLATED), row))
        seen[row["rule"]] += 1
    # stable: rows of one rank keep their order
    ranked.sort(key=lambda pair: pair[0])
    return [row for _, row in ranked[:_STEP_REFS]]


def _decisions_by_path(read: RationaleRead, paths: set[str]) -> dict[str, list[dict[str, Any]]]:
    """The first `_STEP_REFS` rows of the rationale's read, served then left out in its
    order, as `CodeDecisionRef` dumps under each of `paths` whose read returned them."""
    if read.rows is None:
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    for d in (*read.rows.served, *read.rows.left_out):
        on = [p for p in d.get("found_on") or () if p in paths and len(out.get(p, ())) < _STEP_REFS]
        if not on:
            continue
        ref = CodeDecisionRef(
            memory_key=str(d["memory_key"]),
            namespace=read.trunk,
            kind=rb.row_kind(d),
            line=str(d.get("line") or "")[:DECISION_LINE_CHARS],
        ).model_dump()
        for path in on:
            out.setdefault(path, []).append(ref)
    return out
