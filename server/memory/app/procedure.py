"""procedure.* handlers: add, match, list, record_run, evolve, revise, fork, locate.

A procedure is a memory row under `procedure_<slug>` whose value holds the
situation, steps and graph (server/memory/api/models_procedure.py has the wire
models). Reads and writes go through the memory plane's handlers; the run
ledger and the evolve gate's statistics live in memory.app.procedure_ledger.
"""

from __future__ import annotations

import logging
from typing import Any, NamedTuple

import pydantic

from server.core import label_scope
from server.core.ch import own_write_reads
from server.core.datetimes import naive_utc_now
from server.core.errors import NotFoundError, ValidationError
from server.core.ifc import UNTRUSTED_CLASSES
from server.core.naming import named
from server.identity.app.request_scope import request_scope
from server.memory.api.models_crud import MemoryGetInput, MemoryListInput, MemorySetInput
from server.memory.api.models_procedure import (
    ProcedureAddInput,
    ProcedureAddOutput,
    ProcedureListInput,
    ProcedureListOutput,
    ProcedureLocateInput,
    ProcedureLocateOutput,
    ProcedureMatchInput,
    ProcedureMatchOutput,
    ProcedureRecordRunInput,
    ProcedureRecordRunOutput,
    ProcedureStatus,
    _ProcedureMatch,
    _ProcedureSummary,
)
from server.memory.api.models_search import MemorySearchInput
from server.memory.app.serve_line import OUT_OF_LINE_SLACK, UNSETTLED_SLACK
from server.memory.app.stack import recall_guidance_for_rows
from server.memory.domain import fact_scope
from server.memory.domain.pack_rule import PackRule, rule_of
from server.memory.domain.procedural_contract import PROCEDURAL_TYPE
from server.memory.domain.procedure_evidence import two_axis_score
from server.memory.domain.procedure_graph import ProcedureGraph, utility_from_stats
from server.memory.domain.provenance import fenced_class, is_declarable, strictest_of
from server.memory.domain.sensitivity import ATTRIBUTE_TAG_PREFIX, SENSITIVITY_TAG_PREFIX
from server.memory.domain.trust import row_content_sha256
from server.observability import degradations
from server.observability.metrics import record_memory_drop

log = logging.getLogger(__name__)
# The fields Loom writes on a quarantine mark and on a revision its gate rejected that a
# match serves as the row holds them, each with the type Loom writes there.
_QUARANTINE_FIELDS: dict[str, type] = {"at": str, "strikes": int, "reason": str}
_REJECTED_FIELDS: dict[str, type] = {"revision": int, "digest": str, "reason": str}
_STATUS_RANK: dict[str, int] = {
    "template": 0,
    "exercised": 0,
    "authored": 0,
    "candidate": 1,
    "quarantined": 2,
}


def _procedure_status(value: dict[str, Any]) -> ProcedureStatus:
    """template > exercised (>=1 recorded run) > authored (registered by a
    caller, no runs yet) > candidate (machine-mined, no runs yet). Only the
    candidate tier is demoted: an unvalidated machine-written prior is the
    one thing the evidence says can make an agent worse than no procedure."""
    if isinstance(value.get("quarantined"), dict):
        # Struck out: its last runs all failed. Excluded from
        # match unless asked for; a success on record lifts it.
        return "quarantined"
    if bool(value.get("template", False)):
        return "template"
    total = int((value.get("run_stats") or {}).get("total", 0) or 0)
    if total > 0:
        return "exercised"
    if "mined" in (value.get("tags") or []):
        return "candidate"
    return "authored"


_PROCEDURE_KEY_PREFIX = "procedure_"
_PROCEDURE_TAG = "procedure"


def _row_class(row: Any) -> str:
    """The class the text of a procedure's `row` is read by, which the answer built from
    it names so the prompt fence can read it: the class the row names, and `imported` for
    one that names none or a class Loom does not know (`provenance.fenced_class`)."""
    return fenced_class(row.source_class)


def _write_back_class(read_as: str) -> str | None:
    """The class a write over a procedure's row declares, so the version it writes is read
    by the class the row was (`read_as`) and not by the class of that write: `read_as`
    where a request may declare it (`provenance.is_declarable`), and none for any other
    row, whose version stores the class of the write itself: `asserted` unless its trace
    implies another (`provenance.source_class_for`)."""
    return read_as if is_declarable(read_as) else None


def _run_counts(stats: Any) -> dict[str, int]:
    """The `{total, ok}` counts a procedure's value holds at `stats`, and nothing else of
    it: an answer serves no other key a row holds there, and a count that is no integer
    as 0. A boolean is no count."""
    held = stats if isinstance(stats, dict) else {}
    return {
        k: n if isinstance(n := held.get(k), int) and not isinstance(n, bool) else 0
        for k in ("total", "ok")
    }


def _agent_of(name: Any) -> str | None:
    """The agent `name` names, as the per-agent counts are keyed: stripped, and none for
    one that is no text or names no agent (`naming.named`: empty, `-` or `*`)."""
    return named(name.strip(), wildcard=True) if isinstance(name, str) else None


def _agent_counts(value: dict[str, Any]) -> dict[str, dict[str, int]]:
    """The run counts a procedure's `value` holds per agent, as an answer serves them: the
    two counts (`_run_counts`) under each key that names an agent as the fold writes it
    (`_agent_of`), and no other entry."""
    held = value.get("run_stats_by_agent")
    if not isinstance(held, dict):
        return {}
    return {
        agent: _run_counts(counts)
        for agent, counts in held.items()
        if _agent_of(agent) == agent and isinstance(counts, dict)
    }


def _match_agent_counts(
    by_agent: dict[str, dict[str, int]], read_as: str, agent: str
) -> dict[str, dict[str, int]]:
    """The per-agent counts (`_agent_counts`) a match of a row read by the class `read_as`
    serves: every entry, and for a class the prompt fence marks (`ifc.UNTRUSTED_CLASSES`)
    the calling `agent`'s alone, if the row holds one. The mapping's keys are names the
    row holds, served as they are, so the one key a copied row's match serves is the name
    the call sent."""
    if read_as not in UNTRUSTED_CLASSES:
        return by_agent
    return {agent: by_agent[agent]} if agent in by_agent else {}


def _own_fields(held: dict[str, Any], kinds: dict[str, type]) -> dict[str, Any]:
    """The fields of `held` that `kinds` names, each where it holds the type Loom writes
    there (a boolean is no integer): no other key, and no value of another type."""
    return {
        k: held[k]
        for k, kind in kinds.items()
        if isinstance(held.get(k), kind) and not isinstance(held[k], bool)
    }


def _rejected_revision(held: dict[str, Any]) -> dict[str, Any]:
    """A revision the gate rejected, as a match serves it and a refusal names it: the
    revision number, digest and reason Loom wrote, the two run counts of each side and the
    steps, and no other key the row holds there."""
    steps = held.get("steps")
    return {
        **_own_fields(held, _REJECTED_FIELDS),
        "before": _run_counts(held.get("before")),
        "after": _run_counts(held.get("after")),
        "steps": [s for s in steps if isinstance(s, str)] if isinstance(steps, list) else [],
    }


def rejected_revisions(value: dict[str, Any]) -> list[dict[str, Any]]:
    """Each revision the gate rejected that a procedure's `value` holds
    (`_rejected_revision`)."""
    held = value.get("rejected")
    entries = held if isinstance(held, list) else []
    return [_rejected_revision(r) for r in entries if isinstance(r, dict)]


def _stored_graph(value: dict[str, Any]) -> ProcedureGraph | None:
    """The graph a procedure's `value` holds, read through the graph's model as
    `procedure.locate` reads it, or none for a value that holds no graph or one the model
    refuses."""
    try:
        return ProcedureGraph.model_validate(value.get("graph"))
    except pydantic.ValidationError:
        return None


def _procedure_memory_key(name: str) -> str:
    import hashlib
    import re

    slug = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")[:96]
    if not slug:
        # A name with no ASCII letter or digit ("日本の手順") leaves no slug;
        # a digest of it keeps two such names off one shared key.
        slug = hashlib.sha256(name.strip().lower().encode()).hexdigest()[:16]
    return f"{_PROCEDURE_KEY_PREFIX}{slug}"


async def handle_procedure_add(input: ProcedureAddInput) -> ProcedureAddOutput:
    from server.memory.app.write import handle_memory_set
    from server.memory.domain.procedure_graph import (
        GraphValidationError,
        normalize_graph,
        steps_to_graph,
    )

    memory_key = _procedure_memory_key(input.name)
    # Every procedure gets a graph substrate: use the caller's graph when given
    # (validated), else synthesise a linear graph from `steps`.
    try:
        graph = (
            normalize_graph(input.graph) if input.graph is not None else steps_to_graph(input.steps)
        )
    except GraphValidationError as e:
        raise ValidationError(f"invalid procedure graph: {e}") from e
    # `situation` first so it dominates the dict's embedding signal.
    value = {
        "situation": input.situation,
        "name": input.name,
        "steps": input.steps,
        "tags": list(input.tags),
        "metadata": dict(input.metadata),
        "graph": graph.model_dump(),
        "run_stats": {"total": 0, "ok": 0},
        "runs": [],
        "template": False,
        "revision": 1,
    }
    set_in = MemorySetInput(
        org=input.org,
        namespace=input.namespace,
        agent=input.agent,
        user_id=input.user_id,
        session_id=input.session_id,
        memory_key=memory_key,
        value=value,
        memory_type=PROCEDURAL_TYPE,
        tags=[_PROCEDURE_TAG, *input.tags],
    )
    result = await handle_memory_set(set_in)
    return ProcedureAddOutput(
        memory_key=memory_key,
        memory_id=str(result.memory_id),
        version=int(result.version),
    )


async def _load_key_embeddings(
    org: str, keys_by_ns: dict[str, list[str]]
) -> dict[tuple[str, str], list[float]]:
    """Key-axis vectors of the candidate procedure rows (memory.set writes
    them). One read, bounded by top_k; rows whose key
    vector is absent are simply missing from the result. The candidates are rows the
    match already read under the label condition, and a key's vector is read by the
    namespaces' names."""
    from server.core.ch import get_client

    keys = sorted({k for ks in keys_by_ns.values() for k in ks})
    params: dict[str, Any] = {"org": org, "keys": keys}
    sql = await label_scope.filled(
        """
        SELECT namespace, memory_key,
               argMax(memory_key_embedding, version)     AS key_embedding,
               argMax(memory_key_embedding_dim, version) AS key_dim
        FROM loom.memory_embeddings
        WHERE org = {org:String}
          AND /*key*/
          AND memory_key IN {keys:Array(String)}
          AND memory_type = 'procedural'
          AND tombstoned_at IS NULL
        GROUP BY namespace, memory_key
        """,
        params,
        org=org,
        targets=keys_by_ns.keys(),
    )
    rows = await get_client().query_all(sql, params)
    out: dict[tuple[str, str], list[float]] = {}
    for r in rows:
        emb = list(r.get("key_embedding") or [])
        if emb and int(r.get("key_dim") or 0) == len(emb):
            out[(str(r.get("namespace")), str(r.get("memory_key")))] = [float(x) for x in emb]
    return out


async def _goal_similarities(
    org: str, goal: str, keys_by_ns: dict[str, list[str]]
) -> dict[tuple[str, str], float]:
    """Cosine of the goal against each candidate's key axis. A failure to
    read vectors or embed the goal degrades to single-axis matching rather
    than failing the match."""
    from server.embedding.bound import fit_search_query
    from server.embedding.embedder import get_embedder
    from server.memory.domain.procedure_evidence import cosine

    try:
        embedder = get_embedder()
        goal_vec = await embedder.embed(await fit_search_query(embedder, goal))
        key_vecs = await _load_key_embeddings(org, keys_by_ns)
    except Exception as err:  # the match runs on the situation axis alone
        degradations.partial("procedure.match", "goal_axis_dropped", err)
        log.warning(
            "procedure.match: goal axis unavailable, matching on situation only", exc_info=True
        )
        return {}
    sims: dict[tuple[str, str], float] = {}
    for ident, vec in key_vecs.items():
        c = cosine(goal_vec, vec)
        if c is not None:
            sims[ident] = round(c, 6)
    return sims


async def _procedure_rows(
    input: ProcedureMatchInput | ProcedureListInput, keys_by_ns: dict[str, list[str]]
) -> dict[tuple[str, str], Any]:
    """The live rows of the candidate keys whose value is a dict, by (namespace, key).

    A 'high' row is never a candidate: the locate leaves it out, so under the wildcard
    agent the plain row the search matched answers, and no key read is audited."""
    import server.memory.store as memory_repo
    from server.memory.app.read_receipts import note_row

    rows: dict[tuple[str, str], Any] = {}
    for ns, keys in keys_by_ns.items():
        identity = memory_repo.Identity(
            org=input.org,
            namespace=ns,
            agent=input.agent,
            user_id=input.user_id,
            session_id=input.session_id,
        )
        try:
            found = await memory_repo.get_many_by_keys(
                identity, keys, scope=request_scope(), exclude_high_sensitivity=True
            )
        except Exception as exc:  # noqa: BLE001 — an unreadable namespace drops its candidates, not the match
            degradations.partial("procedure", "rows_unread", exc)
            continue
        for row in found:
            if isinstance(row.value, dict):
                rows[(ns, row.memory_key)] = row
                note_row(row)  # the body a match is built from
    return rows


def _served(rows: dict[tuple[str, str], Any], rule: PackRule) -> dict[tuple[str, str], Any]:
    """`rows` less the ones a pack or the stack would not serve. The search left out another
    repository's rows, but under the wildcard agent the row read for the body can be another
    writer's of the same key."""
    kept = {k: r for k, r in rows.items() if rule.serves(r)}
    if dropped := len(rows) - len(kept):
        record_memory_drop(stage=fact_scope.DROP_STAGE, reason="procedures", n=dropped)
    return kept


async def handle_procedure_match(input: ProcedureMatchInput) -> ProcedureMatchOutput:
    """Top-K procedures by situation similarity (and goal similarity when a
    goal is given), each with its full body. Called for an automatic surface
    (`_serve_line`), it leaves out a procedure nobody decided and one its row keeps for
    another session, branch, person or repository, judged on the row read for its body, and
    reads a few more so that the next one takes the place. A `page` serves the procedures a
    reply budget cut from an earlier answer, with no search (`_procedures_page`)."""
    from server.memory.app import search as _search
    from server.memory.app.search.scoring import one_per_key, per_key_fetch

    if input.page:
        return await _procedures_page(input)
    want = input.top_k + (UNSETTLED_SLACK + OUT_OF_LINE_SLACK if rule_of(input) else 0)
    search_out = await _search.handle_memory_search(_procedure_search(input, per_key_fetch(want)))
    hits = one_per_key(search_out.results, input.namespace, want)
    goal_sims: dict[tuple[str, str], float] = {}
    keys_by_ns = _keys_by_namespace(input, hits)
    if input.goal and keys_by_ns:
        goal_sims = await _goal_similarities(input.org, input.goal, keys_by_ns)
    return await _matched(input, hits, goal_sims)


def _procedure_search(input: ProcedureMatchInput, top_k: int) -> MemorySearchInput:
    """The search for the procedures whose situation is nearest the input's."""
    search = MemorySearchInput(
        org=input.org,
        namespace=input.namespace,
        agent=input.agent,
        user_id=input.user_id,
        query=input.situation,
        memory_type=PROCEDURAL_TYPE,
        tags=list(input.tags),
        top_k=top_k,
        namespace_scope=input.namespace_scope,
        search_mode="semantic",
        recipe="fast",
        hyde=False,
        auto_touch=False,
        # With a goal, the situation must score against the situation axis
        # alone — the key axis carries the name and is scored by the goal.
        key_axis=False if input.goal else None,
    )
    search._repo_tags = input._repo_tags
    return search


def _keys_by_namespace(input: ProcedureMatchInput, hits: list[Any]) -> dict[str, list[str]]:
    keys_by_ns: dict[str, list[str]] = {}
    for hit in hits:
        keys_by_ns.setdefault(hit.namespace or input.namespace, []).append(hit.memory_key)
    return keys_by_ns


async def _procedures_page(input: ProcedureMatchInput) -> ProcedureMatchOutput:
    """The procedures of the page `input.page` names, which a reply budget's cut parked:
    each parked hit the caller reads now (`search_pages.read_op_page`) matched again from
    its procedure's row read by key, with the goal similarity the cut parked beside it,
    and no search. An unknown or expired page answers none, and says so in `degraded`."""
    from server.memory.app import search_pages

    page = await search_pages.read_op_page(
        "procedure.match",
        input.org,
        input.namespace,
        input.page,
        _procedure_search(input, input.top_k),
    )
    if page is None:
        search_pages.note_page_expired("procedure.match")
        return ProcedureMatchOutput(matches=[])
    goal_sims = {
        (str(ns), str(key)): float(sim) for ns, key, sim in page.page.get(GOAL_SIMILARITY) or []
    }
    out = await _matched(input, page.hits, goal_sims)
    out._page_notes = page.notes
    return out


# The page key under which a cut of a match with a goal parks each left-out procedure's
# goal similarity, `[namespace, memory_key, similarity]`: a page reads the procedure again
# by key but embeds no goal.
GOAL_SIMILARITY = "goal_similarity"


def parked_goal_similarity(result: Any, kept: int) -> dict[str, Any]:
    """The goal similarity of each match a cut of `result` leaves out after the first
    `kept`, as a page keeps it (`GOAL_SIMILARITY`); nothing for a match with no goal."""
    sims = [
        [m.namespace, m.memory_key, m.goal_similarity]
        for m in result.matches[kept:]
        if m.goal_similarity is not None
    ]
    return {GOAL_SIMILARITY: sims} if sims else {}


async def _matched(
    input: ProcedureMatchInput, hits: list[Any], goal_sims: dict[tuple[str, str], float]
) -> ProcedureMatchOutput:
    """The matches of the search `hits`, each built from its procedure's row read by key,
    by status tier and then fused score, with the hit each was read from (`_hits`). For an
    automatic surface, of the best `top_k` hits whose row it serves."""
    u_weight = float(input.utility_weight or 0.0)
    rows_by_key = await _procedure_rows(input, _keys_by_namespace(input, hits))
    if rule := rule_of(input):
        rows_by_key = _served(rows_by_key, rule)
        served = [h for h in hits if (h.namespace or input.namespace, h.memory_key) in rows_by_key]
        hits = served[: input.top_k]

    matches: list[_ProcedureMatch] = []
    matched: list[Any] = []
    guidance_rows: list[dict[str, Any]] = []
    for hit in hits:
        row = rows_by_key.get((hit.namespace or input.namespace, hit.memory_key))
        value = row.value if row is not None else {}
        if row is None or not isinstance(value, dict) or "steps" not in value:
            continue
        is_template = bool(value.get("template", False))
        if input.templates_only and not is_template:
            continue
        run_stats = _run_counts(value.get("run_stats"))
        # The status of the counts the match serves, so the two name one total.
        status = _procedure_status(value | {"run_stats": run_stats})
        if status == "candidate" and not input.include_candidates:
            continue
        if status == "quarantined" and not input.include_quarantined:
            continue
        # The row's objects are served in Loom's own shape: the graph through its model,
        # and of the others the fields Loom writes there.
        graph = _stored_graph(value)
        nodes = graph.nodes if graph is not None else []
        fail_prone_steps = [n.text or n.id for n in nodes if n.fail_prone]
        overlap = 0.0
        if input.recent_tools:
            tools = {(n.tool or n.id).lower() for n in nodes}
            wanted = {t.lower() for t in input.recent_tools if t}
            overlap = len(wanted & tools) / len(wanted) if wanted else 0.0
        # Ledger-proven utility: pure function of the folded
        # run_stats, so an unrun procedure scores exactly its similarity.
        utility = utility_from_stats(run_stats["total"], run_stats["ok"])
        goal_sim = goal_sims.get((hit.namespace or input.namespace, hit.memory_key))
        axes = two_axis_score(float(hit.similarity), goal_sim)
        by_agent = _agent_counts(value)
        source_class = _row_class(row)
        mark = value.get("quarantined")
        matched.append(hit)
        matches.append(
            _ProcedureMatch(
                name=str(value.get("name", hit.memory_key.replace(_PROCEDURE_KEY_PREFIX, ""))),
                situation=str(value.get("situation", "")),
                steps=list(value.get("steps", [])),
                tags=list(value.get("tags", [])),
                metadata=dict(value.get("metadata", {})),
                similarity=hit.similarity,
                memory_key=hit.memory_key,
                namespace=hit.namespace or input.namespace,
                graph=graph.model_dump() if graph is not None else None,
                template=is_template,
                run_stats=run_stats,
                status=status,
                quarantined=(
                    _own_fields(mark, _QUARANTINE_FIELDS) if isinstance(mark, dict) else None
                ),
                fail_prone_steps=fail_prone_steps,
                revision=int(value.get("revision", 1) or 1),
                tool_overlap=round(overlap, 4),
                utility=utility,
                goal_similarity=goal_sim,
                score=round(axes + input.tool_boost * overlap + u_weight * utility, 6),
                for_agent=by_agent.get(input.agent, {}),
                actor=str(getattr(row, "actor", "") or ""),
                source_class=source_class,
                run_stats_by_agent=_match_agent_counts(by_agent, source_class, input.agent),
                rejected_revisions=rejected_revisions(value),
            )
        )
        guidance_rows.append(
            dict(row.model_dump(), content_sha256=row_content_sha256(row))
            if hasattr(row, "model_dump")
            else {}
        )
    guidance = await recall_guidance_for_rows(
        input.org, guidance_rows, procedure_statuses=[match.status for match in matches]
    )
    for match, use_guidance in zip(matches, guidance, strict=True):
        match.use_guidance = use_guidance
    # Fused score within a tier (situation×goal axes + tool overlap boost +
    # weighted ledger utility; equals similarity when no goal and no
    # recent_tools were given and the utility weight is 0); candidates
    # after everything else.
    ranked = sorted(
        zip(matches, matched, strict=True),
        key=lambda pair: (_STATUS_RANK.get(pair[0].status, 1), -pair[0].score),
    )
    _top = ranked[0][0] if ranked else None
    out = ProcedureMatchOutput(
        matches=[match for match, _ in ranked],
        matched=len(ranked),
        procedure_key=str(_top.memory_key) if _top else "",
        score=float(_top.score) if _top else 0.0,
    )
    out._hits = [hit for _, hit in ranked]
    return out


def _procedure_owner(m: _ProcedureMatch) -> str:
    """The subject who wrote a procedure: its actor without the `human:` / `process:` kind.
    A procedure with no recorded actor (one the worker mined) is owned by nobody: its
    user_id is a client-supplied label, not a subject."""
    return m.actor.removeprefix("human:").removeprefix("process:")


def own_procedures(matches: list[_ProcedureMatch]) -> list[_ProcedureMatch]:
    """The matches the caller wrote. A pack injects procedures as steps to follow, so a
    teammate's procedure in a shared namespace is never auto-injected; procedure.match
    still finds it on request. Ownership is by principal: the caller's subject or, for a
    delegated token, its creator. Without an authenticated caller (auth off) all of them."""
    from server.auth.context import current_auth

    auth = current_auth()
    if auth is None:
        return matches
    me = {s for s in (auth.subject, auth.creator) if s}
    return [m for m in matches if _procedure_owner(m) in me]


async def handle_procedure_list(input: ProcedureListInput) -> ProcedureListOutput:
    """Enumerate procedures — memory.list scoped by the procedure_ key prefix."""
    from server.memory.app.query import handle_memory_list

    list_in = MemoryListInput(
        org=input.org,
        namespace=input.namespace,
        agent=input.agent,
        user_id=input.user_id,
        session_id=input.session_id,
        prefix=_PROCEDURE_KEY_PREFIX + input.prefix,
        memory_type=PROCEDURAL_TYPE,
        limit=input.limit,
    )
    list_out = await handle_memory_list(list_in)
    # One read of the listed bodies. A list never reads a 'high' body: such a procedure is
    # listed by its key and the tags on its row.
    readable = [row.memory_key for row in list_out.entries if row.sensitivity != "high"]
    with own_write_reads():  # the body a procedure.add just revised, as memory.get read it
        bodies = await _procedure_rows(input, {input.namespace: readable})
    now = naive_utc_now()
    summaries: list[_ProcedureSummary] = []
    for row in list_out.entries:
        body = bodies.get((input.namespace, row.memory_key))
        expired = body is not None and body.expires_at is not None and body.expires_at <= now
        # The rows the summary's text is read from: the body's, with the listed row for
        # the tags a body does not hold, or the listed row alone when no body is read.
        # Under the wildcard agent the two can be different writers' rows of the key, so
        # the summary names the strictest class of the rows read.
        read = body if body is not None and not expired else None
        value: dict[str, Any] = read.value if read is not None else {}
        rows_read = [r for r in (read, None if "tags" in value else row) if r is not None]
        # The caller's tags, without the ones procedure.add and memory.set add themselves.
        row_tags = [
            t
            for t in row.tags
            if t != _PROCEDURE_TAG
            and not t.startswith((SENSITIVITY_TAG_PREFIX, ATTRIBUTE_TAG_PREFIX))
        ]
        summaries.append(
            _ProcedureSummary(
                name=str(value.get("name", row.memory_key.replace(_PROCEDURE_KEY_PREFIX, ""))),
                situation=str(value.get("situation", "")),
                tags=list(value.get("tags", row_tags)),
                memory_key=row.memory_key,
                created_at=row.created_at,
                source_class=strictest_of(*map(_row_class, rows_read)),
            )
        )
        if input.tags and not set(input.tags) & set(summaries[-1].tags):
            summaries.pop()  # caller-tag filter; drop if no overlap
    return ProcedureListOutput(procedures=summaries)


class _ProcedureRead(NamedTuple):
    """A procedure's row as `_load_procedure_value` read it."""

    value: dict[str, Any]
    # The optimistic-concurrency token for the write-back.
    content_sha256: str
    # The agent, user and session the row is held under, as the answer names them.
    stored: dict[str, str]
    # The class the row's text is read by (`_row_class`), for the answer that serves it and
    # the write over it (`_write_back_class`).
    source_class: str


async def _load_procedure_value(
    org: str, namespace: str, agent: str, user_id: str, session_id: str, memory_key: str
) -> _ProcedureRead:
    """The procedure row at `memory_key`. `memory.get` finds the same user's row under
    another agent or session, and the hash and the identity answered are of that row."""
    from server.memory.app.handlers import handle_memory_get

    get_input = MemoryGetInput(
        org=org,
        namespace=namespace,
        agent=agent,
        user_id=user_id,
        session_id=session_id,
        memory_key=memory_key,
        fields=["value", "content_sha256"],  # none of the reads only a reader is served
    )
    # This read feeds a write-back under if_match_sha256. A lagging replica
    # can return the PREVIOUS version as a hit; folding against it would
    # re-apply runs the newer version already holds. Read the latest version,
    # always.
    get_input._strong_read = True
    get_out = await handle_memory_get(get_input)
    value = get_out.value if isinstance(get_out.value, dict) else None
    if not isinstance(value, dict) or "steps" not in value:
        # A read for a key that holds no procedure is 404
        # RESOURCE_NOT_FOUND on the wire, never an INTERNAL_ERROR 500.
        raise NotFoundError(f"no procedure at memory_key {memory_key!r}")
    stored = {
        "agent": get_out.agent,
        "user_id": get_out.user_id,
        "session_id": get_out.session_id,
    }
    return _ProcedureRead(value, get_out.content_sha256, stored, _row_class(get_out))


async def handle_procedure_record_run(
    input: ProcedureRecordRunInput,
) -> ProcedureRecordRunOutput:
    """Record one agent-reported execution. loom stores what the agent did —
    it never executes the graph.

    One INSERT into loom.procedure_runs against the procedure's current
    revision; the graph's counters catch up on the next procedure.evolve.
    The reply's run_stats = the row's folded stats + the ledger rows not yet
    folded, so callers see the run they just made.
    """
    from server.memory.app import procedure_ledger

    steps_taken = int(input.steps_taken) if input.steps_taken is not None else len(input.path)
    value = (
        await _load_procedure_value(
            input.org,
            input.namespace,
            input.agent,
            input.user_id,
            input.session_id,
            input.memory_key,
        )
    ).value
    revision = int(value.get("revision", 1) or 1)
    await procedure_ledger.record(
        org=input.org,
        namespace=input.namespace,
        memory_key=input.memory_key,
        agent=input.agent,
        session_id=input.session_id,
        path=list(input.path),
        ok=input.ok,
        note=input.note,
        revision=revision,
        steps_taken=steps_taken,
        duration_ms=int(input.duration_ms),
        tokens=int(input.tokens),
    )
    since = str(value.get("ledger_folded_through") or "")
    pending_total, pending_ok = await procedure_ledger.count_since(
        org=input.org,
        namespace=input.namespace,
        memory_key=input.memory_key,
        since=since,
    )
    folded = _run_counts(value.get("run_stats"))
    try:
        from server.observability.metrics import record_procedure_run

        record_procedure_run(ok=input.ok)
    except Exception:  # noqa: BLE001 — telemetry never fails the op
        pass
    return ProcedureRecordRunOutput(
        memory_key=input.memory_key,
        version=0,
        run_stats={
            "total": folded["total"] + pending_total,
            "ok": folded["ok"] + pending_ok,
            "unfolded": pending_total,
        },
    )


async def handle_procedure_locate(input: ProcedureLocateInput) -> ProcedureLocateOutput:
    """Serve the agent's local neighbourhood in a procedure graph: the node it
    is at (matched by id or tool name), the transitions `hops` steps ahead
    with their condition / guidance / pitfalls and outcome counts, and the
    proven path from here. Read-only; nothing is executed or synthesised."""
    from server.memory.domain.procedure_graph import (
        ProcedureGraph,
        localize,
        render_local_context,
        steps_to_graph,
    )

    read = await _load_procedure_value(
        input.org,
        input.namespace,
        input.agent,
        input.user_id,
        input.session_id,
        input.memory_key,
    )
    value = read.value
    raw_graph = value.get("graph")
    graph = (
        ProcedureGraph.model_validate(raw_graph)
        if isinstance(raw_graph, dict)
        else steps_to_graph(list(value.get("steps", [])))
    )
    at = input.at or (input.recent_path[-1] if input.recent_path else "")
    ctx = localize(graph, at, hops=input.hops, recent_path=list(input.recent_path))
    name = str(value.get("name", ""))

    notes: list[dict[str, Any]] = []
    if input.include_notes and input.max_notes and ctx.matched:
        ahead = {(t.src, t.dst) for layer in ctx.hops for t in layer}
        try:
            from server.memory.app import procedure_ledger

            for n in await procedure_ledger.failure_notes(
                org=input.org,
                namespace=input.namespace,
                memory_key=input.memory_key,
                limit=max(20, input.max_notes * 4),
            ):
                here = ctx.active.id if ctx.active else ""
                if (n["src"], n["dst"]) in ahead or n["dst"] == here:
                    notes.append(n)
                if len(notes) >= input.max_notes:
                    break
        except Exception as e:  # noqa: BLE001 — notes are evidence, not the answer
            degradations.partial("procedure.locate", "failure_notes_unread", e)
            log.debug("procedure.locate: failure notes unavailable: %s", e)

    rendered = render_local_context(ctx, name=name)
    if notes:
        rendered += "\nRecent failure notes on the transitions ahead:\n" + "\n".join(
            f"- [{n['src']}] -> [{n['dst']}]: {n['note']}" for n in notes
        )
    run_stats = _run_counts(value.get("run_stats"))
    return ProcedureLocateOutput(
        memory_key=input.memory_key,
        name=name,
        # The status of the counts the answer serves, so the two name one total.
        status=_procedure_status(value | {"run_stats": run_stats}),
        matched=ctx.matched,
        active=ctx.active.model_dump() if ctx.active is not None else None,
        hops=[[t.model_dump() for t in layer] for layer in ctx.hops],
        entry_nodes=list(ctx.entry_nodes),
        dominant_next=list(ctx.dominant_next),
        revisits=dict(ctx.revisits),
        looping=ctx.looping,
        exits=list(ctx.exits),
        failure_notes=notes,
        rendered=rendered,
        run_stats=run_stats,
        for_agent=_agent_counts(value).get(input.agent, {}),
        source_class=read.source_class,
    )
