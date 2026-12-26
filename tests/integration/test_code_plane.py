"""Integration tests for the code intelligence plane.

Exercise the ingest lifecycle and the read ops against the live ClickHouse
(via the `ch_client` env config), calling the service/handler layers
directly — the HTTP transport is covered by its own generated-route tests;
what needs proving here is the storage contract:

  * initial ingest -> chunks/symbols/edges live
  * unchanged re-ingest -> zero churn (content-addressed memoization)
  * modification -> only touched chunks churn; overloads stay distinct
  * scip delta apply -> tier coexistence, scip preferred on read
  * deletion -> everything tombstoned
  * OPTIMIZE FINAL -> overload rows survive engine merges

Skips cleanly when LOOM_CH_* points nowhere (house rule).
"""

from __future__ import annotations

import json
import os
import uuid

import pytest

pytestmark = pytest.mark.asyncio

_SRC = b"""namespace DB {
class Squasher {
public:
    /// Flush buffered rows.
    void flush() { squashImpl(); }
    void squashImpl() { doWork(); }
    void insert(int v) { }
    void insert(double v) { }
};
void doWork() { }
}
"""


@pytest.fixture
async def code_env(ch_client):
    from server.code.store.index import CodeRepo
    from server.core.ch import get_client

    await get_client().connect()
    ns = f"code-it-{os.urandom(4).hex()}"
    yield CodeRepo(), "test-org", ns


async def _ingest(repo, org, ns, source=_SRC, sha="a" * 40, *, path="src/S.cpp"):
    from server.code.app.index.ingest import ingest_file
    from server.embedding.fake import FakeNGramEmbedder
    from server.settings import settings

    embedder = FakeNGramEmbedder(dim=settings.embedding_dim)
    return await ingest_file(
        repo,
        org,
        ns,
        path=path,
        source=source,
        commit_sha=sha,
        embedding_model=embedder.model_name,
        embedder=embedder,
    )


async def test_ingest_lifecycle(code_env) -> None:
    repo, org, ns = code_env

    s1 = await _ingest(repo, org, ns)
    assert s1.chunks_new > 0 and s1.symbols_new >= 5 and s1.edges_new >= 2

    # overloads: two insert() symbols with distinct ids survive ingest
    rows = await repo.symbols_by_name(org, ns, "Squasher::insert")
    assert len(rows) == 2, [r["signature"] for r in rows]
    assert len({str(r["symbol_id"]) for r in rows}) == 2

    # unchanged re-ingest: zero churn
    s2 = await _ingest(repo, org, ns, sha="b" * 40)
    assert (s2.chunks_new, s2.chunks_tombstoned, s2.symbols_new, s2.edges_new) == (0, 0, 0, 0)
    assert s2.chunks_kept == s1.chunks_new

    # modify one method body: only its chunk churns; symbols stable
    s3 = await _ingest(
        repo, org, ns, source=_SRC.replace(b"doWork();", b"doWork(); log();"), sha="c" * 40
    )
    assert s3.chunks_new >= 1
    assert s3.chunks_kept >= 1
    assert s3.symbols_new == 0 and s3.symbols_tombstoned == 0


async def test_read_returns_exact_indexed_ranges(code_env, monkeypatch) -> None:
    from server.code.api.models_read import CodeReadInput
    from server.code.app import read
    from server.core.ch import get_client
    from server.settings import settings
    from tests.integration._eventually import eventually

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "code_trace_log_enabled", True)
    await _ingest(repo, org, ns)

    async def mirror(_cfg):
        return "local-mirror"

    async def show_file(_directory, _revision, _path, *, max_bytes):
        return _SRC

    monkeypatch.setattr(read, "present_dir", mirror)
    monkeypatch.setattr(read.gitrepo, "show_file", show_file)
    response = await read.handle_code_read(
        CodeReadInput(
            org=org,
            namespace=ns,
            ranges=["src/S.cpp:5-6", "src/S.cpp:10", "src/missing.cpp:1", "src/S.cpp:40"],
        )
    )
    assert [r.status for r in response.results] == [
        "complete",
        "complete",
        "not_indexed",
        "out_of_range",
    ]
    source_lines = _SRC.decode().splitlines(keepends=True)
    for result in response.results[:2]:
        assert result.indexed_commit == "a" * 40
        assert result.windows[0].text == "".join(
            source_lines[result.start_line - 1 : result.end_line]
        )
    single = await read.handle_code_read(
        CodeReadInput(org=org, namespace=ns, path="src/S.cpp", start_line=5, end_line=6)
    )
    assert single.results == response.results[:1]
    mixed = await read.handle_code_read(
        CodeReadInput.model_validate(
            {
                "org": org,
                "namespace": ns,
                "ranges": [
                    {"path": "src/S.cpp", "start_line": 5, "end_line": 6},
                    {"path": "./src/S.cpp", "start_line": 10},
                    "src/missing.cpp:1",
                ],
            }
        )
    )
    assert mixed.results == response.results[:3]
    assert response.trace_run_id

    async def trace_rows():
        return (
            await get_client().client.query(
                "SELECT op, route, result_count, top_k, returned_paths FROM loom.code_search_trace "
                "WHERE org = {org:String} AND namespace = {ns:String} AND trace_run_id = {id:String}",
                parameters={"org": org, "ns": ns, "id": response.trace_run_id},
            )
        ).result_rows

    assert await eventually(trace_rows, description="the indexed read trace") == [
        ("code.read", "verified_blob_ranges", 2, 4, ["src/S.cpp", "src/S.cpp"])
    ]


@pytest.mark.parametrize("numbered", [False, True])
async def test_a_budgeted_edit_continues_at_the_files_revision(
    code_env, monkeypatch, numbered
) -> None:
    from server.code.api.models_read import CodeReadInput
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app import read
    from server.code.app.symbol import handle_code_edit_context
    from server.core.errors import ValidationError
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    path = "src/calc.py"
    body = "def add(x):\n" + "".join(f"    x += {n}\n" for n in range(180)) + "    return x\n"
    base = (body + "\ndef other():\n    return 1\n").encode()
    current = base.replace(b"return 1", b"return 2")
    head = "b" * 40
    await _ingest(repo, org, ns, source=base, path=path)
    changed = await _ingest(repo, org, ns, source=current, sha=head, path=path)
    assert changed.chunks_kept

    reads = []

    async def mirror(_cfg):
        return "local-mirror"

    async def show_file(git_dir, revision, name, *, max_bytes):
        reads.append((revision, name))
        return current

    monkeypatch.setattr(read, "present_dir", mirror)
    monkeypatch.setattr(read.gitrepo, "show_file", show_file)
    mode = {"source_mode": "numbered"} if numbered else {}
    answer = await handle_code_edit_context(
        CodeEditContextInput(
            org=org,
            namespace=ns,
            name=path + ":80",
            token_budget=400,
            include_lessons=False,
            include_related_source=False,
            **mode,
        )
    )
    (unit,) = answer.definitions
    assert unit.granularity == "window" and unit.start_line <= 80 <= unit.end_line
    assert answer.edit_budget["indexed_commit"] == head
    follow = CodeReadInput(
        org=org,
        namespace=ns,
        path=unit.path,
        ranges=answer.edit_budget["omitted_lines"],
        expected_commit=head,
    )
    result = await read.handle_code_read(follow)
    left, right = result.results
    middle = unit.body
    if numbered:
        parts = middle.splitlines(keepends=True)
        assert [line.split("\t", 1)[0] for line in parts] == [
            str(i) for i in range(unit.start_line, unit.end_line + 1)
        ]
        middle = "".join(line.split("\t", 1)[1] for line in parts)
    assert left.windows[0].text + middle + right.windows[0].text == body

    by_clue = await handle_code_edit_context(
        CodeEditContextInput(
            org=org,
            namespace=ns,
            name=path,
            clues=["x += 78"],
            token_budget=400,
            include_lessons=False,
            include_related_source=False,
            **mode,
        )
    )
    (matched,) = by_clue.definitions
    assert by_clue.edit_budget["match_line"] == 80
    assert matched.granularity == "window" and matched.start_line <= 80 <= matched.end_line
    assert "x += 78" in matched.body
    reads.clear()
    with pytest.raises(ValidationError, match="file revision"):
        await read.handle_code_read(follow.model_copy(update={"expected_commit": "a" * 40}))
    assert not reads


async def test_read_verifies_mirror_blob_after_incremental_ingest(code_env, monkeypatch) -> None:
    from server.code.api.models_read import CodeReadInput
    from server.code.app import read
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    commit = "b" * 40
    current = _SRC.replace(b"squashImpl();", b"doWork();")
    await _ingest(repo, org, ns)
    await _ingest(repo, org, ns, source=current, sha=commit)
    calls = []

    async def mirror(_cfg):
        return "local-mirror"

    async def show_file(git_dir, revision, path, *, max_bytes):
        calls.append((git_dir, revision, path))
        return current

    monkeypatch.setattr(read, "present_dir", mirror)
    monkeypatch.setattr(read.gitrepo, "show_file", show_file)
    response = await read.handle_code_read(
        CodeReadInput(org=org, namespace=ns, ranges=["src/S.cpp:10", "src/S.cpp:5-10"])
    )
    lines = current.decode().splitlines(keepends=True)
    assert [r.status for r in response.results] == ["complete", "complete"]
    assert response.results[0].windows[0].text == lines[9]
    assert response.results[1].windows[0].text == "".join(lines[4:10])
    assert calls == [("local-mirror", commit, "src/S.cpp")]
    record = (await repo.live_files_for_path(org, ns, "src/S.cpp"))[0]
    await repo.insert_rows("code_files", [repo.moved_of("code_files", record, chunk_count=0)])
    calls.clear()
    excluded = await read.handle_code_read(
        CodeReadInput(org=org, namespace=ns, ranges=["src/S.cpp:10"])
    )
    assert excluded.results[0].status == "unavailable"
    assert not excluded.results[0].windows and not calls


async def test_grep_returns_distinct_retained_enclosing_bodies_by_default(
    ch_client, monkeypatch
) -> None:
    from server.code.api.models_grep import CodeGrepInput
    from server.code.app import lead
    from server.code.app.grep import handle_code_grep
    from server.code.app.index.repo_registry import read_registry
    from server.code.store.index import CodeRepo
    from server.core.ch import get_client
    from server.settings import settings
    from tests.integration._resources import unique_org

    await get_client().connect()
    assert await read_registry(get_client())
    org, ns = unique_org("grep-bodies"), "source"
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    # the block's content, not its wall (tests/unit/test_code_lead.py holds the wall)
    monkeypatch.setattr(lead, "wall_s", lambda *_args: 30.0)
    await _ingest(CodeRepo(), org, ns)
    plain = await handle_code_grep(
        CodeGrepInput(org=org, namespace=ns, pattern="squashImpl", include_body=False)
    )
    rich = await handle_code_grep(CodeGrepInput(org=org, namespace=ns, pattern="squashImpl"))
    assert rich.matches == plain.matches and rich.matches
    assert not plain.definitions
    assert not rich.definitions_partial
    assert len(rich.definitions) == len({row["symbol_id"] for row in rich.definitions}) == 2
    assert all("squashImpl" in row["body"] and not row["body_elided"] for row in rich.definitions)
    # the definition the pattern names leads, with its callers, coverage and history
    assert not plain.lead
    (impl,) = rich.lead
    assert impl["symbol"] == "DB::Squasher::squashImpl"
    assert any(row["caller"] == "DB::Squasher::flush" for row in impl["callers"]["top"])
    assert all("unread" not in impl[leg] for leg in lead.LEGS)
    nearby = await handle_code_grep(
        CodeGrepInput(
            org=org, namespace=ns, pattern="squashImpl", context_lines=1, include_body=False
        )
    )
    source_lines = _SRC.decode().splitlines(keepends=True)
    assert nearby.matches == plain.matches and nearby.contexts and not nearby.contexts_partial
    assert not nearby.definitions
    for window in nearby.contexts:
        assert window["text"] == "".join(
            source_lines[window["start_line"] - 1 : window["end_line"]]
        )

    # A vanished continuation pool reruns lines, but must hydrate only its page.
    from server.code.app import grep

    first = await handle_code_grep(
        CodeGrepInput(
            org=org,
            namespace=ns,
            pattern="squashImpl",
            limit=1,
            include_body=True,
        )
    )
    assert first.next_cursor
    original = grep.definitions_for
    hydrated = []

    async def bodies(input, matches, budget, *, match_commits):
        hydrated.extend((row["path"], row["line"]) for row in matches)
        return await original(input, matches, budget, match_commits=match_commits)

    async def missing_pool(*args):
        return None

    monkeypatch.setattr(grep, "definitions_for", bodies)
    monkeypatch.setattr(grep, "_read_pool_settling", missing_pool)
    second = await handle_code_grep(
        CodeGrepInput(
            org=org,
            namespace=ns,
            pattern="squashImpl",
            limit=1,
            include_body=True,
            cursor=first.next_cursor,
        )
    )
    assert second.matches == rich.matches[1:2]
    assert hydrated == [(row["path"], row["line"]) for row in second.matches]
    assert not second.definitions_partial
    assert len(second.definitions) == 1


async def test_overloads_survive_engine_merge(code_env, ch_client) -> None:
    repo, org, ns = code_env
    await _ingest(repo, org, ns)
    ch_client.command("OPTIMIZE TABLE loom.code_symbols FINAL")
    rows = await repo.symbols_by_name(org, ns, "Squasher::insert")
    assert len(rows) == 2, "overload rows collapsed under RMT merge"


async def test_scip_tier_coexists_and_wins(code_env) -> None:
    from server.code.app.index.scip_delta import ScipDelta, apply_delta

    repo, org, ns = code_env
    await _ingest(repo, org, ns)

    delta = ScipDelta.model_validate(
        {
            "delta_version": 1,
            "commit": "d" * 40,
            "files": [
                {
                    "path": "src/S.cpp",
                    "symbols": [
                        {
                            "qualified_name": "DB::Squasher::flush",
                            "signature": "()",
                            "kind": "method",
                            "line_start": 5,
                            "line_end": 5,
                            "doc": "compiler tier",
                        }
                    ],
                    "edges": [
                        {
                            "edge_kind": "calls",
                            "from_qualified_name": "DB::Squasher::flush",
                            "from_signature": "()",
                            "to_qualified_name": "DB::Squasher::squashImpl",
                            "to_signature": "()",
                            "line": 5,
                        }
                    ],
                }
            ],
        }
    )
    stats = await apply_delta(repo, org, ns, delta, tier="clang")
    assert stats.symbols_new == 1 and stats.edges_new == 1

    rows = await repo.symbols_by_name(org, ns, "DB::Squasher::flush")
    tiers = {str(r["tier"]) for r in rows}
    # both tiers exist as rows; the read preference returns scip first
    assert "scip" in tiers
    assert str(rows[0]["tier"]) == "scip"

    # idempotent re-apply converges (no new rows)
    stats2 = await apply_delta(repo, org, ns, delta, tier="clang")
    assert stats2.symbols_new == 0 and stats2.edges_new == 0


async def test_scip_ingest_op_roundtrip(code_env, monkeypatch) -> None:
    from server.code.api.models_ingest import CodeScipIngestInput, CodeScipStatusInput
    from server.code.app.ingest import handle_code_scip_ingest, handle_code_scip_status
    from server.code.workers import scip_apply as code_scip_apply
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_org", org)
    monkeypatch.setattr(settings, "code_namespace", ns)

    payload = json.dumps(
        {
            "delta_version": 1,
            "commit": "e" * 40,
            "files": [
                {
                    "path": "src/T.cpp",
                    "symbols": [
                        {
                            "qualified_name": "DB::tOnly",
                            "signature": "()",
                            "kind": "function",
                            "line_start": 1,
                            "line_end": 3,
                        }
                    ],
                    "edges": [],
                }
            ],
            "deleted_files": [],
        }
    )
    bid = uuid.uuid4().hex
    half = len(payload) // 2
    r0 = await handle_code_scip_ingest(
        CodeScipIngestInput(
            org=org,
            namespace=ns,
            batch_id=bid,
            seq=0,
            total_parts=2,
            commit_sha="e" * 40,
            payload=payload[:half],
        )
    )
    assert not r0.complete
    r1 = await handle_code_scip_ingest(
        CodeScipIngestInput(
            org=org,
            namespace=ns,
            batch_id=bid,
            seq=1,
            total_parts=2,
            commit_sha="e" * 40,
            payload=payload[half:],
        )
    )
    assert r1.complete

    result = await code_scip_apply.run_pass()
    assert result.batches_applied >= 1, result.errors

    st = await handle_code_scip_status(CodeScipStatusInput(org=org, namespace=ns, batch_id=bid))
    assert st.status == "applied"
    rows = await repo.symbols_by_name(org, ns, "tOnly")
    assert rows and str(rows[0]["tier"]) == "scip"


async def test_read_ops_and_abstain(code_env, monkeypatch) -> None:
    from server.code.api.models_search import CodeSearchInput
    from server.code.api.models_symbol import CodeCallersInput, CodeSymbolInput
    from server.code.app import lead
    from server.code.app.search.handler import handle_code_search
    from server.code.app.symbol import handle_code_callers, handle_code_symbol
    from server.code.domain.units import _card_of, estimate_unit_tokens
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_org", org)
    monkeypatch.setattr(settings, "code_namespace", ns)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    await _ingest(repo, org, ns)

    # symbol-shaped -> exact route, zero embedding calls
    r = await handle_code_search(CodeSearchInput(org=org, namespace=ns, query="Squasher::flush"))
    assert r.route == "symbol_exact"
    assert r.retrieval_work["embedding_calls"] == 0
    assert r.results and r.results[0].symbol == "DB::Squasher::flush"

    # abstain fields present on the wire for hybrid queries
    r2 = await handle_code_search(
        CodeSearchInput(org=org, namespace=ns, query="terraform state locking dynamodb")
    )
    assert r2.abstain_code in {"", "no_match", "below_threshold", "low_calibrated_confidence"}
    assert r2.retrieval_risk in {"low", "medium", "high", "abstain"}
    assert r2.trace_run_id

    s = await handle_code_symbol(
        CodeSymbolInput(
            org=org,
            namespace=ns,
            name="DB::Squasher::flush",
            include_history=False,
            include_examples=False,
            include_lessons=False,
        )
    )
    assert s.definitions and s.definitions[0].body  # whole unit, not a window

    location = await handle_code_symbol(
        CodeSymbolInput(
            org=org,
            namespace=ns,
            name="DB::Squasher::flush",
            include_body=False,
            include_history=False,
            include_examples=False,
            include_lessons=False,
            include_relationships=False,
            lead=False,
        )
    )
    assert location.trace_run_id and location.ambiguous == s.ambiguous
    assert [(u.unit_id, u.pointer, u.body_hash) for u in location.definitions] == [
        (u.unit_id, u.pointer, u.body_hash) for u in s.definitions
    ]
    assert not {"hierarchy", "registrations", "documented_in"} & location.model_dump().keys()

    c = await handle_code_callers(
        CodeCallersInput(org=org, namespace=ns, name="DB::Squasher::squashImpl")
    )
    assert any(e.from_symbol == "DB::Squasher::flush" for e in c.edges)

    query = CodeSymbolInput(
        org=org,
        namespace=ns,
        name="DB::Squasher::squashImpl",
        include_history=False,
        include_lessons=False,
    )
    monkeypatch.setattr(lead, "wall_s", lambda *_args: 30.0)
    plain_response = await handle_code_symbol(query)
    plain = plain_response.definitions[0].examples
    # the definition leads with its caller, its coverage and its history
    (entry,) = plain_response.lead
    assert entry["symbol"] == "DB::Squasher::squashImpl"
    assert entry["callers"]["count"] >= 1
    assert any(row["caller"] == "DB::Squasher::flush" for row in entry["callers"]["top"])
    assert "verdict" in entry["tested"] and "prs" in entry["changed_by"]
    assert list(plain_response.model_dump())[0] == "lead"
    examples = await handle_code_symbol(query.model_copy(update={"example_context_lines": 2}))
    sites = examples.definitions[0].examples
    assert plain and [{k: v for k, v in site.items() if k != "context"} for site in sites] == plain
    site = next(site for site in sites if site["caller"] == "DB::Squasher::flush")
    context = site["context"]
    assert context["commit"] == "a" * 40
    assert context["start_line"] <= site["line"] <= context["end_line"]
    assert context["text"].splitlines()[site["line"] - context["start_line"]].strip() == (
        "void flush() { squashImpl(); }"
    )
    plain_definition = plain_response.definitions[0]
    budget = max(
        estimate_unit_tokens(plain_definition), estimate_unit_tokens(_card_of(plain_definition))
    )
    limited = await handle_code_symbol(
        query.model_copy(update={"example_context_lines": 2, "token_budget": budget})
    )
    assert limited.definitions[0].body == plain_definition.body
    assert limited.definitions[0].examples == plain


async def test_search_reads_a_traceback_from_the_report_sent_with_its_query(code_env) -> None:
    """A caller that searches with the opening of a bug report sends the whole text as
    `report`: the function of a frame pasted there is served directly after the first
    unit, and the query alone, one line with no frame, serves none."""
    from server.code.api.models_search import CodeSearchInput
    from server.code.app.search.handler import handle_code_search
    from server.embedding.fake import FakeNGramEmbedder
    from server.settings import settings

    repo, org, ns = code_env
    for i in range(5):
        source = (
            f"void retry_transport_{i}() {{\n"
            + "// retry operation after transient transport failure in connection pool\n" * 70
            + "}\n"
        ).encode()
        await _ingest(repo, org, ns, source=source, path=f"src/retry{i}.cpp")
    ledger = b"def settle(account):\n    return account.balance / account.count\n"
    await _ingest(repo, org, ns, source=ledger, path="pkg/ledger.py")

    query = "retry transient transport connection"
    request = CodeSearchInput(
        org=org,
        namespace=ns,
        query=query,
        top_k=5,
        token_budget=0,
        legs="lexical",
        fresh=True,
        include_lessons=False,
        deadline_ms=0,
        rerank="none",
        embedding_model=FakeNGramEmbedder(dim=settings.embedding_dim).model_name,
    )
    plain = await handle_code_search(request)
    assert not plain.abstain and "frame_definitions" not in plain.retrieval_work
    assert "pkg/ledger.py" not in [u.path for u in plain.results]

    report = (
        f"{query}\n\nTraceback (most recent call last):\n"
        '  File "/srv/app/pkg/ledger.py", line 2, in settle\n'
        "    return account.balance / account.count\n"
        "ZeroDivisionError: division by zero\n"
    )
    framed = await handle_code_search(request.model_copy(update={"report": report}))
    assert framed.retrieval_work["frame_definitions"] == 1
    first, second = framed.results[:2]
    assert first.path.startswith("src/retry")
    assert second.path == "pkg/ledger.py" and second.symbol.endswith("settle")


async def test_search_answers_a_path_inside_the_scope_of_the_request(code_env) -> None:
    """A path, a file name or a path:line serves the definitions of its live file, and only
    from the namespace asked: not another branch's or another org's copy of the file, not a
    file outside `path_prefix`, and none once the file is removed. A line in no definition
    serves its text, and a file the index knows only by its row abstains."""
    from server.code.api.models_search import CodeSearchInput
    from server.code.app.index.gitrepo import BlobTooLarge
    from server.code.app.index.ingest import record_oversize, tombstone_file
    from server.code.app.search.handler import handle_code_search
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    model = fake_model_name(settings.embedding_dim)
    app = b"class App:\n    def run(self):\n        return 1\n\n\ndef main():\n    return App().run()\n"
    path = "src/server/app.py"
    await _ingest(repo, org, ns, source=app, path=path)
    await _ingest(repo, org, ns, source=b"def tool():\n    return 2\n", path="tools/app.py")
    branch, other_org = f"{ns}-b", f"{org}-b"
    for scope in ((org, branch), (other_org, ns)):
        await _ingest(repo, *scope, source=b"def elsewhere():\n    return 3\n", path=path)

    async def search(query, *, namespace=ns, **fields):
        out = await handle_code_search(
            CodeSearchInput(
                org=org,
                namespace=namespace,
                query=query,
                fresh=True,
                include_lessons=False,
                embedding_model=model,
                **fields,
            )
        )
        return out, [(u.path, u.symbol.split("::")[-1]) for u in out.results]

    out, served = await search(path)
    assert served == [(path, "App"), (path, "run"), (path, "main")]
    assert out.route == "symbol_exact" and out.retrieval_work["embedding_calls"] == 0
    assert out.results[2].body == "def main():\n    return App().run()\n"
    assert (await search(f"{path}:3"))[1] == [(path, "run")]
    assert (await search("app.py"))[1] == [
        ("tools/app.py", "tool"),
        (path, "App"),
        (path, "run"),
        (path, "main"),
    ]
    shortlist, hits = await search("app.py", bodies="paths")
    assert hits == [("tools/app.py", "tool"), (path, "App")]
    assert all(u.elided and not u.body for u in shortlist.results)
    scoped, hits = await search("app.py", bodies="paths", path_prefix="src/")
    assert hits == [(path, "App")] and not scoped.next_cursor
    assert (await search("app.py", path_prefix="tools/"))[1] == [("tools/app.py", "tool")]
    assert (await search(path, namespace=branch))[1] == [(path, "elsewhere")]

    rules = b"import re\nimport sys\n\n\ndef words():\n    return re, sys\n"
    await _ingest(repo, org, ns, source=rules, path="src/rules.py")
    (unit,) = (await search("rules.py:2"))[0].results
    assert unit.start_line <= 2 <= unit.end_line and "import sys" in unit.body
    large = BlobTooLarge("src/large.py", 9, "0" * 40, 8, b"")
    await record_oversize(
        repo,
        org,
        ns,
        path="src/large.py",
        too_large=large,
        commit_sha="a" * 40,
        embedding_model=model,
    )
    out, served = await search("src/large.py")
    assert out.abstain_code == "no_match" and "no text" in out.abstain_reason and not served

    await tombstone_file(repo, org, ns, path=path, embedding_model=model)
    out, served = await search(path)
    assert out.route != "symbol_exact" and path not in {p for p, _ in served}
    assert (await search("app.py"))[1] == [("tools/app.py", "tool")]


async def test_the_cap_on_files_of_one_name_keeps_the_whole_path_and_the_prefix(code_env) -> None:
    repo, org, ns = code_env
    for path in ("a/x.py", "b/x.py", "x.py"):
        await _ingest(repo, org, ns, source=b"def f():\n    return 1\n", path=path)
    assert await repo.live_paths_named(org, ns, "x.py") == ["x.py", "a/x.py", "b/x.py"]
    assert await repo.live_paths_named(org, ns, "x.py", limit=1) == ["x.py"]
    assert await repo.live_paths_named(org, ns, "x.py", limit=1, prefix="b/") == ["b/x.py"]


async def test_symbol_reads_test_examples_with_the_definition(code_env, monkeypatch) -> None:
    from server.code.api.models_symbol import CodeSymbolInput
    from server.code.app.symbol import handle_code_symbol
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    await _ingest(repo, org, ns)
    call = "void test_work() { DB::doWork(); }"
    path = "test/test_work.cpp"
    await _ingest(repo, org, ns, source=(call + "\n").encode(), path=path)
    result = await handle_code_symbol(
        CodeSymbolInput(
            org=org,
            namespace=ns,
            name="DB::doWork",
            test_examples_only=True,
            example_context_lines=2,
            include_history=False,
            include_lessons=False,
        )
    )
    (definition,) = result.definitions
    assert definition.body.strip() == "void doWork() { }"
    (example,) = definition.examples
    assert example["path"] == path
    assert example["context"]["text"].strip() == call


async def test_edit_context_batches_definitions_and_their_tests(code_env, monkeypatch) -> None:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app.symbol import handle_code_edit_context
    from server.code.app.symbol import symbol as edit_handler
    from server.core.errors import ValidationError
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    await _ingest(repo, org, ns)
    call = "void test_work() { DB::doWork(); }"
    await _ingest(repo, org, ns, source=(call + "\n").encode(), path="tests/test_work.cpp")
    await _ingest(repo, org, ns, source=b"def helper():\n    return 42\n", path="src/second.py")
    dependency = {"namespace": "dependency", "verdict": "present", "path": "src/other.py"}

    async def dependency_lookup(input, _org, _ns):
        if input.name == "external_symbol":
            return [dependency], {"present": ["dependency"]}
        return [], {}

    monkeypatch.setattr(edit_handler, "_dependency_presence", dependency_lookup)
    names = [
        "DB::doWork",
        "src/S.cpp:DB::doWork",
        "src/second.py:helper",
        "missing_symbol",
        "DB::Squasher::insert",
        "DB::doWork",
        "external_symbol",
    ]
    query = CodeEditContextInput(org=org, namespace=ns, names=names, include_lessons=False)
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("loom.handlers")
    monkeypatch.setattr(trace, "get_tracer", lambda *_args, **_kw: tracer)
    with tracer.start_as_current_span("request"):
        result = await handle_code_edit_context(query)
    spans = exporter.get_finished_spans()
    root = next(span for span in spans if span.name == "request")
    children = [span for span in spans if span.name == "code.edit_context.target"]
    assert root.attributes["loom.code.route"] == "edit_context_named_batch"
    assert root.attributes["loom.code.results"] == 4
    assert root.attributes["loom.code.abstain"] is False
    assert any(span.attributes.get("loom.code.abstain") is True for span in children)
    assert [target.name for target in result.edit_targets] == names
    assert [target.status for target in result.edit_targets] == [
        "resolved",
        "resolved",
        "resolved",
        "not_found",
        "ambiguous",
        "resolved",
        "dependency",
    ]
    assert [target.definition_indices for target in result.edit_targets] == [
        [0],
        [0],
        [1],
        [],
        [2, 3],
        [0],
        [],
    ]
    assert len(result.definitions) == 4
    first, second = result.definitions[:2]
    assert first.body.strip() == "void doWork() { }"
    assert first.examples[0]["context"]["text"].strip() == call
    assert second.body.strip() == "def helper():\n    return 42"
    assert len({item.signature for item in result.definitions[2:]}) == 2
    assert result.edit_targets[0].trace_run_id
    assert result.edit_targets[-2].trace_run_id == result.edit_targets[0].trace_run_id
    assert result.edit_targets[-1].resolved_by == "dependency"
    assert result.edit_targets[-1].presence == [dependency]
    assert result.trace_run_id and result.trace_run_id != result.edit_targets[0].trace_run_id
    single = await handle_code_edit_context(
        query.model_copy(update={"name": names[0], "names": []})
    )
    assert "edit_targets" not in single.model_dump()
    with pytest.raises(ValidationError, match="cannot be combined"):
        await handle_code_edit_context(query.model_copy(update={"name": names[0]}))


async def test_edit_context_batch_places_a_method_two_classes_define(code_env, monkeypatch) -> None:
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app.symbol import handle_code_edit_context
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    reader = (
        b"class Reader:\n    def load(self):\n        return 'reader'\n\n\n"
        b"def open_reader():\n    return Reader()\n"
    )
    cache = b"class Cache:\n    def load(self):\n        return 'cache'\n"
    await _ingest(repo, org, ns, source=reader, path="pkg/io/reader.py")
    await _ingest(repo, org, ns, source=cache, path="lib/cache.py")
    query = CodeEditContextInput(
        org=org, namespace=ns, names=["load", "open_reader"], include_lessons=False
    )

    placed = await handle_code_edit_context(query)
    assert [unit.symbol for unit in placed.definitions] == [
        "pkg.io.reader::Reader::load",
        "pkg.io.reader::open_reader",
    ]
    assert placed.definitions[0].body.strip() == "def load(self):\n        return 'reader'"
    load = placed.edit_targets[0]
    assert (load.status, load.definition_indices, load.picked_by) == ("resolved", [0], "same_file")
    assert load.candidates == [
        {"path": "lib/cache.py", "qualified_name": "lib.cache::Cache::load", "start_line": 2}
    ]
    assert "picked_by" not in placed.edit_targets[1].model_dump()

    (other,) = load.candidates
    asked = await handle_code_edit_context(
        query.model_copy(update={"names": [f"{other['path']}:{other['start_line']}"]})
    )
    assert asked.definitions[0].body.strip() == "def load(self):\n        return 'cache'"

    for unplaced in (
        query.model_copy(update={"names": ["load"]}),
        query.model_copy(update={"names": [], "name": "load"}),
    ):
        every = await handle_code_edit_context(unplaced)
        assert {unit.symbol for unit in every.definitions} == {
            "pkg.io.reader::Reader::load",
            "lib.cache::Cache::load",
        }
        assert not every.candidates
        assert all(not target.candidates for target in every.edit_targets)


async def test_edit_context_reads_the_source_lines_a_diff_changes(code_env, monkeypatch) -> None:
    """A diff's changed lines are read where the index recorded a source language; a
    docs file the diff also changes takes no read."""
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app.symbol import handle_code_edit_context
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    reader = b"class Reader:\n    def load(self):\n        return 'reader'\n"
    await _ingest(repo, org, ns, source=reader, path="pkg/io/reader.py")
    diff = (
        "--- a/pkg/io/reader.py\n+++ b/pkg/io/reader.py\n@@ -3 +3 @@\n"
        "-        return 'reader'\n+        return 'cache'\n"
        "--- a/docs/guide.md\n+++ b/docs/guide.md\n@@ -1 +1 @@\n-old\n+new\n"
    )
    out = await handle_code_edit_context(
        CodeEditContextInput(org=org, namespace=ns, diff=diff, include_lessons=False)
    )
    assert [unit.symbol for unit in out.definitions] == ["pkg.io.reader::Reader::load"]
    assert [target.name for target in out.edit_targets] == ["pkg/io/reader.py:3"]
    assert "names_not_read" not in out.model_dump()


async def test_numbered_symbol_and_edit_follow_file_lines(code_env, monkeypatch) -> None:
    from server.code.api.models_symbol import CodeEditContextInput, CodeSymbolInput
    from server.code.app.symbol import handle_code_edit_context, handle_code_symbol
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    source = b"# file header\n\ndef total(items):\n    amount = sum(items)\n\n    return amount\n"
    await _ingest(repo, org, ns, source=source, path="src/cart.py")
    fields = dict(org=org, namespace=ns, name="src/cart.py:4", include_lessons=False)
    direct = await handle_code_symbol(
        CodeSymbolInput(**fields, lead=False, include_history=False, source_mode="numbered")
    )
    edit = await handle_code_edit_context(CodeEditContextInput(**fields, source_mode="numbered"))
    lines = source.decode().splitlines(keepends=True)
    for answer in (direct, edit):
        (unit,) = answer.definitions
        assert (unit.start_line, unit.end_line) == (3, 6)
        assert unit.body == "".join(f"{i}\t{lines[i - 1]}" for i in range(3, 7))


async def test_numbered_batch_compacts_current_compiler_overrides(code_env, monkeypatch):
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app.index.scip_delta import ScipDelta, apply_delta
    from server.code.app.symbol import handle_code_edit_context
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    path, head = "src/stores.cpp", "a" * 40
    source = b"""struct Store {
    virtual int count() { return 0; }
};
struct A: Store {
    int count() override { return 1; }
};
struct B: Store {
    int count() override { return 2; }
};
struct C: Store {
    int count() override { return 3; }
};
"""
    await _ingest(repo, org, ns, path=path, source=source, sha=head)
    await repo.set_state(org, ns, "git_head", head)
    names = ["Store::count", "A::count", "B::count", "C::count"]
    symbols = [
        dict(qualified_name=name, kind="method", signature="()", line_start=n, line_end=n)
        for name, n in zip(names, (2, 5, 8, 11), strict=True)
    ]
    edges = [
        dict(
            edge_kind="overrides",
            from_qualified_name=s["qualified_name"],
            from_signature="()",
            to_qualified_name=names[0],
            to_signature="()",
            line=s["line_start"],
        )
        for s in symbols[1:]
    ]
    delta = ScipDelta.model_validate(
        dict(commit=head, files=[dict(path=path, symbols=symbols, edges=edges)])
    )
    await apply_delta(repo, org, ns, delta, tier="clang")
    await repo.set_state(org, ns, "scip_commit", head)
    for count in [2, 3]:
        request = CodeEditContextInput(
            org=org,
            namespace=ns,
            names=names[1 : count + 1],
            source_mode="numbered",
            include_lessons=False,
            include_related_source=False,
        )
        units = (await handle_code_edit_context(request)).definitions
        assert [u.symbol for u in units] == request.names
        assert units[0].body.startswith("5\t    int count() override")
        for unit in units[1:]:
            assert bool(unit.body) == (count == 2)
            if count == 3:
                assert unit.elided and unit.signature and unit.next


async def test_edit_context_batch_returns_shared_member_source_at_its_revision(
    code_env, monkeypatch
) -> None:
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app.symbol import handle_code_edit_context
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    member_path = "src/options.py"
    member = b'class Options:\n    @property\n    def label(self):\n        return "one"\n'
    caller_path = "src/handlers.py"
    callers = (
        b"from .options import Options\n\n"
        b"def first(options: Options):\n    return options.label\n\n"
        b"def second(options: Options):\n    return options.label.upper()\n"
    )
    await _ingest(repo, org, ns, source=member, path=member_path)
    await _ingest(repo, org, ns, source=callers, path=caller_path)
    names = [f"{caller_path}:first", f"{caller_path}:second"]
    request = CodeEditContextInput(org=org, namespace=ns, names=names, include_lessons=False)
    result = await handle_code_edit_context(request)
    assert result.read_sources is not None
    (source,) = result.read_sources
    assert source.path == member_path
    assert source.qualified_name == "src.options::Options::label"
    assert source.commit == "a" * 40
    assert source.body.strip() == 'def label(self):\n        return "one"'
    assert [(site.path, site.line) for site in source.sites] == [(caller_path, 4), (caller_path, 7)]

    single = request.model_copy(update={"name": names[0], "names": []})
    single_result = await handle_code_edit_context(single)
    one_name = await handle_code_edit_context(request.model_copy(update={"names": names[:1]}))
    assert single_result.read_sources == one_name.read_sources
    assert single_result.read_sources == [source.model_copy(update={"sites": source.sites[:1]})]
    assert "edit_targets" not in single_result.model_dump()

    for lookup, full in ((request, result), (single, single_result)):
        focused = await handle_code_edit_context(
            lookup.model_copy(update={"include_related_source": False})
        )
        assert focused.definitions == full.definitions
        assert "read_sources" not in focused.model_dump()

    explicit = await handle_code_edit_context(
        request.model_copy(update={"names": [*names, f"{member_path}:Options.label"]})
    )
    assert source.qualified_name in {unit.symbol for unit in explicit.definitions}
    assert "read_sources" not in explicit.model_dump()

    await _ingest(
        repo, org, ns, source=member.replace(b"one", b"two"), sha="b" * 40, path=member_path
    )
    stale = await handle_code_edit_context(request)
    assert len(stale.definitions) == 2
    assert "read_sources" not in stale.model_dump()
    assert "read_sources" not in (await handle_code_edit_context(single)).model_dump()


@pytest.mark.parametrize(
    "clue_shape",
    [
        "declarations",
        "mixed",
        "one_declaration",
        "missing",
        "one_plus_missing",
        "same_hits",
        "stripped",
        "mixed_preview",
        "multiline",
    ],
)
async def test_edit_context_reads_verified_declarations_across_files(
    code_env, monkeypatch, clue_shape
) -> None:
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app.symbol import symbol
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    traces = []
    monkeypatch.setattr(symbol, "schedule_code_trace", lambda **row: traces.append(row))
    sources = {
        "src/alpha.py": b"def submit(value):\n    result = value + 1\n    return result\n",
        "src/beta.py": b"def submit(value):\n    result = value * 2\n    return result\n",
        "src/gamma.py": b"def handle(value):\n    return value - 1\n",
    }
    if clue_shape == "mixed_preview":
        sources["src/alpha.py"] = b'def submit(value="    def other("):\n    return value\n'
    for path, body in sources.items():
        await _ingest(repo, org, ns, source=body, path=path)
    clues = ["def submit(", "def handle("]
    candidate_paths = set(sources)
    if clue_shape == "mixed":
        path = "src/delta.py"
        await _ingest(repo, org, ns, source=b"def other(result):\n    return result\n", path=path)
        clues.append("return result")
        candidate_paths.add(path)
    elif clue_shape == "one_declaration":
        clues[0] = "return result"
    elif clue_shape == "missing":
        clues.append("def removed(")
    elif clue_shape in {"stripped", "mixed_preview"}:
        path = "src/delta.py"
        await _ingest(
            repo,
            org,
            ns,
            source=b"class Handler:\n    def other(self):\n        return 1\n",
            path=path,
        )
        if clue_shape == "mixed_preview":
            clues = ["    def other(", "def handle(", "def removed("]
            candidate_paths.remove("src/beta.py")
        else:
            clues.append("    def other(")
        candidate_paths.add(path)
    elif clue_shape in {"one_plus_missing", "same_hits"}:
        clues[1] = "def removed("
        if clue_shape == "same_hits":
            clues.append("def submit")
        candidate_paths.remove("src/gamma.py")
    elif clue_shape == "multiline":
        await _ingest(
            repo,
            org,
            ns,
            source=b"def other(\n    value,\n):\n    return value\n",
            path="src/delta.py",
        )
        clues.append("def other(\n    value")
    result = await symbol.handle_code_edit_context(
        CodeEditContextInput(org=org, namespace=ns, clues=clues, include_lessons=False)
    )
    assert result.ambiguous
    assert {candidate["path"] for candidate in result.candidates} == candidate_paths
    if clue_shape in {
        "one_declaration",
        "one_plus_missing",
        "same_hits",
        "stripped",
        "mixed_preview",
        "multiline",
    }:
        assert result.definitions == []
        return
    assert {unit.path: unit.body.encode().rstrip(b"\n") for unit in result.definitions} == {
        path: body.rstrip(b"\n") for path, body in sources.items()
    }
    assert [target.name for target in result.edit_targets] == [f"{path}:1" for path in sources]
    assert all(target.status == "resolved" for target in result.edit_targets)
    assert result.trace_run_id and result.trace_run_id not in {
        target.trace_run_id for target in result.edit_targets
    }
    root = next(trace for trace in traces if trace["route"] == "edit_context_declaration_batch")
    assert "declarations" in root["stage_ms"]


@pytest.mark.parametrize("older_site_line", [None, 3, 20])
async def test_edit_context_prefers_distinct_test_source_windows(
    code_env, monkeypatch, older_site_line
) -> None:
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app.symbol import handle_code_edit_context
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    await _ingest(repo, org, ns)
    path = "tests/test_examples.cpp"
    source = (
        b"void test_first() {\n    DB::doWork();\n    DB::doWork();\n}\n"
        + b"\n" * 30
        + b"void test_second() { DB::doWork(); }\n"
        + b"\n" * 30
        + b"void test_third() { DB::doWork(); }\n"
    )
    await _ingest(repo, org, ns, source=source, path=path)
    if older_site_line is not None:
        repo_type = type(repo)
        read_edges = repo_type.edges_for_symbols

        async def with_older_site(self, *args, **kwargs):
            edges = await read_edges(self, *args, **kwargs)
            if kwargs.get("tests_only"):
                after_line = 3 if older_site_line == 3 else 35
                index, adjacent = next(
                    (i, row)
                    for i, row in enumerate(edges)
                    if row["path"] == path and row["line"] == after_line
                )
                edges.insert(
                    index + 1, {**adjacent, "line": older_site_line, "indexed_commit": "b" * 40}
                )
            return edges

        monkeypatch.setattr(repo_type, "edges_for_symbols", with_older_site)
    response = await handle_code_edit_context(
        CodeEditContextInput(org=org, namespace=ns, name="DB::doWork", include_lessons=False)
    )
    (definition,) = response.definitions
    assert [(site["path"], site["line"]) for site in definition.examples] == [
        (path, 2),
        (path, 35),
        (path, 66),
    ]
    assert all(site["context"]["commit"] == "a" * 40 for site in definition.examples)
    assert "DB::doWork();\n    DB::doWork();" in definition.examples[0]["context"]["text"]


@pytest.mark.parametrize(
    "case",
    [
        "indirect",
        "crowded",
        "long_caller",
        "wide_caller",
        "fixture",
        "different_test_revision",
        "different_caller_revision",
        "direct",
    ],
)
async def test_edit_context_reads_tests_through_a_verified_caller(code_env, monkeypatch, case):
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app.symbol import handle_code_edit_context
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    source_path = "src/sample.py"
    await _ingest(repo, org, ns, source=b"def value():\n    return 7\n", path=source_path)
    caller_path = "src/action.py"
    caller_source = b"from src.sample import value\n\n"
    if case == "crowded":
        caller_source += b"def unrelated():\n" + b"    value()\n" * 12 + b"\n"
    caller_source += b"def run():\n"
    if case == "long_caller":
        caller_source += b"    prepare()\n" * 24
    if case == "wide_caller":
        caller_source += (b'    prepare("' + b"value" * 160 + b'")\n') * 12
    caller_source += b"    return value()\n"
    await _ingest(
        repo,
        org,
        ns,
        source=caller_source,
        path=caller_path,
        sha="b" * 40 if case == "different_caller_revision" else "a" * 40,
    )
    path = "tests/test_action.py"
    tests = b"from src.action import run\nfrom src.sample import value\n\ndef test_action():\n    assert run() == 7\n"
    if case == "fixture":
        path = "tests/fixtures/fake_app.py"
        tests = tests.replace(b"def test_action():", b"def sample_setup():")
    if case == "direct":
        tests += b"\ndef test_value():\n    assert value() == 7\n"
    await _ingest(
        repo,
        org,
        ns,
        source=tests,
        path=path,
        sha="b" * 40 if case == "different_test_revision" else "a" * 40,
    )

    response = await handle_code_edit_context(
        CodeEditContextInput(
            org=org, namespace=ns, name=f"{source_path}:value", include_lessons=False
        )
    )
    (definition,) = response.definitions
    if case in {"fixture", "different_test_revision", "different_caller_revision"}:
        assert definition.examples == []
        return
    (example,) = definition.examples
    assert example["path"] == path
    assert example["context"]["commit"] == "a" * 40
    if case == "direct":
        assert example["line"] == 8
        assert "via" not in example
    else:
        assert example["line"] == 5
        assert example["evidence"] == "indirect_call"
        line = caller_source.splitlines().index(b"    return value()") + 1
        via = example["via"]
        assert {key: value for key, value in via.items() if key != "context"} == {
            "symbol": "src.action::run",
            "path": caller_path,
            "line": line,
        }
        context = example["context"]
        lines = tests.decode().splitlines(keepends=True)
        assert context["text"] == "".join(lines[context["start_line"] - 1 : context["end_line"]])
        if case in {"long_caller", "wide_caller"}:
            assert "context" not in via
        if case != "indirect":
            return
        caller_context = via["context"]
        assert (caller_context["start_line"], caller_context["end_line"]) == (line - 1, line)
        assert caller_context["commit"] == "a" * 40
        assert caller_context["text"].rstrip("\n") == "def run():\n    return value()"
        batch = await handle_code_edit_context(
            CodeEditContextInput(
                org=org,
                namespace=ns,
                names=[f"{source_path}:value", f"{caller_path}:run"],
                include_lessons=False,
            )
        )
        assert batch.definitions[1].body == caller_context["text"]
        assert "context" not in batch.definitions[0].examples[0]["via"]


async def test_gate_names_the_test_file_named_after_the_edited_module(
    code_env, monkeypatch
) -> None:
    """`tests/test_sample.py` calls nothing of `src/sample.py` and `tests/test_views.py`
    calls its function: the file named after the module is still the first row, read from
    the file table, and the call chain's file follows."""
    from server.code.api.models_testing import CodeTestGateInput
    from server.code.app.symbol.gate import handle_code_test_gate
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    await _ingest(repo, org, ns, source=b"def value():\n    return 7\n", path="src/sample.py")
    await _ingest(
        repo, org, ns, source=b"def test_nothing():\n    assert True\n", path="tests/test_sample.py"
    )
    views = b"from src.sample import value\n\ndef test_page():\n    assert value() == 7\n"
    await _ingest(repo, org, ns, source=views, path="tests/test_views.py")

    out = await handle_code_test_gate(
        CodeTestGateInput(org=org, namespace=ns, files=["src/sample.py"])
    )
    assert [(t["test_path"], t["why"], t.get("named_for", "")) for t in out.tests] == [
        ("tests/test_sample.py", "stem_partner", "src/sample.py"),
        ("tests/test_views.py", "static_call", ""),
    ]
    assert out.tests[0]["evidence"] == "named after src/sample.py"
    assert (out.tests_total, out.tests_unnamed, out.unlinked) == (2, 0, [])


_AT_FILES = {
    "src/sample.py": b"def value():\n    return 7\n",
    "tests/test_views.py": b"from src.sample import value\n\ndef test_page():\n"
    b"    assert value() == 7\n",
}
# The regression test a later fix added: the head holds it, the older commit does not.
_AT_LATER = {
    "tests/test_later.py": b"from src.sample import value\n\ndef test_regression():\n"
    b"    assert value() == 7\n"
}


def _two_commit_mirror(monkeypatch, tmp_path, first=_AT_FILES, later=_AT_LATER) -> tuple[str, str]:
    """(old, head): a repository whose head applies `later` to `first` (a None source
    removes the file), served as the namespace's mirror."""
    import subprocess

    from server.code.app import at_commit
    from server.code.app.index import mirrors
    from tests.unit.code_fixtures import repo_config

    empty = tmp_path / "gitconfig"
    empty.write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    wt = tmp_path / "w"

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(wt), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    wt.mkdir()
    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")
    commits = []
    for batch in (first, later):
        for path, source in batch.items():
            if source is None:
                (wt / path).unlink()
                continue
            (wt / path).parent.mkdir(parents=True, exist_ok=True)
            (wt / path).write_bytes(source)
        git("add", ".")
        git("commit", "-q", "-m", "x")
        commits.append(git("rev-parse", "HEAD"))

    entry = repo_config(git_dir=str(wt / ".git"), git_remote="https://github.com/o/r.git")

    async def served(cfg, *, op="", head=""):
        assert head == commits[1], head  # the indexed head: what a mirror lacking it fetches
        return cfg.git_dir, ""

    monkeypatch.setattr(mirrors, "history_dir", served)
    monkeypatch.setattr(at_commit, "repo_for_namespace", lambda org, ns: entry)
    return commits[0], commits[1]


async def test_gate_at_an_older_commit_leaves_out_a_test_added_after_it(
    code_env, monkeypatch, tmp_path
) -> None:
    """The index holds the head's rows, where a later fix's test calls the edited function
    too. At the older commit the mirror does not hold that test's file, so the gate leaves
    it out and says the links are the head's. A test map row a coverage run wrote, for a
    file both commits hold, counts at the head and not at the older commit."""
    from server.code.api.models_testing import CodeTestGateInput
    from server.code.app.symbol.gate import handle_code_test_gate
    from server.code.store.index.rows import build_row
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    measured = "tests/test_measured.py"  # in both commits; only the coverage row links it
    first = {**_AT_FILES, measured: b"def test_nothing():\n    pass\n"}
    old, head = _two_commit_mirror(monkeypatch, tmp_path, first)
    for path, source in {**_AT_FILES, **_AT_LATER}.items():
        await _ingest(repo, org, ns, source=source, sha=head, path=path)
    await repo.set_state(org, ns, "git_head", head)
    row = build_row(
        "code_test_map",
        org=org,
        namespace=ns,
        src_path="src/sample.py",
        method="coverage",
        test_path=measured,
        confidence=0.9,
        evidence="{}",
    )
    await repo.insert_rows("code_test_map", [row])

    now = await handle_code_test_gate(
        CodeTestGateInput(org=org, namespace=ns, files=["src/sample.py"])
    )
    assert [(t["test_path"], t["why"]) for t in now.tests] == [
        ("tests/test_later.py", "static_call"),
        ("tests/test_views.py", "static_call"),
        (measured, "test_map"),
    ]
    out = await handle_code_test_gate(
        CodeTestGateInput(org=org, namespace=ns, files=["src/sample.py"], at_commit=old)
    )
    # the mirror holds `measured` at the commit: the read itself leaves the row out
    assert [(t["test_path"], t["why"]) for t in out.tests] == [
        ("tests/test_views.py", "static_call")
    ]
    assert "changed_since_at" not in out.tests[0]
    assert out.at_commit == {"sha": old, "head": head, "dropped": 1}
    assert "head_links" in out.causes and out.epistemic == "lower_bound"


async def test_tests_for_at_an_older_commit_leaves_out_a_test_added_after_it(
    code_env, monkeypatch, tmp_path
) -> None:
    """Both test files carry the asked facet in the head's rows; at the older commit the
    later one is left out and `total` counts the one the commit held."""
    from server.code.api.models_testing import CodeTestsForInput
    from server.code.app.coverage import handle_code_tests_for
    from server.code.store.index import build_row
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    old, head = _two_commit_mirror(monkeypatch, tmp_path)
    rows = [
        build_row(
            "code_test_facets",
            org=org,
            namespace=ns,
            facet_kind="setting",
            name="dialect",
            path=path,
            ordinal=1,
            line=3,
            indexed_commit=head,
        )
        for path in ("tests/test_later.py", "tests/test_views.py")
    ]
    await repo.insert_rows("code_test_facets", rows)
    await repo.set_state(org, ns, "git_head", head)
    asked = [{"kind": "setting", "name": "dialect"}]

    now = await handle_code_tests_for(CodeTestsForInput(org=org, namespace=ns, facets=asked))
    assert [t["path"] for t in now.tests] == ["tests/test_later.py", "tests/test_views.py"]
    out = await handle_code_tests_for(
        CodeTestsForInput(org=org, namespace=ns, facets=asked, at_commit=old)
    )
    assert [t["path"] for t in out.tests] == ["tests/test_views.py"]
    assert "changed_since_at" not in out.tests[0]
    assert out.total == 1 and out.at_commit == {"sha": old, "head": head, "dropped": 1}


_JOBS = b"def first():\n    return 1\n\n\ndef second():\n    return 2\n"


async def test_edit_context_reads_names_at_an_older_commit_at_the_head(
    code_env, monkeypatch, tmp_path
) -> None:
    """Since the older commit the file was renamed and two lines were added at its top:
    a line and a symbol named at the commit answer the head's definitions, under the
    caller's names, and the block lists where the head reads them."""
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app.symbol import handle_code_edit_context
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    renamed = {"src/jobs.py": None, "src/tasks.py": b"import os\n\n" + _JOBS}
    old, head = _two_commit_mirror(monkeypatch, tmp_path, {"src/jobs.py": _JOBS}, renamed)
    await _ingest(repo, org, ns, source=renamed["src/tasks.py"], sha=head, path="src/tasks.py")
    await repo.set_state(org, ns, "git_head", head)
    names = ["src/jobs.py:6", "src/jobs.py:first"]
    query = CodeEditContextInput(
        org=org, namespace=ns, names=names, at_commit=old, include_lessons=False
    )

    out = await handle_code_edit_context(query)
    assert [(t.name, t.status) for t in out.edit_targets] == [
        (names[0], "resolved"),
        (names[1], "resolved"),
    ]
    bodies = [out.definitions[t.definition_indices[0]].body.strip() for t in out.edit_targets]
    assert bodies == ["def second():\n    return 2", "def first():\n    return 1"]
    wire = out.model_dump(mode="json")
    assert wire["at_commit"] == {
        "sha": old,
        "head": head,
        "names": [
            {"name": names[0], "at_head": "src/tasks.py:8", "line_changed_since_at": False},
            {"name": names[1], "at_head": "src/tasks.py:first", "line_changed_since_at": False},
        ],
    }
    now = await handle_code_edit_context(query.model_copy(update={"at_commit": ""}))
    assert [t.status for t in now.edit_targets] == ["not_found", "not_found"]
    assert "at_commit" not in now.model_dump(mode="json")


async def test_the_lead_at_an_older_commit_leaves_out_a_caller_and_test_added_after_it(
    code_env, monkeypatch, tmp_path
) -> None:
    """The head's rows hold a later fix's test, which calls the definition too, and the
    fix's PR. Read as of the older commit, the lead's callers, tests and PRs leave them out
    and count them; a PR is the commit's by ancestry, whatever its merge time."""
    from datetime import datetime

    from server.code.api.models_symbol import CodeSymbolInput
    from server.code.app import lead
    from server.code.app.symbol import handle_code_symbol
    from server.code.store.index.rows import pr_history_row
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(lead, "wall_s", lambda *_args: 30.0)
    old, head = _two_commit_mirror(monkeypatch, tmp_path)
    for path, source in {**_AT_FILES, **_AT_LATER}.items():
        await _ingest(repo, org, ns, source=source, sha=head, path=path)
    await repo.set_state(org, ns, "git_head", head)
    merged = datetime(2026, 11, 1, 12)
    prs = [
        pr_history_row(
            org=org,
            namespace=ns,
            pr_number=number,
            title=f"Change value ({number})",
            body_excerpt="",
            author="t",
            files=["src/sample.py"],
            merged_at=merged,
            opened_at=merged,
            merge_commit_sha=sha,
        )
        for number, sha in ((1, old), (2, head))
    ]
    await repo.insert_rows("code_pr_history", prs)
    query = CodeSymbolInput(
        org=org, namespace=ns, name="value", include_history=False, include_lessons=False
    )

    (now,) = (await handle_code_symbol(query)).lead
    assert "tests/test_later.py" in {row["path"] for row in now["callers"]["top"]}
    assert "at_commit" not in now and "dropped" not in now["callers"]
    (then,) = (await handle_code_symbol(query.model_copy(update={"at_commit": old}))).lead
    assert then["at_commit"] == {"sha": old, "head": head}
    assert {row["path"] for row in then["callers"]["top"]} == {"tests/test_views.py"}
    assert then["callers"]["count"] == now["callers"]["count"] - 1
    assert then["callers"]["dropped"] == 1
    # the test the commit held still names the definition: its verdict stands
    assert then["tested"] == {
        "verdict": "covered_by",
        "tests": now["tested"]["tests"] - 1,
        "strongest_tier": "exact_scoped",
        "top": [{"test_path": "tests/test_views.py", "tier": "exact_scoped"}],
        "dropped": 1,
    }
    assert now["changed_by"]["prs"] == 2
    assert (then["changed_by"]["prs"], then["changed_by"]["dropped"]) == (1, 1)
    assert [row["pr_number"] for row in then["changed_by"]["top"]] == [1]


@pytest.mark.parametrize(
    "case", ["current", "stale", "compiled_other_receiver", "compiled_other_pair"]
)
async def test_edit_context_labels_unresolved_repeated_test_calls(code_env, monkeypatch, case):
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app.symbol import handle_code_edit_context
    from server.code.store.index import build_row
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    revision = "a" * 40
    source_path = "src/counter.py"
    await _ingest(
        repo,
        org,
        ns,
        path=source_path,
        source=(
            b"def apply(item, scale):\n    return item * scale\n\n"
            b"class Counter:\n    def submit(self, item, scale):\n"
            b"        return apply(item, scale)\n\n"
            b"class StubCounter:\n    def submit(self, item, scale):\n        return None\n"
        ),
    )
    unrelated = "src/unrelated.py"
    await _ingest(
        repo, org, ns, path=unrelated, source=b"def other(client, item):\n    client.submit(item)\n"
    )
    path = "tests/test_counter.py"
    tests = (
        b"def test_repeated_item(client, other, first, second, item):\n"
        b"    client.submit(first, scale=1)\n    client.submit(second, scale=2)\n"
        + b"\n" * 10
        + b"    client.submit(item, scale=1)\n    client.submit(item, scale=2)\n"
    )
    repeated = len(tests.splitlines()) - 1
    expected_lines = {2, 3, repeated, repeated + 1}
    if case == "compiled_other_pair":
        tests += b"    other.submit(item, scale=3)\n    other.submit(item, scale=4)\n"
        expected_lines.update({repeated + 2, repeated + 3})
    await _ingest(
        repo, org, ns, path=path, source=tests, sha="b" * 40 if case == "stale" else revision
    )
    assert (await repo.live_call_misses_for_names(org, ns, ["submit"], limit=1))[0][
        "path"
    ] == unrelated
    assert (await repo.live_call_misses_for_names(org, ns, ["submit"], limit=1, paths=[path]))[0][
        "path"
    ] == path
    declines = await repo.live_call_misses_for_names(org, ns, ["submit"], paths=[path])
    assert {row["line"] for row in declines} == expected_lines
    if case.startswith("compiled_"):
        target = (await repo.symbols_by_name(org, ns, "src.counter::StubCounter::submit"))[0]
        await repo.insert_rows(
            "code_edges",
            [
                build_row(
                    "code_edges",
                    org=org,
                    namespace=ns,
                    tier="scip",
                    edge_kind="calls",
                    path=path,
                    line=site["line"],
                    from_symbol_id=site["from_symbol_id"],
                    from_qualified_name=site["from_qualified_name"],
                    to_symbol_id=target["symbol_id"],
                    to_qualified_name=target["qualified_name"],
                    confidence=1.0,
                    indexed_commit=revision,
                )
                for site in declines
                if site["line"] in (repeated, repeated + 1)
            ],
        )
    response = await handle_code_edit_context(
        CodeEditContextInput(
            org=org, namespace=ns, name=f"{source_path}:apply", include_lessons=False
        )
    )
    (definition,) = response.definitions
    if case in {"stale", "compiled_other_receiver"}:
        assert definition.examples == []
        return
    (example,) = definition.examples
    assert (example["path"], example["line"], example["evidence"]) == (
        path,
        repeated + 2 if case == "compiled_other_pair" else repeated,
        "name_reference",
    )
    assert example["via"] == {
        "symbol": "src.counter::Counter::submit",
        "path": source_path,
        "line": 6,
    }
    assert example["context"]["commit"] == revision
    expected_text = (
        "other.submit(item, scale=4)"
        if case == "compiled_other_pair"
        else "client.submit(item, scale=2)"
    )
    assert expected_text in example["context"]["text"]


async def test_edit_context_does_not_attach_indirect_example_to_an_overload(
    code_env, monkeypatch
) -> None:
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app.index.scip_delta import ScipDelta, apply_delta
    from server.code.app.symbol import handle_code_edit_context
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    files = {
        "src/a.cpp": b"#define DECLARE_VALUE(T) T value(T n) { return n; }\nnamespace DB {\nDECLARE_VALUE(int)\n}\n",
        "src/b.cpp": b"namespace DB {\ndouble value(double n) { return n; }\ndouble run() { return value(2.0); }\n}\n",
        "tests/test_b.cpp": b"void test_run() { DB::run(); }\n",
    }
    for path, source in files.items():
        await _ingest(repo, org, ns, source=source, path=path)
    delta = ScipDelta.model_validate(
        {
            "delta_version": 1,
            "commit": "a" * 40,
            "files": [
                {
                    "path": "src/a.cpp",
                    "symbols": [
                        {
                            "qualified_name": "DB::value",
                            "signature": "(int)",
                            "kind": "function",
                            "line_start": 3,
                            "line_end": 3,
                        }
                    ],
                    "edges": [],
                },
                {
                    "path": "tests/test_b.cpp",
                    "symbols": [],
                    "edges": [
                        {
                            "from_qualified_name": "test_run",
                            "from_signature": "()",
                            "to_qualified_name": "DB::run",
                            "to_signature": "()",
                            "edge_kind": "calls",
                            "line": 1,
                        }
                    ],
                },
            ],
        }
    )
    await apply_delta(repo, org, ns, delta, tier="clang")

    result = await handle_code_edit_context(
        CodeEditContextInput(org=org, namespace=ns, name="DB::value", include_lessons=False)
    )
    assert result.ambiguous
    assert {d.path for d in result.definitions} == {"src/a.cpp", "src/b.cpp"}
    assert all(not definition.examples for definition in result.definitions)


async def test_symbol_reads_a_test_that_passes_a_class_to_a_decorator(
    code_env, monkeypatch
) -> None:
    from server.code.api.models_symbol import CodeEditContextInput, CodeSymbolInput
    from server.code.app.symbol import handle_code_edit_context, handle_code_symbol
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    await _ingest(
        repo,
        org,
        ns,
        source=(
            b"class EntryPoint:\n    def run(self):\n"
            b"        self.seen = self.payload.value\n        return 'ok'\n"
        ),
        path="src/cli.py",
    )
    path = "tests/test_cli.py"
    source = b"from src.cli import EntryPoint\n\ndef test_entrypoint():\n    @register(cls=EntryPoint)\n    def cli():\n        pass\n"
    await _ingest(repo, org, ns, source=source, path=path)
    response = await handle_code_symbol(
        CodeSymbolInput(
            org=org,
            namespace=ns,
            name="src/cli.py:EntryPoint",
            test_examples_only=True,
            example_context_lines=2,
            include_history=False,
            include_lessons=False,
        )
    )
    (example,) = response.definitions[0].examples
    assert (example["path"], example["line"], example["evidence"]) == (path, 4, "name_reference")
    assert example["context"]["commit"] == "a" * 40
    assert "@register(cls=EntryPoint)" in example["context"]["text"]
    edit = await handle_code_edit_context(
        CodeEditContextInput(
            org=org, namespace=ns, name="src/cli.py:EntryPoint", include_lessons=False
        )
    )
    assert edit.definitions[0].body == response.definitions[0].body
    (bundled,) = edit.definitions[0].examples
    assert bundled["context"]["commit"] == "a" * 40
    assert "@register(cls=EntryPoint)" in bundled["context"]["text"]
    method = await handle_code_edit_context(
        CodeEditContextInput(
            org=org, namespace=ns, name="src/cli.py:EntryPoint.run", include_lessons=False
        )
    )
    (member,) = method.definitions
    assert "def run(self)" in member.body
    assert "class EntryPoint" not in member.body
    (related,) = member.examples
    assert related["owner_symbol"] == edit.definitions[0].symbol
    assert related["context"] == bundled["context"]
    location = await handle_code_edit_context(
        CodeEditContextInput(
            org=org, namespace=ns, name=f"src/cli.py:{member.start_line + 1}", include_lessons=False
        )
    )
    (located,) = location.definitions
    assert located.body == member.body
    assert located.examples == member.examples
    clue = await handle_code_edit_context(
        CodeEditContextInput(
            org=org, namespace=ns, name="src/cli.py", clues=["return 'ok'"], include_lessons=False
        )
    )
    (matched,) = clue.definitions
    assert clue.resolved_by == "file_clues"
    assert matched.body == member.body
    assert matched.examples == member.examples
    inferred = await handle_code_edit_context(
        CodeEditContextInput(org=org, namespace=ns, clues=["return 'ok'"], include_lessons=False)
    )
    assert inferred.resolved_by == "repository_clues"
    assert inferred.definitions == clue.definitions
    recovered = await handle_code_edit_context(
        CodeEditContextInput(
            org=org, namespace=ns, clues=["decode(self.payload.value)"], include_lessons=False
        )
    )
    assert recovered.resolved_by == "repository_argument"
    assert recovered.definitions == clue.definitions
    scoped = await handle_code_edit_context(
        CodeEditContextInput(
            org=org,
            namespace=ns,
            name="src/cli.py",
            clues=["decode(self.payload.value)"],
            include_lessons=False,
        )
    )
    assert scoped.resolved_by == "file_argument"
    assert scoped.definitions == recovered.definitions
    await _ingest(
        repo,
        org,
        ns,
        path="src/worker.py",
        source=b"def run(self):\n    return 'ok' if self.payload.value_extra else ''\n",
    )
    near_miss = await handle_code_edit_context(
        CodeEditContextInput(
            org=org,
            namespace=ns,
            name="src/worker.py",
            clues=["decode(self.payload.value)"],
            include_lessons=False,
        )
    )
    assert not near_miss.definitions and not near_miss.candidates
    competing_files = await handle_code_edit_context(
        CodeEditContextInput(org=org, namespace=ns, clues=["return 'ok'"], include_lessons=False)
    )
    assert not competing_files.definitions and competing_files.ambiguous
    assert {candidate["path"] for candidate in competing_files.candidates} == {
        "src/cli.py",
        "src/worker.py",
    }
    missing = await handle_code_edit_context(
        CodeEditContextInput(
            org=org,
            namespace=ns,
            name="src/cli.py",
            clues=["not in this file"],
        )
    )
    assert not missing.definitions and not missing.candidates
    await _ingest(
        repo,
        org,
        ns,
        path="src/other.py",
        source=b"def first():\n    return 'same'\n\ndef second():\n    return 'same'\n",
    )
    ambiguous = await handle_code_edit_context(
        CodeEditContextInput(org=org, namespace=ns, name="src/other.py", clues=["return 'same'"])
    )
    assert not ambiguous.definitions and ambiguous.ambiguous
    assert {c["qualified_name"] for c in ambiguous.candidates} == {
        "src.other::first",
        "src.other::second",
    }
    tied = await handle_code_edit_context(
        CodeEditContextInput(org=org, namespace=ns, name="src/other.py", clues=["return", "'same'"])
    )
    assert not tied.definitions and tied.ambiguous
    assert tied.candidates == ambiguous.candidates


@pytest.mark.parametrize(
    ("clues", "symbol"),
    [
        (["def mount(self, app", "name_prefix", "self._children"], "mount"),
        (["def mount_child(self", "_children.append(", "self._children"], "mount_child"),
    ],
)
async def test_edit_clues_choose_definition_that_covers_every_fragment(
    code_env, monkeypatch, clues: list[str], symbol: str
) -> None:
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app.symbol import handle_code_edit_context
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    path = "src/entry.py"
    await _ingest(
        repo,
        org,
        ns,
        path=path,
        source=b"""class Setup:
    def prepare(self, name_prefix):
        return name_prefix

class Entry:
    def __init__(self):
        self._children = []

    def mount_child(self, child):
        self._children.append(child)

    def mount(self, app):
        name_prefix = app.prefix
        return (name_prefix, self._children)
""",
    )
    result = await handle_code_edit_context(
        CodeEditContextInput(org=org, namespace=ns, name=path, clues=clues, include_lessons=False)
    )
    (definition,) = result.definitions
    assert definition.symbol == f"src.entry::Entry::{symbol}"
    assert all(clue in definition.body for clue in clues)
    assert result.resolved_by == "file_clues" and not result.candidates


async def test_edit_context_reads_matched_members_of_large_type(code_env, monkeypatch) -> None:
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app.symbol import handle_code_edit_context
    from server.code.app.symbol.outline import AUTO_OUTLINE_MIN_LINES
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    path = "src/large.py"
    source = (
        b"class Group:\n"
        b"    def first(self):\n        return 'match first'\n"
        b"    def second(self):\n        return 'match second'\n"
        b"    def unrelated(self):\n"
        + b"        # A long unrelated implementation.\n" * AUTO_OUTLINE_MIN_LINES
        + b"        return 'unrelated'\n"
    )
    await _ingest(repo, org, ns, source=source, path=path)
    result = await handle_code_edit_context(
        CodeEditContextInput(
            org=org, namespace=ns, name=path, clues=["match "], include_lessons=False
        )
    )
    assert result.resolved_by == "file_clues" and not result.ambiguous
    assert {unit.symbol.rsplit("::", 1)[-1] for unit in result.definitions} == {"first", "second"}
    assert all(
        "match " in unit.body and "unrelated" not in unit.body for unit in result.definitions
    )
    separate = await handle_code_edit_context(
        CodeEditContextInput(
            org=org,
            namespace=ns,
            name=path,
            clues=["return 'match first'", "return 'match second'"],
            include_lessons=False,
        )
    )
    assert separate.definitions == result.definitions


async def test_edit_clues_bind_the_exact_file_and_read_its_new_body(code_env, monkeypatch) -> None:
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app.index.ingest import ingest_file
    from server.code.app.symbol import handle_code_edit_context
    from server.embedding.fake import FakeNGramEmbedder
    from server.settings import settings

    repo, org, ns = code_env
    embedder = FakeNGramEmbedder(dim=settings.embedding_dim)
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", embedder.model_name)
    path = "src/ordered read.cpp"
    source = b"namespace scope {\nint probe(int x) {\n  return x + 101;\n}\n}\n"
    sibling = (
        b"namespace scope {\nint probe(double x) {\n"
        + b"  x += 101;\n" * 32
        + b"  return x;\n}\n}\n"
    )
    await _ingest(repo, org, ns, source=source, path=path)
    await _ingest(repo, org, ns, source=sibling, path=path + ".extra.cpp")

    async def lookup(clue: str) -> str:
        out = await handle_code_edit_context(
            CodeEditContextInput(
                org=org, namespace=ns, name=path, clues=[clue], include_lessons=False
            )
        )
        (definition,) = out.definitions
        assert out.resolved_by == "file_clues" and definition.path == path
        return definition.body

    assert "return x + 101;" in await lookup("101")
    await ingest_file(
        repo,
        org,
        ns,
        path=path,
        source=source.replace(b"101", b"202"),
        commit_sha="c" * 40,
        embedding_model=embedder.model_name,
        embedder=embedder,
    )
    assert "return x + 202;" in await lookup("202")


async def test_edit_clues_distinguish_overload_locations(code_env, monkeypatch) -> None:
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app.symbol import handle_code_edit_context
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    path = "src/overloaded.cpp"
    source = b"int probe(int x) {\n  return x + 101 + 202;\n}\n\nint probe(double x) {\n  return x + 101;\n}\n"
    await _ingest(repo, org, ns, source=source, path=path)
    result = await handle_code_edit_context(
        CodeEditContextInput(org=org, namespace=ns, name=path, clues=["101"], include_lessons=False)
    )
    assert result.ambiguous and not result.definitions
    assert {candidate["start_line"] for candidate in result.candidates} == {2, 6}

    specific = await handle_code_edit_context(
        CodeEditContextInput(
            org=org, namespace=ns, name=path, clues=["101", "202"], include_lessons=False
        )
    )
    (definition,) = specific.definitions
    assert definition.start_line == 1
    assert "return x + 101 + 202;" in definition.body


async def test_edit_clues_keep_candidates_for_competing_types(code_env, monkeypatch) -> None:
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app.symbol import handle_code_edit_context
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    path = "src/competing.py"
    source = (
        b"class First:\n    def choose(self):\n"
        b"        option = 1\n        option += 2\n        return option\n\n"
        b"class Second:\n    def choose(self):\n"
        b"        option = 3\n        return option\n"
    )
    await _ingest(repo, org, ns, source=source, path=path)
    result = await handle_code_edit_context(
        CodeEditContextInput(
            org=org, namespace=ns, name=path, clues=["option"], include_lessons=False
        )
    )
    assert result.ambiguous and not result.definitions
    assert len({candidate["qualified_name"] for candidate in result.candidates}) == 2


async def test_edit_clues_retain_hits_outside_the_resolved_type(code_env, monkeypatch) -> None:
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app.symbol import handle_code_edit_context
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    path = "src/scope.py"
    source = (
        b"class First:\n    def choose(self):\n"
        b"        option = 1\n        option += 2\n        return option\n\n"
        b"def standalone():\n    option = 3\n    return option\n"
    )
    await _ingest(repo, org, ns, source=source, path=path)
    result = await handle_code_edit_context(
        CodeEditContextInput(
            org=org, namespace=ns, name=path, clues=["option"], include_lessons=False
        )
    )
    assert result.definitions[0].symbol.endswith("::First")
    assert {candidate["start_line"] for candidate in result.candidates} == {8, 9}


async def test_deletion_tombstones_everything(code_env) -> None:
    from server.code.app.index.ingest import tombstone_file
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    model = fake_model_name(settings.embedding_dim)
    await _ingest(repo, org, ns)
    await tombstone_file(repo, org, ns, path="src/S.cpp", embedding_model=model)
    assert await repo.live_chunks_for_path(org, ns, "src/S.cpp", model) == []
    assert await repo.live_symbols_for_path(org, ns, "src/S.cpp", "treesitter") == []
    assert await repo.live_edges_for_path(org, ns, "src/S.cpp", "treesitter") == []


async def test_file_qualified_symbol_keeps_overloads_and_declines_other_files(code_env) -> None:
    from server.code.app.symbol.resolve import _resolve_symbols, near_misses

    repo, org, ns = code_env
    source = _SRC.replace(
        b"namespace DB {\n", b"namespace DB {\nclass Other { public: void insert(int v) {} };\n"
    )
    await _ingest(repo, org, ns, source=source)
    plain = await repo.symbols_by_name(org, ns, "Squasher::insert")
    scoped = await _resolve_symbols(repo, org, ns, symbol_id="", name="src/S.cpp:Squasher::insert")
    assert len(scoped) == 2
    assert {r["symbol_id"] for r in scoped} == {r["symbol_id"] for r in plain}
    assert all(r["resolved_by"] == "file_symbol" for r in scoped)
    assert not await _resolve_symbols(
        repo, org, ns, symbol_id="", name="src/Other.cpp:Squasher::insert"
    )
    assert not await near_misses(repo, org, ns, "src/Other.cpp:Squasher::insert")
    close = await near_misses(repo, org, ns, "src/S.cpp:Squasher::inset")
    assert close[0]["qualified_name"].endswith("Squasher::insert")
    assert all(row["path"] == "src/S.cpp" for row in close)
    unqualified = await near_misses(repo, org, ns, "src/S.cpp:inset")
    names = {row["qualified_name"] for row in unqualified}
    assert any(name.endswith("Squasher::insert") for name in names)
    assert any(name.endswith("Other::insert") for name in names)
    limited = await repo.symbols_by_name(org, ns, "insert", path="src/S.cpp", limit=1)
    assert len(limited) == 1 and limited[0]["path"] == "src/S.cpp"


# A merged PR that makes a SQL function refuse a row policy: an include, a class-body
# comment moved onto the function it describes, a new member its constructor initializes
# and two changed functions, beside its unchanged `create` and registration. Below the
# include, its base's line numbers land on other code at the merge commit: the removed
# comment's on `create`, the constructor's on a blank line, the member's in `executeImpl`.
_SETTING_FN = """#include <Access/Common/AccessType.h>
#include <Functions/IFunction.h>
#include <Functions/FunctionAccessCheck.h>
#include <Functions/FunctionFactory.h>
#include <Interpreters/Context.h>
#include <Interpreters/DatabaseCatalog.h>


namespace DB
{

namespace
{

class FunctionGetMergeTreeSetting final : public IFunction, WithContext
{
public:
    static constexpr auto name = "getMergeTreeSetting";

    static FunctionPtr create(ContextPtr context_)
    {
        return std::make_shared<FunctionGetMergeTreeSetting>(context_);
    }
    explicit FunctionGetMergeTreeSetting(ContextPtr context_) : WithContext(context_), access_check(context_) {}

    [[nodiscard]] String getName() const override { return name; }

    /// The function is `SELECT value FROM system.merge_tree_settings WHERE name = ...`, so it requires the
    /// grant that query needs, down to the columns it reads. It cannot apply row policies, so it is
    /// rejected if one applies.
    void checkAccessOnBuild() const override
    {
        access_check.check(AccessType::SELECT, DatabaseCatalog::SYSTEM_DATABASE, "merge_tree_settings", Strings{"name", "value"});
        access_check.checkNoRowPolicy(name, DatabaseCatalog::SYSTEM_DATABASE, "merge_tree_settings");
    }

    [[nodiscard]] ColumnPtr executeImpl(const ColumnsWithTypeAndName & arguments, const DataTypePtr & result_type, size_t rows) const override
    {
        auto value = getValue(arguments);
        return result_type->createColumnConst(rows, convertFieldToType(value, *result_type));
    }

private:
    FunctionAccessCheck access_check;

    [[nodiscard]] Field getValue(const ColumnsWithTypeAndName & arguments) const
    {
        std::string_view setting_name{arguments[0].column->getDataAt(0)};
        return getContext()->getMergeTreeSettings().get(setting_name);
    }
};

}

REGISTER_FUNCTION(GetMergeTreeSetting)
{
    FunctionDocumentation::Description description = R"(
Returns the current value of a MergeTree setting.
)";
    factory.registerFunction<FunctionGetMergeTreeSetting>({description});
}

}
"""
# (merge commit, base) for each change the PR makes
_SETTING_FN_CHANGES = (
    ("#include <Functions/FunctionAccessCheck.h>\n", ""),
    (
        "\n    static FunctionPtr create",
        "\n    /// The function is `SELECT value FROM system.merge_tree_settings WHERE name = ...`."
        "\n    /// It requires the grant that query needs.\n    static FunctionPtr create",
    ),
    (", access_check(context_) {}", " {}"),
    (
        "    /// The function is `SELECT value FROM system.merge_tree_settings WHERE name = ...`,"
        " so it requires the\n    /// grant that query needs, down to the columns it reads. It cannot"
        " apply row policies, so it is\n    /// rejected if one applies.\n",
        "",
    ),
    ("        access_check.check(", "        getContext()->checkAccess("),
    (
        "        access_check.checkNoRowPolicy(name, DatabaseCatalog::SYSTEM_DATABASE,"
        ' "merge_tree_settings");\n',
        "",
    ),
    ("    FunctionAccessCheck access_check;\n\n", ""),
)
# the include, the two comment moves and the member: lines in no function the PR changes;
# the include keeps the brief open, and the member is placed on the class
_SETTING_FN_OUTSIDE = tuple(_SETTING_FN_CHANGES[i] for i in (0, 1, 3, -1))
_ROW_POLICY_TEST = """#!/usr/bin/env bash
# Tags: no-parallel

CUR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$CUR_DIR"/../shell_config.sh

$CLICKHOUSE_CLIENT -q "CREATE ROW POLICY OR REPLACE p05961 ON system.merge_tree_settings USING 0 TO u05961"
$CLICKHOUSE_CLIENT --user u05961 -q "SELECT getMergeTreeSetting('index_granularity')" 2>&1 | grep -o ACCESS_DENIED
"""
# a test that names the repository's control symbol
_CONTROL_TEST = """#!/usr/bin/env bash

CUR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$CUR_DIR"/../shell_config.sh

$CLICKHOUSE_CLIENT -q "SELECT currentDatabase()"
"""


def _unified_diff(path: str, before: str, after: str) -> str:
    import difflib

    old = f"a/{path}" if before else "/dev/null"
    lines = difflib.unified_diff(before.splitlines(True), after.splitlines(True), old, f"b/{path}")
    return f"diff --git a/{path} b/{path}\n" + "".join(lines)


@pytest.mark.parametrize("changes_outside", [True, False])
@pytest.mark.parametrize("tested", [True, False])
async def test_a_merged_brief_reads_the_pr_on_the_merge_commit_and_settles_its_verdict(
    code_env, monkeypatch, tmp_path, tested, changes_outside
) -> None:
    """The brief lists the functions the PR changed at the merge commit, not the ones
    its base's line numbers land on there, and places a line the reversed diff adds on
    the functions of the merge's parent in the mirror. The member the PR adds is a line
    of the class body, so the brief lists and claims the class too; the include is a line
    in no definition that changes the program, so with it the brief cannot settle. On a
    base that already holds them, its verdict is the claims': `covered_no_gaps` with the
    PR's test, which names the function's SQL name, and `gaps` without it."""
    import subprocess

    from server.code.api.models_review import CodeReviewBriefInput
    from server.code.app import coverage, memory_links
    from server.code.app.index import mirrors
    from server.code.app.index import review_brief as rb
    from server.code.app.index.bootstrap import record_backfill_stamps
    from server.code.app.index.review_brief_build import brief_row, build_brief
    from server.code.app.review_brief import call_code_op, handle_code_review_brief
    from server.code.domain.index import repos
    from server.embedding.fake import fake_model_name
    from server.settings import settings

    repo, org, ns = code_env
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    # the repository's control: a symbol its test trees name, read through the same grep
    monkeypatch.setattr(settings, "code_coverage_control_symbol", "DB::currentDatabase")
    coverage.reset_control_cache()
    # the namespace is its own trunk, which holds no decision
    monkeypatch.setattr(memory_links, "trunk_namespace", lambda o, n: n)
    src = "src/Functions/getMergeTreeSetting.cpp"
    test = "tests/queries/0_stateless/05961_system_table_functions_row_policy.sh"
    control = "tests/queries/0_stateless/00001_current_database.sh"
    merge = "c" * 40
    base = _SETTING_FN
    for head_text, base_text in _SETTING_FN_CHANGES:
        if not changes_outside and (head_text, base_text) in _SETTING_FN_OUTSIDE:
            continue
        assert base.count(head_text) == 1, head_text
        base = base.replace(head_text, base_text)
    files = {src: _SETTING_FN, control: _CONTROL_TEST}
    diff = _unified_diff(src, base, _SETTING_FN)
    # the namespace's mirror: the merge's parent holds the base, the merge the PR's file
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t"}
    env |= {"GIT_COMMITTER_EMAIL": "t@t", "HOME": str(tmp_path), "PATH": "/usr/bin:/bin"}

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=tmp_path, env=env, check=True, capture_output=True, text=True
        ).stdout

    git("init", "-q", "-b", "master")
    (tmp_path / src).parent.mkdir(parents=True)
    for text in (base, _SETTING_FN):
        (tmp_path / src).write_text(text)
        git("add", src)
        git("commit", "-qm", "c")
    parent = git("rev-parse", "HEAD~1").strip()
    cfg = repos.RepoConfig(
        org=org,
        namespace=ns,
        repo="o/r",
        git_dir=str(tmp_path / ".git"),
        git_remote="",
        git_branch="master",
        path_prefixes=(),
        github_token="",
    )
    configured = repos.repo_for_namespace

    async def history_dir(c, **kw):
        return c.git_dir, ""

    monkeypatch.setattr(
        repos, "repo_for_namespace", lambda o, n: cfg if (o, n) == (org, ns) else configured(o, n)
    )
    monkeypatch.setattr(mirrors, "history_dir", history_dir)
    if tested:
        files[test] = _ROW_POLICY_TEST
        diff += _unified_diff(test, "", _ROW_POLICY_TEST)
    for path, text in files.items():
        await _ingest(repo, org, ns, source=text.encode(), sha=merge, path=path)
    # the stage stamps a finished ingest records: code.impact places a line outside every
    # function only in a namespace whose recorded symbol stage is the running one
    await record_backfill_stamps(repo, org, ns)
    facts = rb.parse_diff(diff)
    inp = rb.BriefInputs(
        org=org,
        ns=ns,
        pr_number=135745,
        merge_sha=merge,
        title="Reject getMergeTreeSetting under a row policy",
        changed_paths=list(facts.paths),
        diff=diff,
        diff_unread=False,
        parent_sha=parent,
        indexed_commit=merge,
    )
    payload = await build_brief(inp, call=call_code_op, repo=repo)
    await repo.insert_rows("code_review_briefs", [brief_row(org, ns, payload)])

    out = await handle_code_review_brief(
        CodeReviewBriefInput(org=org, namespace=ns, pr_number=135745, merge_sha=merge)
    )
    assert out.source == "precomputed"
    sym = out.sections["symbols"]
    changed = {
        "DB::FunctionGetMergeTreeSetting::FunctionGetMergeTreeSetting",
        "DB::FunctionGetMergeTreeSetting::checkAccessOnBuild",
    }
    if changes_outside:
        # the member is a line of the class body, placed on the class
        changed.add("DB::FunctionGetMergeTreeSetting")
    assert {r["qualified_name"] for r in sym["rows"]} == changed, sym
    # a file only the parser reads is noted, not unread
    unmapped = ["unmapped_changes"] if changes_outside else []
    assert sym["causes"] == ["treesitter_only_files", *unmapped] and "collapsed" not in sym
    claims = {r["subject"]: r for r in out.sections["tests"]["rows"] if r["kind"] == "symbol"}
    assert set(claims) == changed, out.sections["tests"]
    if tested:
        verdict = (
            ("unsettled", ["symbols:unmapped_changes"])
            if changes_outside
            else ("covered_no_gaps", [])
        )
        assert (out.verdict, out.verdict_causes) == verdict, out.sections
        assert all(r["verdict"] == "covered_by" and r["tests_at_tier"] for r in claims.values())
    else:
        # what the brief did not read in full follows the gap
        unread = ["symbols:unmapped_changes"] if changes_outside else []
        expected = ("gaps", ["uncovered_symbol", *unread])
        assert (out.verdict, out.verdict_causes) == expected, out.sections
        assert all(r["verdict"] == "uncovered" for r in claims.values())


async def test_edit_flow_requires_current_call_sites_in_the_requested_scope(code_env, monkeypatch):
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app.symbol import handle_code_edit_context
    from server.embedding.fake import fake_model_name
    from server.settings import settings
    from tests.integration._resources import unique_org

    repo, _, ns = code_env
    org = unique_org("flow")
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    path = "src/orders.py"
    source = b"""def write():
    return 1

def save():
    return write()

def start():
    return save()

def send(table):
    return table["orders"]()

def submit(table):
    return send(table)
"""
    await _ingest(repo, org, ns, source=source, path=path)
    await repo.set_state(org, ns, "git_head", "a" * 40)
    request = CodeEditContextInput(org=org, namespace=ns, name="start", flow_to="src/orders.py:1")
    response = await handle_code_edit_context(request)
    flow = response.flow
    assert flow["status"] == "found" and flow["shortest"], flow
    assert [hop["line"] for hop in flow["hops"]] == [8, 5]
    assert flow["symbols"][1]["source"].splitlines() == [
        "4\tdef save():",
        "5\t    return write()",
    ]
    assert response.trace_run_id
    gap = await handle_code_edit_context(request.model_copy(update={"name": "send"}))
    assert gap.flow["status"] == "no_path" and not gap.flow["hops"]
    assert gap.flow["boundaries"][0]["form"] == "keyed_dispatch"
    assert gap.flow["boundaries"][0]["key"] == "orders"
    assert gap.flow["boundaries"][0]["line"] == 11
    # A verified static prefix reaches the dispatch but cannot prove the final hop.
    prefix = await handle_code_edit_context(
        request.model_copy(update={"name": "submit", "source_mode": "numbered"})
    )
    assert prefix.flow["status"] == "no_path" and not prefix.flow["hops"]
    (frontier,) = prefix.flow["frontier"]
    assert frontier["id"] == gap.flow["symbols"][0]["id"]
    assert prefix.flow["symbols"][0]["source"].splitlines()[-1] == "14\t    return send(table)"
    (site,) = prefix.flow["boundaries"]
    assert site["owner"] == frontier["id"]
    assert (site["line"], site["form"], site["key"]) == (11, "keyed_dispatch", "orders")
    for scope in (dict(org=unique_org("other")), dict(namespace=ns + "-other")):
        other = request.model_copy(update=scope)
        await repo.set_state(other.org, other.namespace, "git_head", "a" * 40)
        missing = await handle_code_edit_context(other)
        assert missing.flow["status"] == "missing_endpoint"
        assert path not in missing.model_dump_json()


async def test_edit_flow_uses_the_file_revision_when_ingest_keeps_parser_rows(
    code_env, monkeypatch
):
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app import read
    from server.code.app.symbol import handle_code_edit_context
    from server.code.store.index import build_row
    from server.embedding.fake import fake_model_name
    from server.settings import settings
    from tests.integration._resources import unique_org

    repo, _, ns = code_env
    org = unique_org("edit-flow")
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    path = "src/calc.py"
    base = b"""def target():
    return 1

def middle():
    return target()

def start():
    return middle() + 1
"""
    current = base.replace(b"+ 1", b"+ 2")
    head = "b" * 40
    await _ingest(repo, org, ns, source=base, path=path)
    # Both tiers describe the same caller. Only the parser sees the next edit.
    (caller,) = await repo.symbols_by_name(org, ns, "start")
    compiler = build_row(
        "code_symbols",
        org=org,
        namespace=ns,
        tier="scip",
        symbol_id=caller["symbol_id"],
        qualified_name=caller["qualified_name"],
        name=caller["name"],
        kind=caller["kind"],
        signature=caller["signature"],
        path=path,
        start_line=caller["start_line"],
        end_line=caller["end_line"],
        indexed_commit="a" * 40,
    )
    await repo.insert_rows("code_symbols", [compiler])
    changed = await _ingest(repo, org, ns, source=current, sha=head, path=path)
    (ranked,) = await repo.symbols_by_name(org, ns, "start")
    assert ranked["tier"] == "scip" and ranked["symbol_id"] == caller["symbol_id"]
    assert changed.chunks_kept and changed.symbols_new == changed.edges_new == 0
    await repo.set_state(org, ns, "git_head", head)
    request = CodeEditContextInput(org=org, namespace=ns, name="start", flow_to="target")

    async def mirror(_cfg):
        return "local-mirror"

    blob = base

    async def show_file(git_dir, revision, name, *, max_bytes):
        assert (revision, name) == (head, path)
        return blob

    monkeypatch.setattr(read, "present_dir", mirror)
    monkeypatch.setattr(read.gitrepo, "show_file", show_file)
    # The edited caller has a current chunk. The mirror cannot yet verify the next hop.
    gap = (await handle_code_edit_context(request)).flow
    assert gap["status"] == "no_path", gap
    assert gap["boundaries"][0]["form"] == "source_unverified"
    assert gap["boundaries"][0]["line"] == 5
    blob = current
    flow = (await handle_code_edit_context(request)).flow
    assert flow["status"] == "found", flow
    assert [h["line"] for h in flow["hops"]] == [8, 5]
    assert all(s["indexed_commit"] == head for s in flow["symbols"])
    assert "8\t    return middle() + 2" in flow["symbols"][0]["source"]
    assert "5\t    return target()" in flow["symbols"][1]["source"]


@pytest.mark.parametrize("first_tier", ["scip", "treesitter"])
async def test_edit_flow_joins_compiler_locations_to_parser_spans_through_a_static_helper(
    code_env, monkeypatch, first_tier
):
    from server.code.api.models_symbol import CodeEditContextInput
    from server.code.app.index.scip_delta import ScipDelta, apply_delta
    from server.code.app.symbol import handle_code_edit_context
    from server.embedding.fake import fake_model_name
    from server.settings import settings
    from tests.integration._resources import unique_org

    repo, _, ns = code_env
    org = unique_org("edit-flow")
    monkeypatch.setattr(settings, "code_intel_enabled", True)
    monkeypatch.setattr(settings, "embedding_model", fake_model_name(settings.embedding_dim))
    path = "src/orders.cpp"
    source = b"""int recordOrder() {
    return 1;
}
static int saveOrder() {
    return recordOrder();
}
int submitOrder() {
    return saveOrder();
}
"""
    head = "a" * 40
    await _ingest(repo, org, ns, source=source, path=path)
    await repo.set_state(org, ns, "git_head", head)
    names = ["recordOrder", path + "::saveOrder", "submitOrder"]
    symbols = [
        dict(qualified_name=name, signature="(scip:abc)", line_start=line, line_end=line)
        for name, line in zip(names, [1, 4, 7], strict=True)
    ]
    edges = [
        dict(
            edge_kind="calls",
            from_qualified_name=names[i],
            from_signature="(scip:abc)",
            to_qualified_name=names[i - 1],
            to_signature="(scip:abc)",
            line=line,
        )
        for i, line in [(1, 5), (2, 8)]
        if i == 1 or first_tier == "scip"
    ]
    delta = ScipDelta.model_validate(
        dict(commit=head, files=[dict(path=path, symbols=symbols, edges=edges)])
    )
    await apply_delta(repo, org, ns, delta, tier="clang")
    await repo.set_state(org, ns, "scip_commit", head)
    request = CodeEditContextInput(org=org, namespace=ns, name="submitOrder", flow_to="recordOrder")
    result = (await handle_code_edit_context(request)).flow
    assert result["status"] == "found", result
    assert [(h["tier"], h["line"]) for h in result["hops"]] == [(first_tier, 8), ("scip", 5)]
    assert "5\t    return recordOrder();" in result["symbols"][1]["source"]
