"""Run one indexing step with the server imports of the selected checkout."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

import server
from server.auth import revocation
from server.code.app.index import dependents, paths_ship, scip_delta
from server.code.app.index.ingest import ingest_file, tombstone_file
from server.code.app.index.repo_registry import read_registry_or_exit
from server.code.domain.index import path_snapshot
from server.code.domain.index.repos import repo_for_namespace
from server.code.store.index import CodeRepo
from server.core.ch import set_query_tag
from server.settings import settings
from server.wiring import wire
from tests.integration._stores import stores

PATH = "src/probe.py"
CPP = "src/probe.cpp"
SOURCE = (
    b"def double(x): return x + x\ndef run():\n    double(1); double(2); missing(1); missing(2)\n"
)
MODEL = "fake-ngram-1024"
SCOPE = (settings.code_org, settings.code_namespace)
COMMIT = "b" * 40


def compiler_delta() -> scip_delta.ScipDelta:
    # The same producer payload reaches both workers. A line-only worker ignores ranges.
    return scip_delta.ScipDelta.model_validate(
        {
            "commit": COMMIT,
            "files": [
                {
                    "path": CPP,
                    "symbols": [{"qualified_name": "make", "line_start": 1, "line_end": 1}],
                    "edges": [
                        {
                            "from_qualified_name": "make",
                            "to_qualified_name": "sink",
                            "line": 1,
                            "site_ranges": [[14, 20], [22, 28]],
                        }
                    ],
                }
            ],
        }
    )


async def publish(repo: CodeRepo) -> None:
    result = await ingest_file(
        repo, *SCOPE, path=PATH, source=SOURCE, commit_sha=COMMIT, embedding_model=MODEL
    )
    assert not result.error and not result.skipped, result
    await repo.set_state(*SCOPE, "git_head", COMMIT)
    await scip_delta.apply_delta(repo, *SCOPE, compiler_delta(), tier="clang")


async def check(repo: CodeRepo, *, ranged: bool) -> None:
    cfg = repo_for_namespace(*SCOPE)
    assert cfg is not None
    header = path_snapshot.PathsHeader(
        format_version=path_snapshot.FORMAT_VERSION,
        commit_sha=COMMIT,
        complete=True,
        total_parts=1,
        paths=1,
        build="probe",
        extractor_stamp="",
        stage_stamps={},
        language_stamps={},
        shape=path_snapshot.shape_of(cfg),
        settings={},
    )
    assert not path_snapshot.mismatch(header, cfg)
    peer = 3 if header.format_version == 2 else 2
    peer_header = header.model_copy(update={"format_version": peer})
    assert "format_version" in path_snapshot.mismatch(peer_header, cfg)
    (record,) = await paths_ship.records(repo, cfg, MODEL, [PATH])
    (line,) = path_snapshot.encode_lines([record])
    decoded, error = path_snapshot.parse_line(line)
    assert not error and decoded == record and not path_snapshot.record_problem(record)
    (edge,) = [e for e in record.edges if e.edge_kind == "calls"]
    (miss,) = record.misses
    assert edge.to_qualified_name.endswith("::double") and miss.callee_name == "missing"
    (compiled,) = await repo.live_edges_for_path(*SCOPE, CPP, "scip")
    assert compiled["to_qualified_name"] == "sink"
    if path_snapshot.FORMAT_VERSION == 3:
        assert [SOURCE[a:b] for a, b in edge.site_ranges] == (
            [b"double(1)", b"double(2)"] if ranged else []
        )
        assert [SOURCE[a:b] for a, b in miss.site_ranges] == (
            [b"missing(1)", b"missing(2)"] if ranged else []
        )
        assert compiled["site_ranges"] == ([(14, 20), (22, 28)] if ranged else [])
        sites = await repo.callee_site_counts(
            *SCOPE, [edge.from_symbol_id], min_confidence=0.5, limit=1
        )
        assert sites == {edge.to_symbol_id: 2 if ranged else 1}, sites
    else:
        assert "site_ranges" not in compiled and b"site_ranges" not in line
    org, ns = SCOPE
    for other in ((org + "-other", ns), (org, ns + "-other")):
        assert not await repo.live_edges_for_path(*other, PATH, "treesitter")
        assert not await repo.live_call_misses_for_path(*other, PATH)
        assert not await repo.live_edges_for_path(*other, CPP, "scip")


async def retire(repo: CodeRepo) -> None:
    await tombstone_file(repo, *SCOPE, path=PATH, embedding_model=MODEL)
    deleted = scip_delta.ScipDelta(commit="c" * 40, deleted_files=[CPP])
    await scip_delta.apply_delta(repo, *SCOPE, deleted, tier="clang")


async def empty(repo: CodeRepo) -> None:
    assert not await repo.live_files_for_path(*SCOPE, PATH)
    assert not await repo.live_call_misses_for_path(*SCOPE, PATH)
    for path, tier in ((PATH, "treesitter"), (CPP, "scip")):
        assert not await repo.live_edges_for_path(*SCOPE, path, tier)
        assert not await repo.live_symbols_for_path(*SCOPE, path, tier)


class LostReply(Exception):
    pass


class Interrupted(CodeRepo):
    async def insert_rows(self, table: str, rows: list[dict[str, Any]]) -> None:
        await super().insert_rows(table, rows)
        if table == "code_symbols" and rows:
            raise LostReply


async def interrupt(repo: CodeRepo) -> None:
    skipped = scip_delta.ScipDelta(commit="a" * 40, skipped_files=[CPP])
    await scip_delta.apply_delta(repo, *SCOPE, skipped, tier="clang")
    try:
        await scip_delta.apply_delta(Interrupted(), *SCOPE, compiler_delta(), tier="clang")
    except LostReply:
        assert await repo.live_symbols_for_path(*SCOPE, CPP, "scip")
        assert not await repo.live_edges_for_path(*SCOPE, CPP, "scip")
        assert await repo.scip_stale_marks(*SCOPE, "clang") == {CPP}
    else:
        raise AssertionError("compiler publication did not reach the interruption")


REPAIRS = ["src/aa.py", "src/bb.py"]
BURST = [f"src/task{i}.py" for i in range(8)]
REPAIR_SOURCE = b"def task(): return unbound_call()\n"


async def queue(repo: CodeRepo, paths: list[str]) -> None:
    from server.code.app.index.dependent_pages import Scan

    for path in paths:
        await ingest_file(
            repo, *SCOPE, path=path, source=REPAIR_SOURCE, commit_sha=COMMIT, embedding_model=MODEL
        )
    [page] = await Scan("misses", ("unbound_call",)).read(repo, *SCOPE, limit=len(paths))
    assert page.paths == paths, page
    counts = await dependents.enqueue_pending(
        repo, *SCOPE, page.paths, head=COMMIT, touched=(), pending_max=1, pages=[page]
    )
    assert counts == (1, 1, 1), counts


async def drain(repo: CodeRepo, paths: list[str], index: int) -> None:
    seen = []

    async def source(git_dir: str, commit: str, path: str, *, max_bytes: int) -> bytes:
        assert commit == COMMIT and len(REPAIR_SOURCE) <= max_bytes
        seen.append(path)
        return REPAIR_SOURCE

    pending, detail = await dependents.read_pending(repo, *SCOPE)
    if index == 0:
        assert pending == paths[:1], pending
    else:
        assert not pending and detail["scans"][0].after == paths[index - 1], detail
    result = await dependents.drain_pending(
        repo,
        *SCOPE,
        head=COMMIT,
        git_dir="",
        budget=1,
        show_file=source,
        ingest_file=ingest_file,
        embedding_model=MODEL,
    )
    assert seen == [paths[index]], seen
    assert result.files == 1 and not result.errors and not result.remaining, result
    if path_snapshot.FORMAT_VERSION == 3:
        assert result.scans == int(index + 1 < len(paths)), result


async def recovery_index(repo: CodeRepo, action: str) -> None:
    from server.code.domain.index.state import REPAIR_KEYS

    if action != "recover":
        await publish(repo)
    await check(repo, ranged=True)
    if action == "recover":
        for index in range(len(BURST)):
            await drain(repo, BURST, index)
        pending, detail = await dependents.read_pending(repo, *SCOPE)
        assert not pending and not detail["scans"], (pending, detail)
    state = await repo.get_states(*SCOPE, list(REPAIR_KEYS))
    assert all(state.get(key, "") in ("", "0") for key in REPAIR_KEYS), state
    if action == "burst":
        await queue(repo, BURST)


async def step(action: str) -> None:
    repo = CodeRepo()
    if action == "neighbor":
        scope = (SCOPE[0] + "-neighbor", SCOPE[1] + "-neighbor")
        assert repo_for_namespace(*scope)
        result = await ingest_file(
            repo,
            *scope,
            path=PATH,
            source=SOURCE.replace(b"run()", b"neighbor()"),
            commit_sha=COMMIT,
            embedding_model=MODEL,
        )
        assert not result.error and not result.skipped, result
        await repo.set_state(*scope, "git_head", COMMIT)
    elif action == "seed":
        await publish(repo)
        await check(repo, ranged=False)
    elif action == "overlap":
        await check(repo, ranged=False)
        await publish(repo)
        await check(repo, ranged=True)
        await publish(repo)
        await check(repo, ranged=True)
    elif action == "queue":
        await queue(repo, REPAIRS)
    elif action == "drain":
        await drain(repo, REPAIRS, 0 if path_snapshot.FORMAT_VERSION == 2 else 1)
    elif action in {"burst", "publish", "recover"}:
        await recovery_index(repo, action)
    elif action == "rollback":
        await check(repo, ranged=True)
        await retire(repo)
        await retire(repo)
        await empty(repo)
    elif action == "old-write":
        await empty(repo)
        await publish(repo)
        await check(repo, ranged=False)
    elif action == "interrupt":
        await empty(repo)
        await interrupt(repo)
    elif action == "replay":
        assert await repo.scip_stale_marks(*SCOPE, "clang") == {CPP}
        await publish(repo)
        assert not await repo.scip_stale_marks(*SCOPE, "clang")
        await check(repo, ranged=True)
        replay = await scip_delta.apply_delta(repo, *SCOPE, compiler_delta(), tier="clang")
        assert replay.symbols_new == replay.edges_new == 0
    elif action in {"revoke", "revoke-peer"}:
        subject = "sa:code-upgrade-reader" if action == "revoke" else "sa:peer-reader"
        await revocation.revoke(subject, org=SCOPE[0])
    else:
        raise ValueError(action)


async def main(action: str, version: int) -> None:
    assert settings.ch_host == "127.0.0.1" and all(SCOPE)
    assert os.environ["LOOM_INSTANCE_LABEL"].startswith("ci:mixed-version-")
    assert path_snapshot.FORMAT_VERSION == version
    wire()
    set_query_tag("gate.code_upgrade")
    async with stores():
        await read_registry_or_exit("code_upgrade")
        await step(action)


if __name__ == "__main__":
    if not __debug__ or Path(server.__file__).resolve().parent != Path.cwd() / "server":
        raise RuntimeError("the upgrade probe requires this checkout and assertions")
    asyncio.run(main(sys.argv[1], int(sys.argv[2])))
