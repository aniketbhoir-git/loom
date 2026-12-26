"""`loom restore-drill run | record` (`server/cli/restore_drill.py`): the verdict's rules, the
rebuild of the vector indexes the reconcile reset, reported per class, the report's
version and model, the `drill` row `record` writes and the alert's reading of it, and the
run's order: the restore with no event loop, then every later step on one connection."""

from __future__ import annotations

import argparse
import asyncio
import json
import stat
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from server import __version__
from server.cli import backup, restore, restore_drill
from server.cli._ch import ClickHouseUnreachable
from server.cli.restore import StepTime
from server.cli.restore_drill import DrillReport, DrillTimings, IndexRebuild, drill_row
from server.core import backup_points, org_registry
from server.core import governance_journal_store as journal_store
from server.core.backup_groups import GROUPS, LITE, RECOVERY_TIME, backup_path
from server.core.paths import MIGRATIONS_DIR
from server.core.schema import preflight
from server.core.schema.journal import migration_number
from server.core.vectors.index import budget, build, methods
from server.core.vectors.index import domain as vi
from server.core.vectors.index import state as index_state
from server.core.vectors.index.domain import IndexState
from server.knowledge.store import vector_centroids
from server.observability import otel_probes
from server.settings import settings
from server.workers import pass_context
from tests.unit import clickhouse_local

NOW = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
POINT = datetime(2026, 6, 1, 8, 0)
# The build's newest migration: a path at a head this build lacks is refused.
HEAD = max(n for f in MIGRATIONS_DIR.glob("*.sql") if (n := migration_number(f.name)) is not None)
PATHS = [(g, backup_path(g, POINT, HEAD, None, retake=False)) for g in GROUPS]


def _timings(**seconds: float) -> DrillTimings:
    base = dict.fromkeys(
        ("migrate_s", "restore_s", "journal_replay_s", "index_rebuild_s", "warm_up_s", "census_s"),
        60.0,
    )
    base |= seconds
    return DrillTimings(**base, total_s=sum(base.values()))


def _report(**fields: Any) -> DrillReport:
    values: dict[str, Any] = {
        "capacity_class": "10m",
        "loom_version": __version__,
        "started_at": NOW - timedelta(hours=1),
        "ended_at": NOW,
        "points": {g: POINT.replace(tzinfo=UTC) for g in GROUPS},
        "bound_s": RECOVERY_TIME["10m"].total_seconds(),
        "timings": _timings(),
        "reconcile_exit": 0,
        "recovery_target_met": True,
        "removals_applied": 2,
        "census_rows": 0,
        "index_resets": 3,
        "index_rebuild": {
            "documents": IndexRebuild(reset=3, rebuilt=3, failed=0, not_taken=0, seconds=120.0),
            "memory": IndexRebuild(reset=1, rebuilt=1, failed=0, not_taken=0, seconds=30.0),
        },
        "graphs_restored": True,
        "centroids_restored": True,
        "scopes_warm_s": {"documents:acme/docs": 1.5},
        "verdict": "passed",
    }
    return DrillReport(**(values | fields))


# -- the verdict -----------------------------------------------------------------------------


def test_a_drill_that_meets_every_condition_passes() -> None:
    assert restore_drill.verdict(_report()) == []


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        (
            {"timings": _timings(restore_s=5 * 3600 + 12 * 60 - 300)},
            "total 5h12m is past the 10m recovery time 4h",
        ),
        ({"reconcile_exit": 1}, "the reconcile exited 1: its report names why"),
        ({"census_rows": 4}, "the erasure residue census found 4 rows in scope"),
        (
            {
                "index_rebuild": {
                    "documents": IndexRebuild(
                        reset=41, rebuilt=38, failed=0, not_taken=0, seconds=9.0
                    )
                },
                "index_resets": 41,
            },
            "documents: 3 of 41 reset scopes not rebuilt",
        ),
        (
            {
                "index_rebuild": {
                    "documents": IndexRebuild(
                        reset=3, rebuilt=2, failed=1, not_taken=0, seconds=9.0
                    )
                }
            },
            "documents: 1 of 3 reset scopes failed their build",
        ),
        (
            {"index_resets": 5},
            "the reconcile reset 5 vector indexes, and the drill found 4 to build again",
        ),
        (
            {"graphs_restored": False},
            "a ready vector index did not load its graphs or reads past the rescoring bound: "
            "its graph files did not restore with its parts",
        ),
        (
            {"centroids_restored": False},
            "a ready ivf index lacks the centroids of the generation it serves: they did not "
            "restore, and its reads scan its whole copy",
        ),
        (
            {"errors": ["the index rebuild failed: RuntimeError"]},
            "the index rebuild failed: RuntimeError",
        ),
    ],
)
def test_each_failed_condition_is_one_reason(fields: dict[str, Any], reason: str) -> None:
    assert restore_drill.verdict(_report(**fields)) == [reason]


def test_a_rebuild_that_pushes_the_total_past_the_bound_fails() -> None:
    # Every other step fits in 5 minutes; the rebuild alone takes the run past 4 hours.
    report = _report(timings=_timings(index_rebuild_s=4 * 3600))
    assert report.timings.total_s - report.timings.index_rebuild_s < 600
    assert restore_drill.verdict(report) == ["total 4h05m is past the 10m recovery time 4h"]


def test_the_report_needs_its_loom_version_and_its_own_format() -> None:
    text = _report().model_dump(mode="json")
    for missing in ("loom_version", "capacity_class", "verdict"):
        with pytest.raises(ValidationError):
            DrillReport.model_validate({k: v for k, v in text.items() if k != missing})
    with pytest.raises(ValidationError):
        DrillReport.model_validate(text | {"loom_version": ""})
    with pytest.raises(ValidationError):
        DrillReport.model_validate(text | {"format": "loom-restore-report"})
    with pytest.raises(ValidationError):
        DrillReport.model_validate(text | {"capacity_class": "1b"})


# -- the rebuild -----------------------------------------------------------------------------


def _state(
    ns: str,
    build_value: str,
    *,
    reset: int,
    built_for: int | None,
    method: str = vi.HNSW,
    org: str = "acme",
) -> IndexState:
    """A scope's state, its build begun for the reset `built_for`, or for none (`off`)."""
    return IndexState(
        org=org,
        namespace=ns,
        method=method,
        method_age_ms=0,
        reset=reset,
        reset_pending=False,
        build=build_value,
        build_age_ms=0,
        detail={} if built_for is None else {"reset": built_for},
        ages_ms={},
    )


def _ivf(ns: str, build_value: str, *, reset: int, built_for: int | None) -> IndexState:
    """A document scope whose method is `ivf`, its build row written by an `ivf` build,
    which names its method, begun for the reset `built_for`, or for none (`queued`)."""
    state = _state(ns, build_value, reset=reset, built_for=built_for, method=vi.IVF)
    return state._replace(detail={**state.detail, "method": vi.IVF})


class _Planes:
    """Each class's states, which each build pass moves one step along `script`."""

    def __init__(self, script: dict[str, list[list[IndexState]]]) -> None:
        self.script = script
        self.passes: dict[str, int] = dict.fromkeys(script, 0)
        self.planes: dict[str, Any] = {
            cls: SimpleNamespace(spec=SimpleNamespace(name=cls), store=None, hooks=None)
            for cls in script
        }

    async def build_states(self, spec: Any) -> list[IndexState]:
        steps = self.script[spec.name]
        return steps[min(self.passes[spec.name], len(steps) - 1)]

    async def run_once(self, plane: Any) -> dict[str, int]:
        self.passes[plane.spec.name] += 1
        return {}


@pytest.fixture(autouse=True)
def refused_orgs(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The orgs that take no work (`org_registry.work_refused`): none unless a case adds
    one."""
    refused: list[str] = []

    async def work_refused() -> list[str]:
        return refused

    monkeypatch.setattr(org_registry, "work_refused", work_refused)
    return refused


@pytest.fixture
def no_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build, "PASS_INTERVAL_SECONDS", 0)


def test_the_rebuild_reports_each_class_it_built_again(
    monkeypatch: pytest.MonkeyPatch, no_wait: None
) -> None:
    script = {
        "documents": [
            [
                _state("a", vi.READY, reset=7, built_for=5),
                _state("b", vi.READY, reset=7, built_for=5),
                _state("c", vi.READY, reset=0, built_for=0),
                _state("d", vi.READY, reset=7, built_for=5, method=vi.BRUTE_FORCE),
            ],
            [
                _state("a", vi.BUILDING, reset=7, built_for=7),
                _state("b", vi.FAILED, reset=7, built_for=7),
                _state("c", vi.READY, reset=0, built_for=0),
            ],
            [
                _state("a", vi.READY, reset=7, built_for=7),
                _state("b", vi.FAILED, reset=7, built_for=7),
                _state("c", vi.READY, reset=0, built_for=0),
            ],
        ],
        "memory": [
            [_state("m", vi.BUILDING, reset=9, built_for=9)],
            [_state("m", vi.READY, reset=9, built_for=9)],
        ],
    }
    fake = _Planes(script)
    monkeypatch.setattr(index_state, "build_states", fake.build_states)
    monkeypatch.setattr(build, "run_once", fake.run_once)
    out, not_ready = asyncio.run(restore_drill.rebuild(fake.planes, float("inf"), []))
    assert {cls: (r.reset, r.rebuilt, r.failed) for cls, r in out.items()} == {
        "documents": (2, 1, 1),
        "memory": (1, 1, 0),
    }
    assert not_ready == {"documents:acme/b": "failed"}
    assert fake.passes == {"documents": 2, "memory": 1}


def test_the_documents_ivf_indexes_are_built_again_and_counted_with_their_class(
    monkeypatch: pytest.MonkeyPatch, no_wait: None
) -> None:
    """The documents' build pass clusters each `ivf` index the reconcile reset again after
    its `hnsw` turns: the drill waits for each and counts it in the documents' rebuild. A
    ready row an `hnsw` build left names no method and ends no `ivf` build, and memory's
    pass builds no `ivf` index."""
    script = {
        "documents": [
            [
                _state("graph", vi.READY, reset=7, built_for=5),
                _ivf("reset", vi.READY, reset=7, built_for=5),
                _ivf("queued", vi.QUEUED, reset=7, built_for=None),
                _state("was-hnsw", vi.READY, reset=7, built_for=7, method=vi.IVF),
                _ivf("served", vi.READY, reset=7, built_for=7),
            ],
            [
                _state("graph", vi.READY, reset=7, built_for=7),
                _ivf("reset", vi.CLUSTERING, reset=7, built_for=7),
                _ivf("queued", vi.CLUSTERING, reset=7, built_for=7),
                _ivf("was-hnsw", vi.READY, reset=7, built_for=7),
                _ivf("served", vi.READY, reset=7, built_for=7),
            ],
            [
                _state("graph", vi.READY, reset=7, built_for=7),
                _ivf("reset", vi.READY, reset=7, built_for=7),
                _ivf("queued", vi.FAILED, reset=7, built_for=7),
                _ivf("was-hnsw", vi.READY, reset=7, built_for=7),
                _ivf("served", vi.READY, reset=7, built_for=7),
            ],
        ],
        "memory": [[_ivf("m", vi.READY, reset=7, built_for=5)]],
    }
    fake = _Planes(script)
    monkeypatch.setattr(index_state, "build_states", fake.build_states)
    monkeypatch.setattr(build, "run_once", fake.run_once)
    out, not_ready = asyncio.run(restore_drill.rebuild(fake.planes, float("inf"), []))
    assert {cls: (r.reset, r.rebuilt, r.failed) for cls, r in out.items()} == {
        "documents": (4, 3, 1)
    }
    assert not_ready == {"documents:acme/queued": "failed"}
    assert fake.passes == {"documents": 2, "memory": 0}
    report = _report(index_rebuild=out, index_resets=1, scopes_not_ready=not_ready)
    assert restore_drill.verdict(report) == ["documents: 1 of 4 reset scopes failed their build"]


def test_a_restored_index_that_failed_or_was_held_for_its_reset_is_left_and_named(
    monkeypatch: pytest.MonkeyPatch, no_wait: None
) -> None:
    """A build that failed its recall check stays failed until its method is set again, and
    one held for the memory budget may never begin here: neither is a scope the reconcile
    reset, so neither fails the drill or keeps it polling to the recovery time."""
    fake = _Planes(
        {
            "documents": [
                [
                    _state("failed", vi.FAILED, reset=7, built_for=7),
                    _state("held", vi.HELD, reset=7, built_for=7),
                    _state("ready", vi.READY, reset=7, built_for=7),
                ]
            ],
        }
    )
    monkeypatch.setattr(index_state, "build_states", fake.build_states)
    monkeypatch.setattr(build, "run_once", fake.run_once)
    out, not_ready = asyncio.run(restore_drill.rebuild(fake.planes, float("inf"), []))
    assert out == {} and fake.passes == {"documents": 0}
    assert not_ready == {
        "documents:acme/failed": "failed before the drill",
        "documents:acme/held": "held before the drill",
    }
    report = _report(index_rebuild=out, index_resets=0, scopes_not_ready=not_ready)
    assert restore_drill.verdict(report) == []


def test_a_build_held_while_it_is_built_again_is_waited_for(
    monkeypatch: pytest.MonkeyPatch, no_wait: None
) -> None:
    """A reset index whose filled build is held, waiting for room in the memory budget and
    then for a recall-check slot, is waited for until it is ready."""
    fake = _Planes(
        {
            "documents": [
                [_state("a", vi.READY, reset=7, built_for=5)],
                [_state("a", vi.HELD, reset=7, built_for=7)],
                [_state("a", vi.READY, reset=7, built_for=7)],
            ],
        }
    )
    monkeypatch.setattr(index_state, "build_states", fake.build_states)
    monkeypatch.setattr(build, "run_once", fake.run_once)
    out, not_ready = asyncio.run(restore_drill.rebuild(fake.planes, float("inf"), []))
    assert (out["documents"].reset, out["documents"].rebuilt) == (1, 1)
    assert not_ready == {} and fake.passes == {"documents": 2}


def test_with_every_index_switched_off_no_scope_is_built_or_fails_the_drill(
    monkeypatch: pytest.MonkeyPatch, no_wait: None
) -> None:
    """With the memory budget at 0 each build pass turns every `hnsw` index off, through a
    `building` row of its drop that names no reset: the drill builds none, as no worker
    would, and still counts the scopes the reconcile reset."""
    dropping = _state("b", vi.BUILDING, reset=7, built_for=None)._replace(
        detail={"phase": vi.PHASE_DROP}
    )
    fake = _Planes({"documents": [[_state("a", vi.OFF, reset=7, built_for=None), dropping]]})
    monkeypatch.setattr(budget, "switched_off", lambda: True)
    monkeypatch.setattr(index_state, "build_states", fake.build_states)
    monkeypatch.setattr(build, "run_once", fake.run_once)
    errors: list[str] = []
    out, not_ready = asyncio.run(restore_drill.rebuild(fake.planes, float("inf"), errors))
    assert fake.passes == {"documents": 0} and errors == []
    assert out["documents"].model_dump(exclude={"seconds"}) == {
        "reset": 2,
        "rebuilt": 0,
        "failed": 0,
        "not_taken": 2,
    }
    assert not_ready == {"documents:acme/a": "switched off", "documents:acme/b": "switched off"}
    report = _report(index_rebuild=out, index_resets=2, scopes_not_ready=not_ready)
    assert restore_drill.verdict(report) == []


@pytest.mark.parametrize("found", [vi.READY, vi.BUILDING, vi.HELD, vi.FAILED, vi.QUEUED])
def test_indexes_switched_off_on_the_drill_only_fail_it(
    found: str, monkeypatch: pytest.MonkeyPatch, no_wait: None
) -> None:
    """A restored build begun for an earlier reset, or queued for a slot, shows that
    production builds indexes: a drill with every index switched off would time no rebuild
    of them, so it fails and names the setting."""
    built_for = None if found == vi.QUEUED else 5
    fake = _Planes(
        {
            "documents": [
                [
                    _state("a", found, reset=7, built_for=built_for),
                    _state("b", vi.OFF, reset=7, built_for=None),
                ]
            ]
        }
    )
    monkeypatch.setattr(budget, "switched_off", lambda: True)
    monkeypatch.setattr(index_state, "build_states", fake.build_states)
    monkeypatch.setattr(build, "run_once", fake.run_once)
    errors: list[str] = []
    out, not_ready = asyncio.run(restore_drill.rebuild(fake.planes, float("inf"), errors))
    assert fake.passes == {"documents": 0} and out["documents"].not_taken == 2
    assert errors == [
        "every index is switched off on the drill deployment, and production builds 1 of the "
        "indexes left to build: set vector_index_memory_budget_bytes to production's"
    ]
    report = _report(index_rebuild=out, index_resets=2, scopes_not_ready=not_ready, errors=errors)
    assert restore_drill.verdict(report) == errors


def test_a_scope_of_an_org_that_takes_no_work_is_left_and_named(
    monkeypatch: pytest.MonkeyPatch, no_wait: None, refused_orgs: list[str]
) -> None:
    """A suspended or deleting org's index is built by no worker: the drill leaves it as
    found, builds the others, and counts it among the scopes the reconcile reset."""
    refused_orgs.append("globex")
    fake = _Planes(
        {
            "documents": [
                [
                    _state("a", vi.READY, reset=7, built_for=5),
                    _state("b", vi.READY, reset=7, built_for=5, org="globex"),
                ],
                [
                    _state("a", vi.READY, reset=7, built_for=7),
                    _state("b", vi.READY, reset=7, built_for=5, org="globex"),
                ],
            ]
        }
    )
    monkeypatch.setattr(index_state, "build_states", fake.build_states)
    monkeypatch.setattr(build, "run_once", fake.run_once)
    out, not_ready = asyncio.run(restore_drill.rebuild(fake.planes, float("inf"), []))
    assert out["documents"].model_dump(exclude={"seconds"}) == {
        "reset": 2,
        "rebuilt": 1,
        "failed": 0,
        "not_taken": 1,
    }
    assert not_ready == {"documents:globex/b": "org takes no work"}
    assert fake.passes == {"documents": 1}
    report = _report(index_rebuild=out, index_resets=2, scopes_not_ready=not_ready)
    assert restore_drill.verdict(report) == []


def test_orgs_that_cannot_be_read_leave_every_scope_to_the_passes(
    monkeypatch: pytest.MonkeyPatch, no_wait: None
) -> None:
    """An unread org registry takes no scope out of the rebuild: a drill that left them
    would pass without building them."""

    async def unread() -> None:
        return None

    fake = _Planes(
        {
            "documents": [
                [_state("a", vi.BUILDING, reset=3, built_for=3)],
                [_state("a", vi.READY, reset=3, built_for=3)],
            ]
        }
    )
    monkeypatch.setattr(org_registry, "work_refused", unread)
    monkeypatch.setattr(index_state, "build_states", fake.build_states)
    monkeypatch.setattr(build, "run_once", fake.run_once)
    out, not_ready = asyncio.run(restore_drill.rebuild(fake.planes, float("inf"), []))
    assert (out["documents"].rebuilt, out["documents"].not_taken) == (1, 0)
    assert not_ready == {}


def test_each_class_builds_on_its_own_task_and_waits_the_workers_interval_after_a_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recovering deployment's two workers build at the same time, each waiting its
    interval after each pass: a drill that built the classes in turn, or ran its passes
    back to back, would time a shorter rebuild than theirs. The memory pass here ends only
    once the documents class ran its second pass, after its pause, and that pass only once
    the memory pass began: either class built to its end before the other starts waits out
    the timeout, and its pass fails."""
    fake = _Planes(
        {
            "documents": [
                [_state("d", vi.BUILDING, reset=3, built_for=3)],
                [_state("d", vi.BUILDING, reset=3, built_for=3)],
                [_state("d", vi.READY, reset=3, built_for=3)],
            ],
            "memory": [
                [_state("m", vi.BUILDING, reset=3, built_for=3)],
                [_state("m", vi.READY, reset=3, built_for=3)],
            ],
        }
    )
    memory_began, second_documents_pass = asyncio.Event(), asyncio.Event()

    async def run_once(plane: Any) -> dict[str, int]:
        await fake.run_once(plane)
        if plane.spec.name == "memory":
            memory_began.set()
            await asyncio.wait_for(second_documents_pass.wait(), timeout=10)
        elif fake.passes["documents"] == 2:
            await asyncio.wait_for(memory_began.wait(), timeout=10)
            second_documents_pass.set()
        return {}

    pauses: list[float] = []
    real_sleep = asyncio.sleep

    async def sleep(seconds: float) -> None:
        pauses.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(index_state, "build_states", fake.build_states)
    monkeypatch.setattr(build, "run_once", run_once)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    errors: list[str] = []
    out, not_ready = asyncio.run(
        restore_drill.rebuild(fake.planes, time.monotonic() + 3600, errors)
    )
    assert errors == [] and not_ready == {}
    assert {cls: r.rebuilt for cls, r in out.items()} == {"documents": 1, "memory": 1}
    assert pauses == [build.PASS_INTERVAL_SECONDS]


def test_the_pause_after_a_pass_ends_at_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _Planes({"documents": [[_state("a", vi.BUILDING, reset=3, built_for=3)]]})
    monkeypatch.setattr(index_state, "build_states", fake.build_states)
    monkeypatch.setattr(build, "run_once", fake.run_once)
    began = time.monotonic()
    out, not_ready = asyncio.run(restore_drill.rebuild(fake.planes, began + 0.2, []))
    assert time.monotonic() - began < build.PASS_INTERVAL_SECONDS / 2
    assert (out["documents"].rebuilt, fake.passes) == (0, {"documents": 1})
    assert not_ready == {"documents:acme/a": "not rebuilt"}


def test_nothing_reset_reports_no_class_and_no_rebuild_time(
    monkeypatch: pytest.MonkeyPatch, no_wait: None
) -> None:
    fake = _Planes({"documents": [[_state("a", vi.READY, reset=3, built_for=3)]], "memory": [[]]})
    monkeypatch.setattr(index_state, "build_states", fake.build_states)
    monkeypatch.setattr(build, "run_once", fake.run_once)
    assert asyncio.run(restore_drill.rebuild(fake.planes, float("inf"), [])) == ({}, {})
    assert fake.passes == {"documents": 0, "memory": 0}


def test_a_rebuild_stops_at_the_deadline_leaving_the_rest_not_rebuilt(
    monkeypatch: pytest.MonkeyPatch, no_wait: None
) -> None:
    fake = _Planes({"documents": [[_state("a", vi.BUILDING, reset=3, built_for=3)]]})
    monkeypatch.setattr(index_state, "build_states", fake.build_states)
    monkeypatch.setattr(build, "run_once", fake.run_once)
    out, not_ready = asyncio.run(restore_drill.rebuild(fake.planes, 0.0, []))
    assert out["documents"].model_dump(exclude={"seconds"}) == {
        "reset": 1,
        "rebuilt": 0,
        "failed": 0,
        "not_taken": 0,
    }
    assert not_ready == {"documents:acme/a": "not rebuilt"}


def test_a_failing_build_pass_ends_its_class(
    monkeypatch: pytest.MonkeyPatch, no_wait: None, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = _Planes({"documents": [[_state("a", vi.BUILDING, reset=3, built_for=3)]]})

    async def failing(_plane: Any) -> dict[str, int]:
        raise RuntimeError("no budget for acme")

    monkeypatch.setattr(index_state, "build_states", fake.build_states)
    monkeypatch.setattr(build, "run_once", failing)
    errors: list[str] = []
    out, not_ready = asyncio.run(restore_drill.rebuild(fake.planes, float("inf"), errors))
    assert (out["documents"].rebuilt, out["documents"].failed) == (0, 0)
    assert not_ready == {"documents:acme/a": "not rebuilt"}
    assert [e.split(":")[0] for e in errors] == ["the documents build pass failed"]
    assert "RuntimeError" in errors[0] and "acme" not in errors[0]
    assert "the documents build pass failed" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("noted", "outcome", "error"),
    [
        (
            [(RuntimeError("budget of acme unread"), "vector index budget")],
            {},
            "the documents build pass noted failures: 1 (vector index budget RuntimeError)",
        ),
        (
            [(OSError("acme/b"), "vector index build"), (OSError("acme/c"), "vector index build")],
            {"errors": 2},
            "the documents build pass noted failures: 2 (vector index build OSError)",
        ),
        ([], {"errors": 1}, "the documents build pass noted failures: 1"),
    ],
)
def test_a_pass_that_notes_a_failure_ends_its_class_and_says_why(
    noted: list[tuple[Exception, str]],
    outcome: dict[str, int],
    error: str,
    monkeypatch: pytest.MonkeyPatch,
    no_wait: None,
) -> None:
    """An unread memory budget or a namespace's failed build is noted, not raised: such a
    pass begins no build, so the class's rebuild ends rather than polling to the deadline."""
    fake = _Planes(
        {
            "documents": [
                [
                    _state("a", vi.BUILDING, reset=3, built_for=3),
                    _state("b", vi.BUILDING, reset=3, built_for=3),
                ],
                [
                    _state("a", vi.READY, reset=3, built_for=3),
                    _state("b", vi.BUILDING, reset=3, built_for=3),
                ],
            ]
        }
    )

    async def run_once(plane: Any) -> dict[str, int]:
        for e, what in noted:
            pass_context.note_failure(e, what)
        await fake.run_once(plane)
        return outcome

    monkeypatch.setattr(index_state, "build_states", fake.build_states)
    monkeypatch.setattr(build, "run_once", run_once)
    errors: list[str] = []
    out, not_ready = asyncio.run(restore_drill.rebuild(fake.planes, float("inf"), errors))
    assert fake.passes == {"documents": 1}
    assert (out["documents"].reset, out["documents"].rebuilt) == (2, 1)
    assert not_ready == {"documents:acme/b": "not rebuilt"}
    assert errors == [error]
    report = _report(
        index_rebuild=out, index_resets=2, errors=errors, timings=_timings(index_rebuild_s=1.0)
    )
    assert restore_drill.verdict(report) == ["documents: 1 of 2 reset scopes not rebuilt", error]


def test_each_build_pass_resumes_from_the_cursor_the_one_before_left(
    monkeypatch: pytest.MonkeyPatch, no_wait: None
) -> None:
    """The hourly orphan sweep leaves its time as the cursor: a pass that resumed from
    none would sweep on every pass of the drill."""
    building = _state("a", vi.BUILDING, reset=3, built_for=3)
    fake = _Planes(
        {
            "documents": [
                [building],
                [building],
                [building],
                [_state("a", vi.READY, reset=3, built_for=3)],
            ]
        }
    )
    resumed: list[str] = []

    async def run_once(plane: Any) -> dict[str, int]:
        resumed.append(pass_context.resume_cursor())
        if not resumed[-1]:
            pass_context.set_cursor("swept-at-1")
        return await fake.run_once(plane)

    async def rebuilt() -> tuple[dict[str, IndexRebuild], Any]:
        out, _ = await restore_drill.rebuild(fake.planes, float("inf"), [])
        return out, pass_context.current()

    monkeypatch.setattr(index_state, "build_states", fake.build_states)
    monkeypatch.setattr(build, "run_once", run_once)
    out, bound = asyncio.run(rebuilt())
    assert out["documents"].rebuilt == 1 and bound is None
    assert resumed == ["", "swept-at-1", "swept-at-1"]


# -- the warm-up -----------------------------------------------------------------------------


class _Store:
    """A class's index store: one stored vector per scope, its graph load, its estimate."""

    def __init__(self, *, estimate: int = 10, load_error: Exception | None = None) -> None:
        self.estimate, self.load_error = estimate, load_error

    async def stored_key(self, org: str, namespace: str, *, model: str) -> str:
        return "key-1"

    async def warm(self, org: str, namespace: str, **_: Any) -> dict[str, float]:
        if self.load_error is not None:
            raise self.load_error
        return {}

    async def parts(self, org: str, namespace: str, *, model: str) -> dict[str, int]:
        return {"estimate": self.estimate}


def _warm_planes(store: _Store, model: Any = lambda: "model-1") -> dict[str, Any]:
    return {
        "documents": SimpleNamespace(
            spec=SimpleNamespace(name="documents"), store=store, hooks=SimpleNamespace(model=model)
        )
    }


@pytest.fixture
def ready_scopes(monkeypatch: pytest.MonkeyPatch) -> None:
    async def build_states(_spec: Any) -> list[IndexState]:
        return [
            _state("docs", vi.READY, reset=1, built_for=1),
            _state("off", vi.READY, reset=1, built_for=1, method=vi.BRUTE_FORCE),
        ]

    monkeypatch.setattr(index_state, "build_states", build_states)


def test_the_warm_up_loads_each_ready_hnsw_scope_and_times_it(ready_scopes: None) -> None:
    warm, graphs = asyncio.run(restore_drill.warm_up(_warm_planes(_Store()), float("inf"), []))
    assert list(warm) == ["documents:acme/docs"] and graphs


def test_a_graph_that_does_not_load_is_not_restored(
    ready_scopes: None, capsys: pytest.CaptureFixture[str]
) -> None:
    store = _Store(load_error=RuntimeError("no index files"))
    warm, graphs = asyncio.run(restore_drill.warm_up(_warm_planes(store), float("inf"), []))
    assert warm == {} and not graphs
    assert "the graphs of documents:acme/docs did not load" in capsys.readouterr().err


def test_a_scope_that_reads_past_the_rescoring_bound_lost_its_graphs(ready_scopes: None) -> None:
    store = _Store(estimate=vi.RESCORING_BOUND_ROWS)
    warm, graphs = asyncio.run(restore_drill.warm_up(_warm_planes(store), float("inf"), []))
    assert list(warm) == ["documents:acme/docs"] and not graphs


def test_the_warm_up_stops_at_the_deadline_counting_what_it_did_not_load(
    ready_scopes: None, capsys: pytest.CaptureFixture[str]
) -> None:
    errors: list[str] = []
    warm, graphs = asyncio.run(restore_drill.warm_up(_warm_planes(_Store()), 0.0, errors))
    assert warm == {} and graphs
    assert errors == ["the warm-up stopped at the recovery time with ready indexes not loaded: 1"]
    assert errors[0] in capsys.readouterr().err
    assert restore_drill.verdict(_report(scopes_warm_s=warm, errors=errors)) == errors


def test_a_ready_build_of_an_older_reset_is_not_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reconcile reset `old` after its build: its graphs predate the reset, and the
    rebuild names it."""

    async def build_states(_spec: Any) -> list[IndexState]:
        return [
            _state("docs", vi.READY, reset=1, built_for=1),
            _state("old", vi.READY, reset=2, built_for=1),
        ]

    monkeypatch.setattr(index_state, "build_states", build_states)
    warm, graphs = asyncio.run(restore_drill.warm_up(_warm_planes(_Store()), float("inf"), []))
    assert list(warm) == ["documents:acme/docs"] and graphs


def test_a_warm_up_that_raises_leaves_no_query_tag(ready_scopes: None) -> None:
    from server.core.ch import current_query_tag

    def no_embedder() -> str:
        raise RuntimeError("no embedder configured")

    async def warm() -> str:
        with pytest.raises(RuntimeError):
            await restore_drill.warm_up(_warm_planes(_Store(), model=no_embedder), 1e18, [])
        return current_query_tag()

    assert asyncio.run(warm()) == ""


@pytest.fixture
def ivf_scopes(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Ready `ivf` scopes and the generation each serves: `held`, the generations the
    centroids table holds as `(namespace, generation)`, which a case may take one from,
    and `asked`, each one the check asked about."""

    async def build_states(_spec: Any) -> list[IndexState]:
        return [
            _ivf("served", vi.READY, reset=1, built_for=1),
            _ivf("lost", vi.READY, reset=1, built_for=1),
            _ivf("one-cluster", vi.READY, reset=1, built_for=1),
            # Reset after its build: not ready, so `rebuild` names it.
            _ivf("older", vi.READY, reset=2, built_for=1),
            _state("graph", vi.READY, reset=1, built_for=1),
        ]

    async def read_slots(_spec: Any, slots: list[str], **_: Any) -> list[dict[str, Any]]:
        assert slots == [methods.GENERATION_SLOT]
        served = {"served": "4:ab12", "lost": "6:cd34", "one-cluster": "", "older": "9:ef56"}
        return [
            {"org": "acme", "namespace": ns, "slot": slots[0], "value": v, "detail": {}}
            for ns, v in served.items()
        ]

    held = {("served", 4), ("lost", 6)}
    asked: list[tuple[str, int]] = []

    async def has_generation(
        org: str, namespace: str, cls: str, scope: str, generation: int, *, ch: Any = None
    ) -> bool:
        assert (org, cls, scope) == ("acme", "documents", "")
        asked.append((namespace, generation))
        return (namespace, generation) in held

    monkeypatch.setattr(index_state, "build_states", build_states)
    monkeypatch.setattr(index_state, "read_slots", read_slots)
    monkeypatch.setattr(vector_centroids, "has_generation", has_generation)
    return SimpleNamespace(held=held, asked=asked)


def test_every_ready_ivf_index_holding_the_centroids_it_serves_passes(
    ivf_scopes: SimpleNamespace,
) -> None:
    """Only a ready `ivf` index that serves a generation is asked about: one read as one
    cluster serves none, and one reset after its build is not ready."""
    assert asyncio.run(restore_drill.centroids_restored(_warm_planes(_Store()))) is True
    assert ivf_scopes.asked == [("served", 4), ("lost", 6)]


def test_a_ready_ivf_index_whose_centroids_did_not_restore_fails_the_check(
    ivf_scopes: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    ivf_scopes.held.discard(("lost", 6))
    assert asyncio.run(restore_drill.centroids_restored(_warm_planes(_Store()))) is False
    err = capsys.readouterr().err
    assert "documents:acme/lost lacks the centroids of the generation it serves, 6" in err
    assert "served" not in err
    report = _report(centroids_restored=False)
    assert restore_drill.verdict(report) == [
        "a ready ivf index lacks the centroids of the generation it serves: they did not "
        "restore, and its reads scan its whole copy"
    ]


def test_with_no_ready_ivf_index_the_centroid_check_reads_no_slot(
    ready_scopes: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unread(*_a: Any, **_k: Any) -> list[dict[str, Any]]:
        raise AssertionError("no generation row to read")

    monkeypatch.setattr(index_state, "read_slots", unread)
    assert asyncio.run(restore_drill.centroids_restored(_warm_planes(_Store()))) is True
    assert asyncio.run(restore_drill.centroids_restored({})) is True


@pytest.mark.skipif(clickhouse_local.CLICKHOUSE is None, reason="needs the clickhouse binary")
def test_the_centroid_read_finds_a_generation_of_any_model_in_its_scope_alone() -> None:
    setup = [
        clickhouse_local.ddl("vector_centroids"),
        "INSERT INTO loom.vector_centroids "
        "(org, namespace, vector_class, embedding_model, generation, cid, centroid, rows) "
        "VALUES ('acme', 'docs', 'documents', 'model-2', 4, 1, [0.6, 0.8], 3), "
        "('acme', 'other', 'documents', 'model-1', 6, 1, [1.0, 0.0], 1)",
    ]

    def held(namespace: str, generation: int) -> list[dict[str, Any]]:
        params = {"org": "acme", "ns": namespace, "cls": "documents", "scope": "", "g": generation}
        return clickhouse_local.run(setup, vector_centroids.HAS_GENERATION, params)

    assert held("docs", 4) == [{"held": 1}]
    assert held("docs", 6) == [] and held("other", 4) == []


def _measured(
    monkeypatch: pytest.MonkeyPatch, by_class: dict[str, Any], *, reconcile_error: bool = False
) -> Any:
    async def reconcile(*_a: Any, **_k: Any) -> int:
        if reconcile_error:
            raise RuntimeError("journal of acme unreadable")
        return 0

    monkeypatch.setattr(restore, "reconcile", reconcile)
    journal: Any = SimpleNamespace(points=[SimpleNamespace(point=NOW)], report=None)
    out = restore_drill.Measured()
    asyncio.run(restore_drill.measure(None, journal, out, deadline=float("inf"), by_class=by_class))
    return out


def test_a_warm_up_that_raises_is_a_finding_and_the_report_is_still_written(
    monkeypatch: pytest.MonkeyPatch, ready_scopes: None, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_embedder() -> str:
        raise RuntimeError("no embedder configured")

    out = _measured(monkeypatch, _warm_planes(_Store(), model=no_embedder))
    # A warm-up that did not end checked no graph: only its error fails the drill. The
    # centroid check after it still ran.
    assert out.reconcile_exit == 0 and out.graphs_restored is None
    assert out.centroids_restored is True
    assert [e.split(":")[0] for e in out.errors] == ["the warm-up failed"]
    assert "RuntimeError" in out.errors[0] and "no embedder" not in out.errors[0]
    assert "the warm-up failed" in capsys.readouterr().err


def test_a_reconcile_that_raises_is_a_finding_with_its_cause(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = _measured(monkeypatch, {}, reconcile_error=True)
    assert out.reconcile_exit == 1
    assert [e.split(":")[0] for e in out.errors] == ["the reconcile failed"]
    assert "RuntimeError" in out.errors[0] and "acme" not in out.errors[0]
    assert "the reconcile failed" in capsys.readouterr().err


def test_a_rebuild_whose_states_do_not_read_is_a_finding(monkeypatch: pytest.MonkeyPatch) -> None:
    async def unreadable(_spec: Any) -> list[IndexState]:
        raise RuntimeError("state table missing")

    monkeypatch.setattr(index_state, "build_states", unreadable)
    out = _measured(monkeypatch, _warm_planes(_Store()))
    assert out.index_rebuild == {} and out.centroids_restored is None
    assert [e.split(":")[0] for e in out.errors] == [
        "the index rebuild failed",
        "the warm-up failed",
        "the centroid check failed",
    ]


def test_the_rebuild_and_the_warm_up_take_the_class_timeouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The connection opens inside the bulk statements' deadline, which only the reconcile
    takes: the build passes and the graph loads run as on a replica."""
    from server.core.ch import statement_timeout_var
    from server.memory.store.restore_backlog import STATEMENT_TIMEOUT_S

    seen: list[tuple[str, float]] = []

    async def reconcile(*_a: Any, **_k: Any) -> int:
        seen.append(("reconcile", statement_timeout_var.get()))
        return 0

    async def build_states(spec: Any) -> list[IndexState]:
        seen.append((spec.name, statement_timeout_var.get()))
        return [_state("docs", vi.READY, reset=1, built_for=1)]

    monkeypatch.setattr(restore, "reconcile", reconcile)
    monkeypatch.setattr(index_state, "build_states", build_states)
    journal: Any = SimpleNamespace(points=[SimpleNamespace(point=NOW)], report=None)
    out = restore_drill.Measured()
    with restore.bulk_deadline(dry_run=False):
        asyncio.run(
            restore_drill.measure(
                None, journal, out, deadline=float("inf"), by_class=_warm_planes(_Store())
            )
        )
        assert statement_timeout_var.get() == STATEMENT_TIMEOUT_S
    # The rebuild's read of the scopes, then the warm-up's, then the centroid check's.
    assert seen == [("reconcile", STATEMENT_TIMEOUT_S), *[("documents", 0.0)] * 3]
    assert out.errors == [] and list(out.scopes_warm_s) == ["documents:acme/docs"]


@pytest.mark.parametrize("authority", [False, True])
def test_the_drills_reconcile_ends_each_restored_connection_asking_no_provider(
    monkeypatch: pytest.MonkeyPatch, authority: bool
) -> None:
    """Fails when the drill's options stop short of the connection cleanup: with the
    Postgres authority or without, its reconcile reaches `connected_restore.restore_all`
    with `revoke` false, so no provider revokes a grant production still serves on,
    applied, on the drill's connection, inside the drill (no outbox row), with the step
    timed into the drill's steps."""
    from server.cli import journal_replay
    from server.code.app.index import repo_registry
    from server.core import governance_journal, pg
    from server.knowledge.app import connected_restore, crawl_restore, worker_restore
    from server.knowledge.app import restore_reconcile as knowledge_reconcile
    from tests.fixtures.governance import MemoryJournalStore

    monkeypatch.setattr(pg, "enabled", lambda: authority)
    seen: dict[str, Any] = {}

    async def workers(restored: Any, *, apply: bool, ch: Any, say: Any) -> None:
        seen["workers"] = (restored, apply, ch)

    async def connections(*, apply: bool, ch: Any, revoke: bool = True) -> None:
        seen["connections"] = (apply, ch, revoke, governance_journal._drilling.get())

    async def crawls(*, apply: bool, ch: Any) -> None:
        seen["crawls"] = (apply, ch)

    monkeypatch.setattr(worker_restore, "restore_all", workers)
    monkeypatch.setattr(connected_restore, "restore_all", connections)
    monkeypatch.setattr(crawl_restore, "restore_all", crawls)
    nothing = AsyncMock(return_value=None)
    monkeypatch.setattr(restore, "_refusal", AsyncMock(return_value=""))
    monkeypatch.setattr(restore, "_journal_ready", AsyncMock(return_value=0))
    monkeypatch.setattr(restore, "_record_restore", nothing)
    # Under the authority: the steps before the cleanup, and the legal holds' after it,
    # whose refusal ends the run there.
    monkeypatch.setattr(restore, "_listed", AsyncMock(return_value=([], [], [], [], 0)))
    monkeypatch.setattr(restore, "_print_republication", nothing)
    monkeypatch.setattr(restore, "_code_repos_mirror", nothing)
    monkeypatch.setattr(restore, "_access_heads", nothing)
    monkeypatch.setattr(repo_registry, "read_registry", AsyncMock(return_value=True))
    monkeypatch.setattr(knowledge_reconcile, "hold", AsyncMock(return_value=0))
    behind = AsyncMock(return_value=knowledge_reconcile.Behind(0, []))
    monkeypatch.setattr(knowledge_reconcile, "hold_documents_behind", behind)
    monkeypatch.setattr(knowledge_reconcile, "past_horizon", AsyncMock(return_value=[]))
    monkeypatch.setattr(knowledge_reconcile, "held_sources", AsyncMock(return_value=[]))
    monkeypatch.setattr(restore, "_legal_holds", nothing)
    points = journal_replay.parse_points([NOW.isoformat()])
    report = journal_replay.new_report("clickhouse", points, apply=True, store="bucket")
    journal = journal_replay.JournalRun(points, report, MemoryJournalStore(), read_only=True)
    ch, out = object(), restore_drill.Measured()
    asyncio.run(restore_drill.measure(ch, journal, out, deadline=float("inf"), by_class={}))
    assert seen["connections"] == (True, ch, False, True)
    assert seen["workers"] == ("clickhouse" if authority else None, True, ch)
    assert seen["crawls"] == (True, ch)
    assert "source_cleanup" in [s.step for s in out.reconcile_steps]


# -- record ----------------------------------------------------------------------------------


def test_record_writes_the_drill_row_without_the_scope_ids(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    report = _report(
        verdict="failed",
        reasons=["the reconcile exited 1: its report names why"],
        scopes_not_ready={"documents:acme/docs": "held before the drill"},
    )
    path = tmp_path / "drill.json"
    path.write_text(report.model_dump_json())
    written: list[Any] = []

    class _CH:
        async def insert(
            self, table: str, rows: list[dict[str, Any]], settings: Any = None
        ) -> None:
            written.append((table, rows))

    monkeypatch.setattr(restore_drill, "run_connected", lambda go, **_: asyncio.run(go(_CH())))
    args = argparse.Namespace(report=str(path))
    assert restore_drill._cmd_record(args) == 0
    ((table, (row,)),) = written
    assert table == backup_points.TABLE
    assert row["table_group"] == "drill" and row["status"] == "failed"
    assert row["point"] == POINT and row["finished_at"] == NOW.replace(tzinfo=None)
    detail = json.loads(row["detail"])
    assert "scopes_warm_s" not in detail and "scopes_not_ready" not in detail
    assert detail["loom_version"] == __version__ and detail["capacity_class"] == "10m"
    assert detail["reasons"] == ["the reconcile exited 1: its report names why"]
    passed = restore_drill.drill_row(_report(), actor="cli:op")
    assert passed.status == "completed"


def test_record_refuses_a_file_that_is_not_a_drill_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "drill.json"
    path.write_text(json.dumps({"format": "loom-restore-report", "version": 1}))
    assert restore_drill._cmd_record(argparse.Namespace(report=str(path))) == 2
    assert "not a restore drill report" in capsys.readouterr().err


def _probe(monkeypatch: pytest.MonkeyPatch, statuses: list[str]) -> list[Any]:
    def query(sql: str) -> Any:
        assert sql == backup_points.LATEST_DRILL_STATUS_SQL
        return SimpleNamespace(column_names=["status"], result_rows=[[s] for s in statuses])

    monkeypatch.setattr(otel_probes, "_probe_client", lambda: SimpleNamespace(query=query))
    return otel_probes._probe_restore_drill()["restore_drill_failed"]


def test_the_alerts_reading_follows_the_newest_drill_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its status alone: the detail, which the doctor line parses, is never read here."""
    assert _probe(monkeypatch, []) == []
    assert _probe(monkeypatch, ["failed"]) == [(1.0, {})]
    assert _probe(monkeypatch, ["completed"]) == [(0.0, {})]


def test_the_doctor_line_reads_the_newest_drill(monkeypatch: pytest.MonkeyPatch) -> None:
    from server.cli import doctor

    ended = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=2)
    failed = _report(
        timings=_timings(index_rebuild_s=4 * 3600), verdict="failed", reasons=["total past"]
    )
    answers: list[Any] = [
        [],
        [
            {
                "status": "completed",
                "finished_at": f"{ended:%Y-%m-%d %H:%M:%S.000}",
                "detail": json.dumps(drill_row(_report(), actor="cli:op").detail),
            }
        ],
        [
            {
                "status": "failed",
                "finished_at": f"{ended:%Y-%m-%d %H:%M:%S.000}",
                "detail": json.dumps(drill_row(failed, actor="cli:op").detail),
            }
        ],
        RuntimeError("HTTP 404: Table loom.backup_points does not exist"),
    ]

    def query(_settings: Any, sql: str, _params: Any) -> Any:
        assert sql.startswith(backup_points.LATEST_DRILL_SQL)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(doctor, "_doctor_ch_query", query)
    lines = [doctor._doctor_restore_drill_check(settings) for _ in range(4)]
    assert [(name, grade) for name, grade, _ in lines] == [
        ("restore_drill", doctor.WARN),
        ("restore_drill", doctor.PASS),
        ("restore_drill", doctor.FAIL),
        ("restore_drill", doctor.WARN),
    ]
    assert lines[0][2].startswith("none recorded: run loom restore-drill each release")
    assert lines[1][2] == "passed 2h ago (10m, 6m of 4h, 4 index scopes rebuilt in 1m)"
    assert (
        lines[2][2] == "failed 2h ago (10m, 4h05m of 4h, 4 index scopes rebuilt in 4h): total past"
    )
    assert lines[3][2].startswith("could not read loom.backup_points")


def test_the_doctor_line_reads_no_drill_on_loom_lite(monkeypatch: pytest.MonkeyPatch) -> None:
    from server.cli import doctor

    def query(*_: Any) -> Any:
        raise AssertionError("Loom Lite has no native backup to drill")

    monkeypatch.setattr(settings, "storage", "chdb")
    monkeypatch.setattr(doctor, "_doctor_ch_query", query)
    assert doctor._doctor_restore_drill_check(settings) == ("restore_drill", doctor.PASS, LITE)


@pytest.mark.skipif(clickhouse_local.CLICKHOUSE is None, reason="needs the clickhouse binary")
def test_the_newest_drill_by_its_end_is_read_and_no_backup_read_takes_a_drill() -> None:
    rows = [
        ("drill", "2026-06-01 08:00:00", "2026-06-01 09:00:00", "failed"),
        ("drill", "2026-06-01 08:00:00", "2026-06-02 09:00:00", "completed"),
        ("drill", "2026-05-30 08:00:00", "2026-05-31 09:00:00", "failed"),
        ("governance", "2026-06-03 08:00:00", "2026-06-03 09:00:00", "completed"),
    ]
    values = ", ".join(f"('{g}', '{p}', '{p}', '{f}', '{s}')" for g, p, f, s in rows)
    setup = [
        clickhouse_local.ddl("backup_points"),
        "INSERT INTO loom.backup_points (table_group, point, started_at, finished_at, status) "
        f"VALUES {values}",
    ]
    drill = backup_points.drill_of(clickhouse_local.run(setup, backup_points.LATEST_DRILL_SQL))
    assert drill is not None and drill.passed
    assert drill.finished_at == datetime(2026, 6, 2, 9, 0)
    status = clickhouse_local.run(setup, backup_points.LATEST_DRILL_STATUS_SQL)
    assert status == [{"status": "completed"}]
    heads = backup_points.head_rows(clickhouse_local.run(setup, backup_points.RESTORABLE_SQL))
    assert [h.table_group for h in heads] == ["governance"]


# -- run -------------------------------------------------------------------------------------


@pytest.fixture
def drill_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """`run` with the restore, the reconcile and the build planes faked: what each saw."""
    seen: dict[str, Any] = {"connections": 0, "restore_loop": None}

    def restore_groups(pairs: Any, *, apply: bool, timings: list[StepTime]) -> int:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            seen["restore_loop"] = False
        else:
            seen["restore_loop"] = True
        seen["pairs"] = list(pairs)
        timings += [
            StepTime(step="migrate", started="", seconds=10.0),
            StepTime(step="restore", started="", seconds=100.0),
            StepTime(step="migrate", started="", seconds=5.0),
        ]
        return int(seen.get("restore_code", 0))

    async def reconcile(restored: str, point: datetime, **kwargs: Any) -> int:
        seen["reconcile"] = (restored, point, kwargs["apply"], kwargs["journal"].read_only)
        seen["revoke"] = kwargs["revoke"]
        kwargs["steps"].append(StepTime(step="journal_census", started="", seconds=2.0))
        return 0

    def run_connected(go: Any, **_: Any) -> Any:
        seen["connections"] += 1
        return asyncio.run(go(object()))

    monkeypatch.setattr(backup, "restore_groups", restore_groups)
    monkeypatch.setattr(restore, "reconcile", reconcile)
    monkeypatch.setattr(restore_drill, "run_connected", run_connected)
    monkeypatch.setattr(restore_drill, "planes", dict)
    monkeypatch.setattr(journal_store, "configured", lambda: "")
    return seen


def test_run_restores_with_no_loop_then_runs_every_later_step_on_one_connection(
    drill_env: dict[str, Any], tmp_path: Path
) -> None:
    path = tmp_path / "drill.json"
    assert restore_drill.run("10m", PATHS, path) == 0
    assert drill_env["restore_loop"] is False and drill_env["pairs"] == PATHS
    assert drill_env["connections"] == 1
    restored, point, apply, read_only = drill_env["reconcile"]
    assert (restored, point, apply, read_only) == (
        "clickhouse",
        POINT.replace(tzinfo=UTC),
        True,
        True,
    )
    # The copy's connected accounts end on the drill deployment alone: no provider revokes
    # a grant production still serves on.
    assert drill_env["revoke"] is False
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    report = DrillReport.model_validate_json(path.read_text())
    assert report.loom_version == __version__
    assert report.verdict == "passed" and report.index_rebuild == {}
    assert report.timings.migrate_s == 15.0 and report.timings.restore_s == 100.0
    assert report.timings.census_s == 2.0 and report.timings.index_rebuild_s < 1.0
    assert report.points == {g: POINT.replace(tzinfo=UTC) for g in GROUPS}
    assert report.bound_s == RECOVERY_TIME["10m"].total_seconds()
    assert report.scopes_not_ready == {}
    assert (tmp_path / "drill.json.reconcile.json").exists()


def test_a_connection_that_fails_after_the_restore_still_writes_both_reports(
    drill_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`run_connected` refuses with a SystemExit when it cannot connect: the drill still
    writes both reports, the reconcile's exit 2, as no record was replayed, and the drill's
    none, as the reconcile never began."""

    def run_connected(go: Any, **_: Any) -> Any:
        drill_env["connections"] += 1
        raise ClickHouseUnreachable(
            "  ✗ could not connect to ClickHouse at ch.example.com:8123 (refused): run this "
            "where the deployment's LOOM_CH_* settings are set"
        )

    monkeypatch.setattr(restore_drill, "run_connected", run_connected)
    path = tmp_path / "drill.json"
    assert restore_drill.run("10m", PATHS, path) == 1
    report = DrillReport.model_validate_json(path.read_text())
    assert report.verdict == "failed" and report.reconcile_exit is None
    assert report.errors == ["the connection failed: ClickHouseUnreachable"]
    assert report.reasons == report.errors
    assert report.timings.migrate_s == 15.0 and report.timings.restore_s == 100.0
    reconciled = json.loads((tmp_path / "drill.json.reconcile.json").read_text())
    assert restore._UNMET[2] in reconciled["recovery_target_reasons"]
    err = capsys.readouterr().err
    assert "the connection failed" in err and "could not connect to ClickHouse" in err


def test_a_refused_restore_stops_the_drill_with_no_report(
    drill_env: dict[str, Any], tmp_path: Path
) -> None:
    drill_env["restore_code"] = 2
    path = tmp_path / "drill.json"
    assert restore_drill.run("10m", PATHS, path) == 2
    assert drill_env["connections"] == 0 and not path.exists()
    assert not (tmp_path / "drill.json.reconcile.json").exists()


def test_backups_that_do_not_restore_fail_the_drill_with_both_reports(
    drill_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A RESTORE that did not end restored, or a migrate that failed, exits 1 once the
    restore timed a step: the drill connects no further and writes a failed report that
    `record` takes, so the alert fires. The reason is the restore's alone: no reconcile
    began and no graph was checked."""
    drill_env["restore_code"] = 1
    path = tmp_path / "drill.json"
    assert restore_drill.run("10m", PATHS, path) == 1
    assert drill_env["connections"] == 0 and "reconcile" not in drill_env
    report = DrillReport.model_validate_json(path.read_text())
    assert (
        report.verdict,
        report.reconcile_exit,
        report.graphs_restored,
        report.centroids_restored,
    ) == ("failed", None, None, None)
    assert report.errors == report.reasons == ["the restore exited 1"]
    assert report.timings.migrate_s == 15.0 and report.timings.restore_s == 100.0
    assert report.points == {g: POINT.replace(tzinfo=UTC) for g in GROUPS}
    assert report.index_rebuild == {}
    reconciled = json.loads((tmp_path / "drill.json.reconcile.json").read_text())
    assert restore._UNMET[2] in reconciled["recovery_target_reasons"]
    assert "the restore exited 1" in capsys.readouterr().err
    written: list[Any] = []

    class _CH:
        async def insert(
            self, table: str, rows: list[dict[str, Any]], settings: Any = None
        ) -> None:
            written.extend(rows)

    monkeypatch.setattr(restore_drill, "run_connected", lambda go, **_: asyncio.run(go(_CH())))
    assert restore_drill._cmd_record(argparse.Namespace(report=str(path))) == 0
    (row,) = written
    assert (row["table_group"], row["status"]) == ("drill", "failed")


def test_a_drill_clickhouse_the_restore_cannot_reach_stops_the_drill_with_no_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The restore's connect to the drill's own ClickHouse fails before its first migrate,
    which says nothing of the backups: the drill stops as for a refused restore, with no
    report that `record` could take."""

    def unreachable() -> None:
        raise preflight.PreflightError("cannot reach ClickHouse: connection refused")

    monkeypatch.setattr(settings, "backup_destination", "disk:backups")
    monkeypatch.setattr(preflight, "connect", unreachable)
    monkeypatch.setattr(backup, "_migrate", lambda _head: pytest.fail("migrated"))
    path = tmp_path / "drill.json"
    assert restore_drill.run("10m", PATHS, path) == 2
    assert not path.exists() and not (tmp_path / "drill.json.reconcile.json").exists()
    err = capsys.readouterr().err
    assert "loom backup restore: cannot reach ClickHouse" in err
    assert "the restore could not reach the drill's ClickHouse" in err


def test_run_refuses_inside_an_event_loop(tmp_path: Path) -> None:
    async def inside() -> None:
        restore_drill.run("10m", PATHS, tmp_path / "drill.json")

    with pytest.raises(RuntimeError, match="no event loop running"):
        asyncio.run(inside())


@pytest.mark.parametrize(
    ("argv", "why"),
    [
        (["--from", f"governance={PATHS[0][1]}"], "a drill restores every group"),
        (["--from", "staging=x"], f"name a group ({', '.join(GROUPS)})"),
        (
            [*(f"--from={g}={p}" for g, p in PATHS[:2]), "--from", "content=nope"],
            "loom restore-drill run: nope is not a path loom backup run wrote",
        ),
        (
            [f"--from={g}={p}" for g, p in (PATHS[0], PATHS[1], ("content", PATHS[1][1]))],
            f"--from content={PATHS[1][1]}: the path holds a memory backup",
        ),
        (
            [
                *(f"--from={g}={p}" for g, p in PATHS[:2]),
                f"--from=content={backup_path('content', POINT, HEAD - 1, None, retake=False)}",
            ],
            f"the paths carry migration heads {HEAD - 1} (content) and {HEAD} (governance, memory)",
        ),
        ([f"--from={g}={p}" for g, p in PATHS], "LOOM_GOVERNANCE_JOURNAL_STORE"),
    ],
)
def test_run_refuses_a_partial_or_unreadable_source_list(
    argv: list[str],
    why: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(journal_store, "configured", lambda: "")
    parser = argparse.ArgumentParser()
    restore_drill._add_restore_drill_parser(parser.add_subparsers(dest="cmd"))
    args = parser.parse_args(
        [
            "restore-drill",
            "run",
            "--capacity-class",
            "10m",
            "--report",
            str(tmp_path / "d.json"),
            *argv,
        ]
    )
    assert args.func(args) == 2
    err = capsys.readouterr().err
    assert why in err and "loom backup restore" not in err


def _run_args(report: Path) -> argparse.Namespace:
    return argparse.Namespace(
        capacity_class="10m", sources=[f"{g}={p}" for g, p in PATHS], report=str(report)
    )


@pytest.fixture
def startable(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """A drill whose every check before the restore passes: each run it starts."""
    from server.core import object_store

    ran: list[Any] = []

    def run(*args: Any) -> int:
        ran.append(args)
        return 0

    monkeypatch.setattr(journal_store, "configured", lambda: "bucket")
    monkeypatch.setattr(object_store, "require_client", lambda: None)
    monkeypatch.setattr(restore_drill, "run", run)
    return ran


def test_run_refuses_only_a_file_it_would_write(
    startable: list[Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "drill.json"
    # The drill writes no text beside its own report: one left there is no refusal.
    (tmp_path / "drill.json.txt").write_text("")
    assert restore_drill._cmd_run(_run_args(report)) == 0 and len(startable) == 1
    for taken in (report, tmp_path / "drill.json.reconcile.json.txt"):
        taken.write_text("")
        assert restore_drill._cmd_run(_run_args(report)) == 2
        assert f"--report: {taken} exists" in capsys.readouterr().err
        taken.unlink()
    assert len(startable) == 1


def test_a_missing_bucket_client_is_one_reason(
    startable: list[Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from server.core import object_store

    def require_client() -> None:
        raise RuntimeError("LOOM_DOCUMENT_S3_BUCKET needs boto3 (the `aws` extra)")

    monkeypatch.setattr(object_store, "require_client", require_client)
    assert restore_drill._cmd_run(_run_args(tmp_path / "drill.json")) == 2
    assert capsys.readouterr().err.splitlines() == [
        "loom restore-drill run: LOOM_DOCUMENT_S3_BUCKET needs boto3 (the `aws` extra): an "
        "erasure the reconcile runs again lists the document bucket"
    ]
    assert startable == []


# -- a Postgres that serves ---------------------------------------------------------------


@pytest.fixture
def drill_postgres(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The drill under the Postgres authority, its leases table answering `state`."""
    from server.core import leases, pg

    state: dict[str, Any] = {"table": True, "live": 0, "error": None, "closed": 0}

    async def fetchval(_sql: str, *_a: Any) -> Any:
        if state["error"] is not None:
            raise state["error"]
        return state["table"]

    async def live_rows(_prefix: str) -> int:
        return int(state["live"])

    async def close_pool() -> None:
        state["closed"] += 1

    monkeypatch.setattr(pg, "enabled", lambda: True)
    monkeypatch.setattr(pg, "fetchval", fetchval)
    monkeypatch.setattr(pg, "close_pool", close_pool)
    monkeypatch.setattr(leases, "live_rows", live_rows)
    return state


def test_a_postgres_with_live_leases_is_a_running_deployments(
    drill_postgres: dict[str, Any],
) -> None:
    assert restore_drill._postgres_serves() == ""
    drill_postgres["live"] = 2
    assert restore_drill._postgres_serves() == restore_drill.LIVE_LEASES
    drill_postgres["table"] = False  # not migrated yet: no process holds a lease there
    assert restore_drill._postgres_serves() == ""
    drill_postgres["error"] = OSError("connection refused")
    assert restore_drill._postgres_serves().startswith(
        "the leases of LOOM_PG_DSN could not be read"
    )
    assert drill_postgres["closed"] == 4


def test_a_serving_postgres_refuses_the_drill_before_the_restore(
    drill_postgres: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from server.core import object_store

    def restore_groups(*_a: Any, **_k: Any) -> int:
        raise AssertionError("the restore ran against a serving Postgres")

    drill_postgres["live"] = 1
    monkeypatch.setattr(backup, "restore_groups", restore_groups)
    monkeypatch.setattr(journal_store, "configured", lambda: "bucket")
    monkeypatch.setattr(object_store, "require_client", lambda: None)
    path = tmp_path / "drill.json"
    assert restore_drill._cmd_run(_run_args(path)) == 2
    assert restore_drill.LIVE_LEASES in capsys.readouterr().err
    assert not path.exists()
