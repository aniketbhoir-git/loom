"""Test builders for code-plane configuration."""

from __future__ import annotations

import gc
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from server.code.domain.index.repos import RepoConfig


def git_config(env: dict[str, str]) -> dict[str, str]:
    """The `-c key=value` pairs an environment hands git (`GIT_CONFIG_KEY_i`)."""
    n = int(env.get("GIT_CONFIG_COUNT", "0"))
    return {env[f"GIT_CONFIG_KEY_{i}"]: env[f"GIT_CONFIG_VALUE_{i}"] for i in range(n)}


def repo_config(**overrides: Any) -> RepoConfig:
    """A `RepoConfig` the way the scalar settings build one: the bare clone and the
    checkout come from `code_git_dir` / `code_scip_checkout_dir` as they stand when it
    is built, every other field from the keyword arguments or the dataclass default."""
    from server.settings import settings

    fields: dict[str, Any] = {
        "org": "o",
        "namespace": "code-x",
        "repo": "Org/Repo",
        "git_dir": settings.code_git_dir,
        "git_remote": "",
        "git_branch": "",
        "path_prefixes": (),
        "github_token": "",
        "scip_checkout_dir": settings.code_scip_checkout_dir,
    }
    fields.update(overrides)
    return RepoConfig(**fields)


def _linear_failure_context() -> dict[str, Any]:
    """Cumulative worker state after failure, separate from individual sample costs."""
    return {
        "process_cpu_ns_at_failure": time.process_time_ns(),
        "monotonic_ns_at_failure": time.monotonic_ns(),
        "allocated_blocks_at_failure": sys.getallocatedblocks(),
        "gc_enabled_at_failure": gc.isenabled(),
        "gc_threshold_at_failure": gc.get_threshold(),
        "gc_count_at_failure": gc.get_count(),
        "gc_stats_at_failure": gc.get_stats(),
        "trace_active_at_failure": sys.gettrace() is not None,
        "profile_active_at_failure": sys.getprofile() is not None,
    }


def linear_sample_context() -> dict[str, Any]:
    """State outside a cost call. Clock deltas include the observer's own work and, when the
    call runs in `untraced`, its collection before the call and restore after it."""
    try:
        return {
            "process_cpu_ns": time.process_time_ns(),
            "monotonic_ns": time.monotonic_ns(),
            "thread_cpu_ns": time.thread_time_ns(),
            "allocated_blocks": sys.getallocatedblocks(),
            "gc_enabled": gc.isenabled(),
            "gc_count": gc.get_count(),
            "trace_active": sys.gettrace() is not None,
            "profile_active": sys.getprofile() is not None,
        }
    except Exception as error:  # noqa: BLE001 — observation must not change the cost judge
        return {"context_error": type(error).__name__}


def middle(
    pairs: list[tuple[float, float]], over: Callable[[float, float], bool]
) -> tuple[float, float]:
    """The (small, big) pair of times a linear-cost judge reads: the middle one, once the
    pairs are ordered with those not over first (`over` is the judge's own test of one
    pair) and each group by growth. So a step is over when most of its pairs are: two of
    three.

    Each pair is a size and 4 times it, timed back to back. One run far from its
    neighbours, fast or slow, changes one pair, and the other two outvote it. A minimum
    taken at each size apart keeps one fast small-size run, which no later run can undo,
    and a linear cost then reads as over 8 times; the pair that grew least keeps one slow
    small-size run, and a quadratic cost then reads as under 8 times."""
    ranked = sorted(pairs, key=lambda p: (over(*p), p[1] / max(p[0], 1e-9)))
    return ranked[(len(ranked) - 1) // 2]


def assert_linear(
    cost: Callable[[Any], float],
    small: Any,
    big: Any,
    *,
    ratio: float = 8.0,
    floor: float = 0.0,
) -> None:
    """`cost(big)` is under `ratio` times `cost(small)` (8 suits 4 times the size: a
    quadratic one takes 16) or under `floor` seconds. The two are timed back to back; a
    pair over `ratio` is timed twice more, and the cost fails when two of the three pairs
    do (`middle`). No absolute bound: a linear cost at `big` takes several times as long
    on a slow runner as on a fast one. Each call runs `untraced`, so a full collection
    over earlier tests' heap or coverage's tracer is not counted as the code's cost; the
    code a judged call runs is therefore not recorded by coverage, so cover its branches
    with ordinary small-input tests."""
    samples: list[dict[str, Any]] = []
    original = cost

    def observed(size: Any) -> float:
        before = linear_sample_context()
        with untraced():
            value = original(size)
        samples.append({"cost_s": value, "before": before, "after": linear_sample_context()})
        return value

    def over(a: float, b: float) -> bool:
        return b >= ratio * a and b >= floor

    cost = observed
    pairs = [(cost(small), cost(big))]
    if pairs[0][1] > ratio * pairs[0][0]:
        pairs += [(cost(small), cost(big)) for _ in range(2)]
    a, b = middle(pairs, over)
    try:
        assert not over(a, b), (a, b)
    except AssertionError as error:
        try:
            # JSON encoding and cumulative context follow the failed judge.
            import json

            context = {**_linear_failure_context(), "samples": samples}
            note = "linear_cost_context=" + json.dumps(context, sort_keys=True)
        except Exception as context_error:  # Preserve the failed judge.
            error.add_note("linear_cost_context_error=" + type(context_error).__name__)
            raise error from context_error
        error.add_note(note)
        raise


@contextmanager
def untraced() -> Iterator[None]:
    """This thread's tracer and the garbage collector off, so a coverage run times the
    code, not the tracer (about three times its cost), nor a full collection walking
    every earlier test's heap. Only this thread's tracer: other threads stay measured.
    The collector's total cost grows linearly with what the code allocates, so leaving
    it out hides no super-linear cost. Both come back as they were."""
    previous = sys.gettrace()
    collecting = gc.isenabled()
    sys.settrace(None)
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        if collecting:
            gc.enable()
        sys.settrace(previous)


def grows_linearly(run: Callable[[int], object], small: int, big: int) -> None:
    """`run(big)` costs under 8 times `run(small)` at 4 times the size, or under 50 ms,
    as `assert_linear` checks."""

    def cost(n: int) -> float:
        t0 = time.perf_counter()
        run(n)
        return time.perf_counter() - t0

    assert_linear(cost, small, big, floor=0.05)


def ample_disk_space(monkeypatch: Any) -> None:
    """Report far more free space than the code-index disk reserve to every
    `shutil.disk_usage` call, so a full index reaches its harness on any host."""
    from types import SimpleNamespace

    from server.code.app.index import disk_reserve

    monkeypatch.setattr(disk_reserve.shutil, "disk_usage", lambda path: SimpleNamespace(free=2**60))
