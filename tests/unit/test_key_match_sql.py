"""The key-match arm's statements, run on clickhouse-local against the real
`loom.memory_embeddings`: at most `per_key` rows of a key, in one order however the parts
are read; a key is split at `_` and at whitespace before it is stemmed, as `key_parts`
splits it, and a key without whitespace reads as it did at the `_` split alone."""

from __future__ import annotations

import math

import pytest

from server.core.label_scope import LabelScope
from server.memory.app.search.key_match import key_match_query_stems, key_parts
from server.memory.app.search.sql import (
    KEY_PARTS,
    key_match_component_sql,
    key_match_precheck_sql,
    key_match_sql,
)
from tests.unit.clickhouse_local import CLICKHOUSE, EMBEDDINGS, VECTOR, run

# The plain label scope of the namespace the inputs name.
_LABEL = LabelScope(targets=("n",))
# The namespace names the key-match statements read, as the statements bind them here.
_NAMES = "namespace = {ns:String}"

pytestmark = pytest.mark.skipif(CLICKHOUSE is None, reason="clickhouse binary not installed")


def _row(
    session: str,
    key: str = "user_task_worktree",
    scope: str = "private",
    *,
    verified: int = 0,
    status: str = "active",
    removed: tuple[str, ...] = (),
) -> str:
    return (
        "INSERT INTO loom.memory_embeddings (org, namespace, agent, user_id, session_id,"
        " memory_key, memory_type, scope, content_excerpt, embedding, memory_key_embedding,"
        " embedding_model, embedding_dim, version, verified, status, reach_removed) VALUES"
        f" ('o', 'n', 'a', 'u', '{session}', '{key}', 'semantic', '{scope}', 'the worktree',"
        f" {VECTOR}, {VECTOR}, 'm', 3072, 1, {verified}, '{status}', {list(removed)})"
    )


_SQL = key_match_sql("e.org = {org:String} AND e.tombstoned_at IS NULL", _NAMES)


def _params(**kw: int) -> dict[str, object]:
    return {
        "org": "o",
        "ns": "n",
        "stems": ["user", "task", "worktre"],
        "qv": [0.1] * 3072,
        "min_strength": 0.0,
        **kw,
    }


def _setup(*rows: str) -> list[str]:
    return [*EMBEDDINGS, *rows]


def test_rows_of_one_key_that_tie_keep_one_order() -> None:
    # one value in four sessions: the same strength and the same vector
    setup = _setup(*(_row(s) for s in ("s4", "s2", "s3", "s1")))
    rows = run(setup, _SQL, _params(per_key=3, limit=10))
    assert [r["session_id"] for r in rows] == ["s1", "s2", "s3"]


def test_the_replaced_rows_of_a_key_are_bounded_apart() -> None:
    """Fails when the replaced rows of a key, first in the order, fill its places and the
    row that holds never reaches the pool."""
    setup = _setup(_row("s1", status="superseded"), _row("s2", status="superseded"), _row("s3"))
    rows = run(setup, _SQL, _params(per_key=1, limit=10))
    assert [(r["session_id"], r["status"]) for r in rows] == [
        ("s1", "superseded"),
        ("s3", "active"),
    ]


def test_two_keys_that_tie_keep_one_order_at_the_limit() -> None:
    # a shared row sorts after a private one in the table's key, so FINAL reads
    # `worktree_task_user` first; only the memory_key tiebreak puts `user_task_worktree` first
    setup = _setup(
        _row("s1", "user_task_worktree", scope="shared"), _row("s1", "worktree_task_user")
    )
    rows = run(setup, _SQL, _params(per_key=3, limit=1))
    assert [r["memory_key"] for r in rows] == ["user_task_worktree"]


# A key with whitespace in a part (`stem()` refuses one) beside one split at `_` alone.
_SPACED = ("communication style", "user_communication_style")


def test_a_key_with_whitespace_is_split_before_it_is_stemmed() -> None:
    setup = _setup(*(_row("s1", key) for key in _SPACED))
    params = {**_params(per_key=3, limit=10), "stems": key_match_query_stems("communication style")}
    assert run(setup, key_match_precheck_sql(_NAMES), params) == [{"any_key": 1}]
    alone = _setup(_row("s1", "communication style"))
    assert run(alone, key_match_precheck_sql(_NAMES), params) == [{"any_key": 1}]
    assert sorted(r["memory_key"] for r in run(setup, _SQL, params)) == sorted(_SPACED)
    component = key_match_component_sql("e.org = {org:String} AND e.tombstoned_at IS NULL", _NAMES)
    rows = run(setup, component, {**params, "pool_keys": list(_SPACED)})
    assert sorted(r["memory_key"] for r in rows) == sorted(_SPACED)


def test_key_parts_in_python_are_the_statements_parts_for_an_ascii_key() -> None:
    keys = [
        "user_task_worktree",
        "a__b",
        "_lead",
        "communication style",
        "x\ty\nz",
        "p/q-r s",
        # each escape in the statement's literal is whitespace, not its letter
        "pref\x0bvim\x0cfoo\rbar_vfr",
    ]
    rows = run(
        [],
        f"SELECT {KEY_PARTS} AS parts FROM (SELECT arrayJoin({{keys:Array(String)}}) AS memory_key)",
        {"keys": keys},
    )
    assert [r["parts"] for r in rows] == [key_parts(k) for k in keys]


_KEYS = (
    "user_task_worktree",
    "worktree_path",
    "user_prs_open_count",
    "pr_review_policy",
    "a__task",
    "_task_lead",
    "Task_Owner",
    "pref/editor_theme",
    "ci-run_flaky_tests",
)


@pytest.mark.parametrize(
    ("query", "keys"),
    [
        ("task worktree path", ["worktree_path", "user_task_worktree"]),
        # `pref/editor` stays one part: one of two matched
        ("editor theme", []),
        ("flaky CI tests", ["ci-run_flaky_tests"]),
    ],
)
def test_a_key_without_whitespace_reads_as_it_did_at_the_underscore_split(
    query: str, keys: list[str], tmp_path
) -> None:
    """Every statement returns the same rows, in the same order, as it did when keys were
    split at `_` alone: their parts, counts and document frequencies are unchanged."""
    run(_setup(*(_row(f"s{i % 3}", key) for i, key in enumerate(_KEYS))), "SELECT 1", path=tmp_path)
    params = {**_params(per_key=3, limit=10), "stems": key_match_query_stems(query)}
    where = "e.org = {org:String} AND e.tombstoned_at IS NULL"
    statements = [
        (key_match_precheck_sql(_NAMES), params),
        (_SQL, params),
        (key_match_component_sql(where, _NAMES), {**params, "pool_keys": list(_KEYS)}),
    ]
    for sql, p in statements:
        before = sql.replace(KEY_PARTS, "splitByChar('_', lower(memory_key))")
        assert before != sql
        assert run([], sql, p, path=tmp_path) == run([], before, p, path=tmp_path)
    assert [r["memory_key"] for r in run([], _SQL, params, path=tmp_path)] == keys


def test_a_key_is_weighed_by_its_stems_inverse_frequency_in_both_statements(tmp_path) -> None:
    """Nine live keys; `path` is in one, `task` in four, `worktre` in two."""
    run(_setup(*(_row(f"s{i % 3}", key) for i, key in enumerate(_KEYS))), "SELECT 1", path=tmp_path)
    params = {**_params(per_key=1, limit=10), "stems": key_match_query_stems("task worktree path")}
    path, task, worktre = math.log(1 + 9 / 1), math.log(1 + 9 / 4), math.log(1 + 9 / 2)
    expected = {
        "worktree_path": pytest.approx((path + worktre) / (path + task + worktre)),
        "user_task_worktree": pytest.approx((task + worktre) / (path + task + worktre)),
    }
    wide = {r["memory_key"]: r["strength"] for r in run([], _SQL, params, path=tmp_path)}
    component = key_match_component_sql("e.org = {org:String} AND e.tombstoned_at IS NULL", _NAMES)
    pooled = run([], component, {**params, "pool_keys": list(_KEYS)}, path=tmp_path)
    assert wide == expected
    assert {r["memory_key"]: r["strength"] for r in pooled} == expected


def test_both_statements_run_the_arms_own_where_under_reviewed_only() -> None:
    """The arm's where-builder names columns of the alias `e`, and the component statement
    reads a column list: a column the builder names and the list leaves out fails here."""
    from server.memory.api.models_search import MemorySearchInput
    from server.memory.app.search.sql import _key_match_where

    setup = _setup(_row("s1", verified=1), _row("s2", "worktree_task_user"))
    params = {**_params(per_key=3, limit=10), "model": "m"}
    request = MemorySearchInput(org="o", namespace="n", query="q", reviewed_only=True)
    where = " AND ".join(_key_match_where(request, params, _LABEL))
    assert "e.verified = 1" in where
    pool = {**params, "pool_keys": ["user_task_worktree", "worktree_task_user"]}
    assert [r["memory_key"] for r in run(setup, key_match_sql(where, _NAMES), params)] == [
        "user_task_worktree"
    ]
    assert [r["memory_key"] for r in run(setup, key_match_component_sql(where, _NAMES), pool)] == [
        "user_task_worktree"
    ]
    # without the field both keys are scored: the predicate did the narrowing
    plain = " AND ".join(
        _key_match_where(request.model_copy(update={"reviewed_only": False}), params, _LABEL)
    )
    both = ["user_task_worktree", "worktree_task_user"]
    assert [r["memory_key"] for r in run(setup, key_match_sql(plain, _NAMES), params)] == both
    assert [
        r["memory_key"] for r in run(setup, key_match_component_sql(plain, _NAMES), pool)
    ] == both


def test_the_component_statement_selects_the_label_columns_only_while_the_scope_reads_them() -> (
    None
):
    """Fails when the component statement names a label column under a scope with nothing
    to leave out, or does not select the columns the condition of a scope that leaves rows
    out tests: the statement then fails, or serves the row a removal hides."""
    from server.core import label_scope
    from server.memory.api.models_search import MemorySearchInput
    from server.memory.app.search.sql import _key_match_where

    entry = "r#1:public"
    hiding = LabelScope(targets=("n",), unheld={"n": (entry,)})
    setup = _setup(_row("s1"), _row("s2", "worktree_task_user", removed=(entry,)))
    request = MemorySearchInput(org="o", namespace="n", query="q")
    both = ["user_task_worktree", "worktree_task_user"]
    for scope, served in ((_LABEL, both), (hiding, both[:1])):
        params = {**_params(per_key=3, limit=10), "model": "m", "pool_keys": both}
        where = " AND ".join(_key_match_where(request, params, scope))
        sql = label_scope.fill(key_match_component_sql(where, _NAMES), scope, params)
        assert ("reach_removed" in sql) is scope.reads_labels, sql
        assert [r["memory_key"] for r in run(setup, sql, params)] == served
