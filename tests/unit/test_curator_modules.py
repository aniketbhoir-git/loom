"""The curator's one content write is a review candidate. Its modules reach the write
path of facts only to ask what a write would do: no handler of an operation is named in
them but `memory.set`'s, and that one is called as a dry run."""

from __future__ import annotations

import ast
from pathlib import Path

from server.operations.registry import ALL_OPERATIONS

SERVER = Path(__file__).resolve().parents[2] / "server"
# Every module of the scheduled pass and of what it writes: the worker, each step, the
# gates, the prompts, the codes and the store.
MODULES = sorted(
    [
        *SERVER.glob("memory/workers/curator*.py"),
        *SERVER.glob("memory/app/curator*.py"),
        *SERVER.glob("memory/domain/curator*.py"),
        *SERVER.glob("memory/store/curator*.py"),
    ]
)
ALLOWED = "handle_memory_set"


# The write paths an op's handler wraps (it holds what it can, `held_writes`): named
# in-process, each is that op's handler.
_WRAPPED = {
    "handle_memory_set_op": "handle_memory_set",
    "handle_memory_update_by_id_op": "handle_memory_update_by_id",
}


def _handlers() -> set[str]:
    """The name of every operation's handler function, and of the write path it wraps."""
    names = {op.handler.__name__ for op in ALL_OPERATIONS}
    return names | {_WRAPPED[n] for n in names & _WRAPPED.keys()}


def _named(tree: ast.AST) -> set[str]:
    """Every name a module reads, imports or reaches as an attribute."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.name.rsplit(".", 1)[-1] for alias in node.names)
            names.update(alias.asname for alias in node.names if alias.asname)
    return names


def _defined(tree: ast.AST) -> set[str]:
    """The functions a module defines itself: an operation's own handler lives in one."""
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _is_dry_run(call: ast.Call) -> bool:
    """Whether the call's argument sets `dry_run` to the constant True: as a keyword,
    or as an entry of the `update` a copy of the write is made with."""
    for node in ast.walk(call):
        if (
            isinstance(node, ast.keyword)
            and node.arg == "dry_run"
            and isinstance(node.value, ast.Constant)
            and node.value.value is True
        ):
            return True
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                if (
                    isinstance(key, ast.Constant)
                    and key.value == "dry_run"
                    and isinstance(value, ast.Constant)
                    and value.value is True
                ):
                    return True
    return False


def test_the_curator_calls_memory_set_only_as_a_dry_run() -> None:
    """Fails when a module of the curator imports or names the handler of any operation
    but `memory.set`, or calls that one without `dry_run=True`: either would let a pass
    change a fact, which only a person's review may."""
    handlers = _handlers()
    assert set(_WRAPPED.values()) <= handlers and len(handlers) > 300
    assert {path.name for path in MODULES} >= {
        "curator.py",
        "curator_drafts.py",
        "curator_opinions.py",
        "curator_questions.py",
        "curator_gates.py",
        "curator_prompts.py",
    }
    calls = 0
    for path in MODULES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        named = (_named(tree) & handlers) - _defined(tree)
        assert named <= {ALLOWED}, (path.name, sorted(named - {ALLOWED}))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if name == ALLOWED:
                calls += 1
                assert _is_dry_run(node), f"{path.name}:{node.lineno} is not a dry run"
            # The handler is never handed on as a value to be called elsewhere.
            for arg in [*node.args, *(k.value for k in node.keywords)]:
                assert not (isinstance(arg, ast.Name) and arg.id == ALLOWED), path.name
    # The draft step's one call, so the check above is over a call that exists.
    assert calls == 1
