"""Every function under server/ that asks the history policy gate
(`server.identity.app.policy_gate.gate`) is listed with the agent, user and session it
asks with and the three it binds a `breadth_within` leaf to (`exposed_as`), and so is
every function that builds the context a rule's leaves and the decision row read.

A defect this fails on: a fourth function that asks the gate, or a third that builds a
`CallContext`, with labels of its own choosing. A call judged under other labels than its
ledger row is filed under is not related to the caller's other calls by a rule keyed by
agent, user or session. The handlers that ask through `gate_row` are listed with their ops
in `tests/unit/test_ledger_row_handler_namespace.py`; `gate_row`, the handler of a
`knowledge.get` of several documents, that of a `knowledge.get` of an entity address and
the review drafts of an assistant answer's `wrong` label ask through `gate_namespace`.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GATE_MODULE = "server.identity.app.policy_gate"
GATE_FILE = "server/identity/app/policy_gate.py"

# (file, function) of each ask: (the agent, user and session it asks with, `exposed_as`).
ASKS: dict[tuple[str, str], tuple[str, str]] = {
    ("server/transport/gates.py", "policy"): (
        "the three the call's ledger row is filed under (`ledger_identity`)",
        "the validated input's agent and session and the user the token is pinned to, else "
        "the validated input's, `-` for an empty one and for one the input lacks",
    ),
    (GATE_FILE, "gate_namespace"): (
        "the kept call's, which are the three its ledger row is filed under",
        "the kept call's: the labels asked with, but for the session the call sent in place of "
        "one its client only declared; a user and a session without the white space around "
        "them and an empty one of the three as `-`",
    ),
    (GATE_FILE, "admits_nested"): (
        "the kept call's (`kept_labels`), which are the three the ledger row of the call "
        "that made the nested call (a code lead's leg, a composite read's part) is filed "
        "under; with no kept call, the three of `exposed_as`",
        "the nested call's agent and user, `-` for an empty or absent one, and `-` for the session",
    ),
}
# (file, function) of each ask for a namespace a handler admitted the caller on beside the
# one the call names (`gate_namespace`), and which namespace that is.
NAMESPACE_ASKS: dict[tuple[str, str], str] = {
    (GATE_FILE, "gate_row"): "the namespace of the row the call acts on, which the handler noted",
    ("server/knowledge/app/reports.py", "_takes_drafts"): (
        "the namespace of each item a person's `wrong` on an assistant answer files a review "
        "draft in, judged as a write, once the labeler passed the viewer check there and "
        "before any item there is read"
    ),
    ("server/knowledge/app/fetch_items.py", "authorize_items"): (
        "each other namespace an item of a `knowledge.get` of several documents is read in, "
        "once the caller passed its viewer check there, and the namespace that holds the "
        "entity record a `knowledge.get` of an entity address serves, once the record is "
        "found: for a read of one address before the record is served, for an entity item "
        "before any item of the call is read"
    ),
}
# (file, function) of each `CallContext` built, and the labels it holds.
CONTEXTS: dict[tuple[str, str], str] = {
    (GATE_FILE, "context_for"): "those of the identity `gate` is asked with, an empty one as it is",
    ("server/identity/app/history_policy_ops.py", "handle_policy_check"): (
        "the dry run of `policy.check`: the three it is sent, an empty one as it is, and "
        "`-` for an empty one in `exposed_as`; it calls the evaluator and refuses no call"
    ),
}


def _gate_names(tree: ast.AST, rel: str) -> tuple[set[str], set[str]]:
    """The names `rel` binds to the gate's module and to its `gate`, at any depth. Other
    functions under server/ are called `gate`, so a call counts only by these imports."""
    modules: set[str] = set()
    functions = {"gate"} if rel == GATE_FILE else set()
    package, _, leaf = GATE_MODULE.rpartition(".")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {a.asname or a.name for a in node.names if a.name == GATE_MODULE}
        elif isinstance(node, ast.ImportFrom) and node.module == package:
            modules |= {a.asname or a.name for a in node.names if a.name == leaf}
        elif isinstance(node, ast.ImportFrom) and node.module == GATE_MODULE:
            functions |= {a.asname or a.name for a in node.names if a.name == "gate"}
    return modules, functions


def _calls(path: Path) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """The (file, function) pairs of `path` that call the gate, and those that build a
    `CallContext`; a call at module level is reported under ''."""
    rel = str(path.relative_to(ROOT))
    text = path.read_text()
    asks: set[tuple[str, str]] = set()
    contexts: set[tuple[str, str]] = set()
    # A file that names neither binds no name of the gate and builds no context.
    if rel != GATE_FILE and "policy_gate" not in text and "CallContext" not in text:
        return asks, contexts
    tree = ast.parse(text)
    modules, functions = _gate_names(tree, rel)

    def visit(node: ast.AST, function: str) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            function = node.name
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute):
                name = func.attr
                asked = name == "gate" and ast.unparse(func.value) in modules
            else:
                name = getattr(func, "id", "")
                asked = name in functions
            if asked:
                asks.add((rel, function))
            if name == "CallContext":
                contexts.add((rel, function))
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(tree, "")
    return asks, contexts


def _found() -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    asks: set[tuple[str, str]] = set()
    contexts: set[tuple[str, str]] = set()
    for path in sorted((ROOT / "server").rglob("*.py")):
        file_asks, file_contexts = _calls(path)
        asks |= file_asks
        contexts |= file_contexts
    return asks, contexts


def test_every_ask_of_the_policy_gate_is_listed_with_the_labels_it_asks_with() -> None:
    asks, _ = _found()
    assert asks == set(ASKS)
    assert all(labels and exposed_as for labels, exposed_as in ASKS.values())


def test_every_call_context_built_is_listed_with_the_labels_it_holds() -> None:
    _, contexts = _found()
    assert contexts == set(CONTEXTS)
    assert all(CONTEXTS.values())


def test_every_ask_for_a_namespace_a_handler_admitted_is_listed() -> None:
    """Fails when a function asks `gate_namespace` without being listed with the namespace
    it asks for: a namespace no handler check admitted the caller on would be judged."""
    found: set[tuple[str, str]] = set()
    for path in sorted((ROOT / "server").rglob("*.py")):
        text = path.read_text()
        if "gate_namespace(" not in text:
            continue
        rel = str(path.relative_to(ROOT))
        for function in ast.walk(ast.parse(text)):
            if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            for node in ast.walk(function):
                if isinstance(node, ast.Call):
                    func = node.func
                    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                    if name == "gate_namespace":
                        found.add((rel, function.name))
    assert found == set(NAMESPACE_ASKS)
