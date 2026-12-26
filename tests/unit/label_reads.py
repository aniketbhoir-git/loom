"""Which functions of the server read a labelled table (a head, a dependent, a labelled
history, or a derived table that carries removals), and which take the read's namespace
condition from `label_scope`.

A function reads a table when one of its strings names it after `FROM` or `JOIN`, directly
(`loom.documents`), through a constant assigned the name (`TABLE = "loom.documents"`, this
module's or one it imports), or through a module-level string it uses that does, or a
module-level tuple, list or dict of such strings' names (`STATEMENTS = (_ONE, _TWO)`, a
dict by its values). A string imported from another module counts for the tables it names
itself, never for those of the names it holds, so an imported tuple of statement names
reads nothing. A module-level constant built of calls that each name a table
(`table="loom.documents"`) reads each one, as the statements its functions build from it
do. A function also reads the tables of each statement builder it calls (a function
`analyse` is told builds a statement around the condition its caller hands it), so a
caller that hands a builder the plain namespace term is a read without the condition. A
function is guarded when it calls a `label_scope` condition (`where`, `where_pg`, `terms`,
`fill`, `filled`, `namespaces_sql`, `pg_namespaces`, `admits`, `admits_row`, `kept_rows`),
asks for a labelled org scope (`resolve_org_scope` or `every_namespace_scope` with
`labelled=True`), calls a guarded function that reads no labelled table itself (a
condition builder, in its module or imported), or is nested in a guarded function. A
`fill` or `filled` whose statements, as far as the function's own strings and the module
strings they name show them, hold the `/*key*/` place and no `/*label*/` or
`/*newest_label*/` one renders the names alone, as `key_sql` does, and guards nothing. A
function that applies `admits` to rows it is handed (`ROW_FILTERS`) builds no condition: a
call to it guards no read of its caller. A function that takes the plain filter
(`label_scope.every_row`), or builds a `LabelScope` by hand, is marked too.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from server.core import label_scope

# The history tables carry the label columns of the versions they hold, and
# `loom.memory_current` holds the Postgres heads of `loom.memory` when Postgres holds live
# memory, so a read of either serves the same rows.
TABLES = frozenset(
    t.removeprefix("loom.")
    for t in label_scope.LABELLED_TABLES
    | label_scope.DEPENDENT_TABLES
    | label_scope.LABELLED_HISTORY.keys()
    | label_scope.CARRYING_DERIVED
) | {"memory_current"}
_FROM = re.compile(r"\b(?:FROM|JOIN)\s+loom\.(\w+)\b", re.IGNORECASE)
_FROM_NAME = re.compile(r"\b(?:FROM|JOIN)\s+\{(\w+)\}", re.IGNORECASE)
_NAMED = re.compile(r"^loom\.(\w+)$")
_FIELD = re.compile(r"\{(\w+)\}")
# A namespace term of the read's own, beside the helper's condition.
OWN_TERM = re.compile(r"\bnamespace\s*(?:=|IN)\s*\{", re.IGNORECASE)
# The table a `FROM` or `JOIN` reads, when it names one (not a subquery or a name).
_SOURCE = re.compile(r"\b(?:FROM|JOIN)\s+(?:loom\.(\w+))?", re.IGNORECASE)
_SELECT = re.compile(r"\bSELECT\b", re.IGNORECASE)
# The calls that apply the condition; not `key_sql`, which filters by the names alone, nor
# `scope`, which only computes the condition. A `fill` or `filled` applies it when its
# statement holds a place of the whole condition (`_FILLS`).
_FILLS = frozenset({"fill", "filled"})
_CONDITIONS = _FILLS | frozenset(
    {
        "where",
        "where_pg",
        "terms",
        "namespaces_sql",
        "pg_namespaces",
        "admits",
        "admits_row",
        "kept_rows",
    }
)
_ORG_SCOPES = frozenset({"resolve_org_scope", "every_namespace_scope"})
# (module, function) of each function that tests rows it is handed with `admits`: the
# summary verifier's test of a digest's sources. A worker that calls the verifier reads
# its own rows with no condition, which its exemption names.
ROW_FILTERS = frozenset({("server.memory.store.summary_sources", "_usable")})
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef)


@dataclass
class Function:
    module: str
    name: str
    node: ast.FunctionDef | ast.AsyncFunctionDef
    parent: Function | None
    method: bool  # defined in a class body: no plain or module call names it
    texts: list[str] = field(default_factory=list)
    names: set[str] = field(default_factory=set)  # module-level names it loads
    calls: set[tuple[str, str]] = field(default_factory=set)  # (module or "", function)
    direct: bool = False  # calls a label_scope condition or a labelled org scope
    fills: bool = False  # calls `fill` or `filled`, which `analyse` judges by their places
    own_term: bool = False  # calls not_reserved_sql
    plain: bool = False  # takes the plain filter (`label_scope.every_row`)
    builds_scope: bool = False  # builds a `LabelScope` by hand
    tables: set[str] = field(default_factory=set)
    guarded: bool = False

    @property
    def key(self) -> str:
        return f"{self.module}:{self.name}"


@dataclass
class Module:
    name: str
    path: str
    tree: ast.Module
    constants: dict[str, str] = field(default_factory=dict)  # name -> its text
    imported: dict[str, tuple[str, str]] = field(default_factory=dict)  # alias -> (module, name)
    modules: dict[str, str] = field(default_factory=dict)  # alias -> module
    functions: list[Function] = field(default_factory=list)


def module_name(path: Path, root: Path) -> str:
    return ".".join(path.relative_to(root).with_suffix("").parts)


def _text(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            "{" + ast.unparse(part.value) + "}"
            if isinstance(part, ast.FormattedValue)
            else str(getattr(part, "value", ""))
            for part in node.values
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _part(node.left), _part(node.right)
        return None if left is None or right is None else left + right
    return None


def _part(node: ast.AST) -> str | None:
    """`_text` of one side of a concatenation, a name standing for what it names."""
    return "{" + node.id + "}" if isinstance(node, ast.Name) else _text(node)


def _listed(node: ast.AST) -> str | None:
    """A tuple or list of strings and names, or a dict's values, as one text, each name as
    the `{name}` field it stands for, so a read through the tuple or dict reads what each
    name's string reads; None for any other node, or one holding something else."""
    if isinstance(node, ast.Dict):
        elements = node.values
    elif isinstance(node, ast.Tuple | ast.List):
        elements = node.elts
    else:
        return None
    parts = [_part(element) for element in elements]
    if not parts or None in parts:
        return None
    return " ".join(part for part in parts if part is not None)


def _strings(node: ast.AST) -> Iterator[str]:
    """Every string node under `node`, an f-string as one text."""
    for child in ast.walk(node):
        if isinstance(child, ast.JoinedStr | ast.Constant):
            text = _text(child)
            if text is not None:
                yield text


def _named_tables(node: ast.AST) -> Iterator[str]:
    """`FROM loom.<t>` for each `table="loom.<t>"` argument of a call under `node`."""
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            for k in child.keywords:
                value = k.value.value if isinstance(k.value, ast.Constant) else None
                if k.arg == "table" and isinstance(value, str) and _NAMED.match(value):
                    yield f"FROM {value}"


def _docstring(node: ast.AST) -> ast.AST | None:
    body = getattr(node, "body", None)
    if (
        isinstance(body, list)
        and body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[0]
    return None


def parse(name: str, path: str, source: str) -> Module:
    tree = ast.parse(source)
    module = Module(name, path, tree)
    package = name.rsplit(".", 1)[0]
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                module.modules[alias.asname or alias.name] = alias.name
        elif isinstance(stmt, ast.Assign | ast.AnnAssign):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            value = stmt.value
            text = _text(value) if value is not None else None
            if text is None and value is not None:
                text = _listed(value) or " ".join([*_strings(value), *_named_tables(value)]) or None
            for target in targets:
                if isinstance(target, ast.Name) and text is not None:
                    module.constants[target.id] = text

    def visit(node: ast.AST, fn: Function | None) -> None:
        skip = _docstring(node)
        for child in ast.iter_child_nodes(node):
            if child is skip:
                continue
            if isinstance(child, _SCOPES):
                inner = Function(name, child.name, child, fn, isinstance(node, ast.ClassDef))
                module.functions.append(inner)
                visit(child, inner)
                continue
            if isinstance(child, ast.ImportFrom) and child.module is not None:
                base = child.module if child.level == 0 else f"{package}.{child.module}"
                for alias in child.names:
                    module.imported.setdefault(alias.asname or alias.name, (base, alias.name))
                continue
            if fn is not None:
                if isinstance(child, ast.JoinedStr | ast.Constant):
                    text = _text(child)
                    if text is not None:
                        fn.texts.append(text)
                elif isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                    fn.names.add(child.id)
                elif isinstance(child, ast.Call):
                    _call(fn, child, module)
            visit(child, fn)

    visit(tree, None)
    return module


def _call(fn: Function, call: ast.Call, module: Module) -> None:
    func = call.func
    labelled = any(
        k.arg == "labelled" and isinstance(k.value, ast.Constant) and k.value.value is True
        for k in call.keywords
    )
    if isinstance(func, ast.Attribute):
        owner = func.value.id if isinstance(func.value, ast.Name) else ""
        target = module.modules.get(owner) or ".".join(module.imported.get(owner, ("", "")))
        if func.attr in _CONDITIONS and target.endswith("label_scope"):
            fn.fills |= func.attr in _FILLS
            fn.direct |= func.attr not in _FILLS
        if target.endswith("label_scope"):
            fn.plain |= func.attr == "every_row"
            fn.builds_scope |= func.attr == "LabelScope"
        if func.attr in _ORG_SCOPES and labelled:
            fn.direct = True
        if func.attr == "not_reserved_sql":
            fn.own_term = True
        if target:
            fn.calls.add((target, func.attr))
    elif isinstance(func, ast.Name):
        source, original = module.imported.get(func.id, ("", func.id))
        if original in _CONDITIONS and source.endswith("label_scope"):
            fn.fills |= original in _FILLS
            fn.direct |= original not in _FILLS
        if source.endswith("label_scope"):
            fn.plain |= original == "every_row"
            fn.builds_scope |= original == "LabelScope"
        if original in _ORG_SCOPES and labelled:
            fn.direct = True
        if original == "not_reserved_sql":
            fn.own_term = True
        fn.calls.add((source or module.name, original))


def _tables_of(text: str, named: dict[str, str]) -> set[str]:
    found = {m[1] for m in _FROM.finditer(text)}
    found |= {named[m[1]] for m in _FROM_NAME.finditer(text) if m[1] in named}
    return found & TABLES


def _callees(fn: Function, by_key: dict[tuple[str, str], list[Function]]) -> list[Function]:
    """The functions `fn` calls: a module's own, or one nested in `fn` or in a function
    that encloses it. A call never names a method, or a function nested in another
    one, which a builtin, a parameter or a local of the same name would otherwise
    match."""
    enclosing: set[int] = set()
    scope: Function | None = fn
    while scope is not None:
        enclosing.add(id(scope))
        scope = scope.parent
    return [
        g
        for call in fn.calls
        for g in by_key.get(call, ())
        if (g.parent is None and not g.method) or id(g.parent) in enclosing
    ]


def analyse(modules: Iterable[Module], builders: Collection[str] = ()) -> dict[str, Module]:
    """Each function's tables and whether it is guarded, over `modules` together; a caller
    of a function `builders` names (`module:function`) reads that function's tables too."""
    index = {m.name: m for m in modules}
    for m in index.values():
        named: dict[str, str] = {}
        for alias, (source, original) in m.imported.items():
            text = index[source].constants.get(original) if source in index else None
            if text is not None and (hit := _NAMED.match(text)):
                named[alias] = hit[1]
        for name, text in m.constants.items():
            if hit := _NAMED.match(text):
                named[name] = hit[1]
        # A module-level string names what it says and what the strings it uses say.
        reads = {name: _tables_of(text, named) for name, text in m.constants.items()}
        for alias, (source, original) in m.imported.items():
            if source in index and original in index[source].constants:
                reads.setdefault(alias, _tables_of(index[source].constants[original], named))
        changed = True
        while changed:
            changed = False
            for name, text in m.constants.items():
                for used in _FIELD.findall(text):
                    extra = reads.get(used, set()) - reads[name]
                    if extra:
                        reads[name] |= extra
                        changed = True
        for fn in m.functions:
            for text in fn.texts:
                fn.tables |= _tables_of(text, named)
                for used in _FIELD.findall(text):
                    fn.tables |= reads.get(used, set())
            for used in fn.names:
                if used in m.constants or used in m.imported:
                    fn.tables |= reads.get(used, set())
    for m in index.values():
        for fn in m.functions:
            fn.direct |= fn.fills and not _names_alone(fn, m, index)
    by_key: dict[tuple[str, str], list[Function]] = {}
    for m in index.values():
        for fn in m.functions:
            by_key.setdefault((m.name, fn.name), []).append(fn)
    functions = [fn for m in index.values() for fn in m.functions]
    callees = {id(fn): _callees(fn, by_key) for fn in functions}
    changed = True
    while changed:
        changed = False
        for fn in functions:
            for g in callees[id(fn)]:
                if g.key in builders and not g.tables <= fn.tables:
                    fn.tables |= g.tables
                    changed = True
    changed = True
    while changed:
        changed = False
        for fn in functions:
            if not fn.guarded and (
                fn.direct
                or (fn.parent is not None and fn.parent.guarded)
                or any(
                    g.guarded and not g.tables
                    for g in callees[id(fn)]
                    if (g.module, g.name) not in ROW_FILTERS
                )
            ):
                fn.guarded = True
                changed = True
    return index


_KEY_PLACE = re.compile(r"/\*key(?::\w+)?\*/")
_CONDITION_PLACE = re.compile(r"/\*(?:newest_)?label(?::\w+)?\*/")


def _names_alone(fn: Function, module: Module, index: dict[str, Module]) -> bool:
    """Whether the statements `fn` fills, as its own strings and the module strings they
    name show them, take the namespace names alone: a `/*key*/` place and no place of the
    whole condition. A statement built elsewhere and handed in shows no place, and counts
    as the whole condition."""

    def text(name: str) -> str | None:
        if name in module.constants:
            return module.constants[name]
        source, original = module.imported.get(name, ("", ""))
        return index[source].constants.get(original) if source in index else None

    texts = list(fn.texts)
    todo = list(fn.names) + [n for t in fn.texts for n in _FIELD.findall(t)]
    seen: set[str] = set()
    while todo:
        name = todo.pop()
        if name in seen or (found := text(name)) is None:
            continue
        seen.add(name)
        texts.append(found)
        todo += _FIELD.findall(found)
    return any(_KEY_PLACE.search(t) for t in texts) and not any(
        _CONDITION_PLACE.search(t) for t in texts
    )


def own_term(fn: Function, module: Module) -> bool:
    """Whether a guarded function keeps a namespace term of its own on its tables: in its
    own strings, or in a module constant it names or that one of those names, however
    deep."""
    texts = list(fn.texts)
    todo = [n for n in fn.names if n in module.constants]
    todo += [n for t in fn.texts for n in _FIELD.findall(t) if n in module.constants]
    seen: set[str] = set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        text = module.constants[name]
        texts.append(text)
        todo += [n for n in _FIELD.findall(text) if n in module.constants]
    return fn.own_term or any(_holds_term(t) for t in texts)


def _holds_term(text: str) -> bool:
    """Whether `text` holds a namespace term on a labelled read: a term counts unless it
    names no alias and every `FROM` and `JOIN` of its `SELECT` (from the nearest one
    before it) names a table without labels, as a directory row read beside the labelled
    ones does. A term after a join of a labelled table and one without labels counts."""
    selects = [m.start() for m in _SELECT.finditer(text)]
    sources = [(m.start(), m[1]) for m in _SOURCE.finditer(text)]
    for term in OWN_TERM.finditer(text):
        start = max((at for at in selects if at < term.start()), default=0)
        read = [table for at, table in sources if start <= at < term.start()]
        unlabelled = bool(read) and all(t is not None and t not in TABLES for t in read)
        if text[term.start() - 1 : term.start()] == "." or not unlabelled:
            return True
    return False


# A module that can read a table, name one, or guard a read: the others are not parsed.
_RELEVANT = re.compile(
    r"\b(?:FROM|JOIN)\s+\(?\s*(?:loom\.|\{)|=\s*\"loom\.|label_scope|labelled=True",
    re.IGNORECASE,
)


def server_modules(root: Path) -> list[Module]:
    out = []
    for path in sorted((root / "server").rglob("*.py")):
        source = path.read_text()
        if _RELEVANT.search(source):
            out.append(parse(module_name(path, root), str(path.relative_to(root)), source))
    return out
