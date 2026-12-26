"""Select Python source lines from a host's own checkout, without I/O."""

from __future__ import annotations

import ast
import io
import re
import sys
import tokenize
from collections import Counter, defaultdict
from dataclasses import dataclass

from loom.file_selection import repository_path

_TOTAL = 42
_PER_FILE = 32
_WIDTH = 220
_SOURCE_BYTES = 256 * 1024
_NAME = r"[A-Za-z_]\w*"
_COMMON = frozenset(
    "and for the from with only when that this any are not other still than will should must "
    "make keep use self return can def else but".split()
)
_Function = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True, slots=True)
class ExcerptLine:
    """One original line without its line ending. Numbers start at one.

    An import has no method. The editable flag marks possible implementation
    lines. The host decides what it has permission to change.
    """

    path: str
    number: int
    text: str
    method: str | None
    editable: bool


@dataclass(frozen=True, slots=True)
class PythonExcerpt:
    """Source identities in display order and a compact rendering for inspection."""

    lines: tuple[ExcerptLine, ...]
    context: str


def _tokens(text: str) -> set[str]:
    # Keep both spellings so a verb in prose can match a name like readLines.
    text = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    result = set()
    for word in re.findall(r"[a-z]{3,}", text.lower()):
        plural = "es" if word.endswith(("sses", "ches", "shes", "xes", "zes")) else "s"
        word = word.removesuffix(plural)
        if len(word) < 3 or word in _COMMON:
            continue
        result.add(word)
        for suffix in ("ing", "ed"):
            if word.endswith(suffix) and len(word) >= len(suffix) + 3:
                result.add(word.removesuffix(suffix))
    return result


@dataclass(slots=True)
class _Question:
    words: set[str]
    names: set[str]
    qualified: set[tuple[str, str]]
    explicit: set[str]
    specific: set[str]


def _question(query: str) -> _Question:
    if type(query) is not str or len(query) > 4096 or not query.strip():
        raise ValueError("Expected a nonempty question of at most 4096 characters")
    query = query.replace("::", ".")
    names = set(re.findall(rf"\b{_NAME}\b", query))
    return _Question(
        _tokens(query),
        names,
        set(re.findall(rf"(?=\b({_NAME})\.({_NAME})\b)", query)),
        set(re.findall(rf"\b({_NAME})\s*\(", query)),
        {name for name in names if "_" in name or name.isupper()},
    )


def _parse(source: str) -> tuple[ast.Module, dict[int, int]]:
    # A short file can still contain a deeply nested expression. Limit the
    # work before handing a logical line to the recursive Python parser.
    try:
        width = start = 0
        continuations: dict[int, int] = {}
        for count, token in enumerate(tokenize.generate_tokens(io.StringIO(source).readline), 1):
            if token.type == tokenize.NEWLINE:
                width = 0
            elif token.type not in (tokenize.COMMENT, tokenize.NL):
                # A parenthesized decorator's AST can start on the line
                # after its @. The indexed chunk starts at the @ itself.
                if not width:
                    start = token.start[0]
                elif token.start[0] != start:
                    continuations[token.start[0]] = start
                width += 1
            if width > 1024 or count > 65_536:
                raise ValueError("Python source exceeds the token limit")
        return ast.parse(source), continuations
    except (SyntaxError, tokenize.TokenError, RecursionError, OverflowError) as exc:
        raise ValueError("Cannot parse Python source") from exc


@dataclass(slots=True)
class _File:
    path: str
    lines: list[str]
    hits: list[tuple[int, int]]
    import_line: int | None = None


def _visible(line: str) -> bool:
    return (
        len(line) <= _WIDTH
        and bool(line.strip())
        and not line.lstrip().startswith("#")
        and line.replace("\t", "").isprintable()
    )


def _import_line(tree: ast.Module, lines: list[str]) -> int | None:
    # Keep one import for orientation, preferring the standard library.
    last = standard = None
    for node in tree.body:
        if isinstance(node, (_Function, ast.ClassDef)):
            break
        if not isinstance(node, (ast.Import, ast.ImportFrom)) or node.lineno != node.end_lineno:
            continue
        line = lines[node.lineno]
        if not _visible(line) or ";" in line:
            continue
        last = node.lineno
        name = node.names[0].name if isinstance(node, ast.Import) else node.module
        if name and name.partition(".")[0] in sys.stdlib_module_names:
            standard = last
    return standard or last


def _calls(fn: _Function, owner: str) -> dict[tuple[str, str], list[ast.Call]]:
    calls: dict[tuple[str, str], list[ast.Call]] = defaultdict(list)
    stack: list[ast.AST] = list(fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (_Function, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Call):
            target = node.func
            if isinstance(target, ast.Name):
                calls["", target.id].append(node)
            elif (
                owner
                and isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id in ("self", "cls", owner)
            ):
                calls[owner, target.attr].append(node)
        stack.extend(ast.iter_child_nodes(node))
    return calls


@dataclass(slots=True, eq=False)
class _Method:
    file: _File
    owner: str
    fn: _Function
    declarations: set[int]
    signature: list[int]
    body: list[int]
    calls: dict[tuple[str, str], list[ast.Call]]
    qualified: bool
    type_query: bool

    @property
    def name(self) -> str:
        return f"{self.owner}.{self.fn.name}" if self.owner else self.fn.name

    @property
    def protocol(self) -> bool:
        return self.fn.name.startswith("__") and self.fn.name.endswith("__")

    @property
    def short_protocol(self) -> bool:
        return self.protocol and len(self.signature) + len(self.body) <= 6


def _score(method: _Method, query: _Question) -> float:
    fn, owner, file = method.fn, method.owner, method.file
    body = "\n".join(file.lines[n] for n in method.signature + method.body)
    terms = query.words & _tokens(fn.name)
    specific = query.specific.intersection(re.findall(rf"\b{_NAME}\b", body))
    exact = method.qualified or fn.name in query.explicit or fn.name in query.specific
    start, end = min(method.declarations), fn.end_lineno or fn.lineno
    anchor = max(
        1.5 / rank + 6 * (start <= line <= end) + 3 * (line in method.declarations)
        for rank, line in file.hits
    )
    # An exact spelling outweighs a shared topic. A hit inside the function
    # carries more information than its file's rank alone.
    return (
        22 * method.qualified
        + 12 * exact
        + 6 * (owner in query.names)
        + 4 * len(terms)
        + 2 * len(query.words & _tokens(owner))
        + min(7, len(_tokens(body) & query.words))
        + 5 * min(2, len(specific))
        + ((2 + 5 * bool(terms)) if owner in query.names and method.protocol else 0)
        + anchor
    )


def _methods(
    file: _File, tree: ast.Module, continuations: dict[int, int], query: _Question
) -> list[_Method]:
    omitted: set[int] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, (_Function, ast.ClassDef))
            and ast.get_docstring(node, clean=False) is not None
        ):
            doc = node.body[0]
            omitted.update(range(doc.lineno, (doc.end_lineno or doc.lineno) + 1))
    methods = []
    # Only direct members. A function-local class would overlap its outer body.
    scopes = [("", tree.body)] + [
        (cls.name, cls.body) for cls in tree.body if isinstance(cls, ast.ClassDef)
    ]
    for owner, members in scopes:
        for fn in members:
            if not isinstance(fn, _Function) or not fn.end_lineno or len(owner) > _WIDTH:
                continue
            first = fn.body[0].lineno
            if len(fn.name) > _WIDTH or file.lines[first][: fn.body[0].col_offset].strip():
                continue  # No separate body line.
            visible = [
                n
                for n in range(fn.lineno, fn.end_lineno + 1)
                if n not in omitted and _visible(file.lines[n])
            ]
            signature = [n for n in visible if n < first]
            body = [n for n in visible if n >= first]
            if (
                not body
                or not signature
                or signature[0] != fn.lineno
                or len(signature) >= _PER_FILE
                or any(len(file.lines[n]) > _WIDTH for n in range(fn.lineno, first))
            ):
                continue
            declarations = {continuations.get(d.lineno, d.lineno) for d in fn.decorator_list}
            declarations.add(fn.lineno)
            method = _Method(
                file,
                owner,
                fn,
                declarations,
                signature,
                body,
                _calls(fn, owner),
                (owner, fn.name) in query.qualified,
                owner in query.names and all(cls != owner for cls, _ in query.qualified),
            )
            methods.append(method)
    return methods


def _select(ranked: list[_Method]) -> list[_Method]:
    if not ranked:
        return []
    first = ranked[0]
    # For a qualified request avoid a homonym on another class.
    selected = [m for m in ranked if m.qualified][:2] if first.qualified else ranked[:2]
    for method in ranked:
        if (
            method is not first
            and (method.owner, method.fn.name) in first.calls
            and (not method.owner or method.file is first.file)
        ):
            if method not in selected:
                selected.append(method)
            break
    # Short data model methods on a named type often need to agree.
    for seed in selected.copy():
        if seed.type_query:
            for method in ranked:
                if (
                    method.file is seed.file
                    and method.owner == seed.owner
                    and method.short_protocol
                    and method not in selected
                ):
                    selected.append(method)
                    if len(selected) == _TOTAL // 2:
                        return selected
    return selected


def _allocate(
    selected: list[_Method], sites: dict[_Method, int]
) -> tuple[dict[_Method, int], dict[str, int]]:
    # An optional import must never displace a signature and its first body line.
    used: Counter[str] = Counter()
    remaining = _TOTAL
    widths: dict[_Method, int] = {}
    for method in selected:
        path = method.file.path
        # A fragment can show only the early return of a short method.
        whole = method.short_protocol and method not in sites
        minimum = len(method.signature) + (len(method.body) if whole else 1)
        if minimum <= min(remaining, _PER_FILE - used[path]):
            widths[method] = minimum
            used[path] += minimum
            remaining -= minimum

    imports: dict[str, int] = {}
    for method in widths:
        path, line = method.file.path, method.file.import_line
        if line is not None and path not in imports and remaining and used[path] < _PER_FILE:
            imports[path] = line
            used[path] += 1
            remaining -= 1

    # Give each body a few lines before spending the rest by rank.
    for cap in (5, _PER_FILE):
        for method, current in widths.items():
            if method in sites or current >= cap:
                continue
            path = method.file.path
            target = min(cap, len(method.signature) + len(method.body))
            added = min(remaining, _PER_FILE - used[path], target - current)
            widths[method] += added
            used[path] += added
            remaining -= added
    return widths, imports


def _call_site(caller: _Method, shown: dict[_Method, int]) -> int | None:
    # A name match suggests where to look. It cannot resolve a dynamic call.
    calls = [
        node
        for helper in shown
        if helper is not caller
        and not helper.owner
        and any(line in helper.declarations for _, line in helper.file.hits)
        for node in caller.calls.get(("", helper.fn.name), ())
    ]
    if (
        len(calls) == 1
        and calls[0].lineno == calls[0].end_lineno
        and calls[0].lineno in caller.body
    ):
        return calls[0].lineno
    return None


def _window(method: _Method, width: int, words: set[str]) -> list[int]:
    if len(method.body) <= width:
        return method.body
    peak = max(
        method.body,
        key=lambda n: (
            len(_tokens(method.file.lines[n]) & words),
            -min(abs(n - hit) for _, hit in method.file.hits),
            -n,
        ),
    )
    return sorted(sorted(method.body, key=lambda n: (abs(n - peak), n))[:width])


def _editable(text: str) -> bool:
    return not text.lstrip().startswith(
        ("@", "def ", "async def ", "class ", "from ", "import ", "#")
    ) and bool(re.search("[A-Za-z_]", text))


def _render(selected: list[_Method], query: _Question, compress: bool) -> PythonExcerpt:
    sites: dict[_Method, int] = {}
    widths, imports = _allocate(selected, sites)
    if compress:
        sites = {m: n for m in widths if (n := _call_site(m, widths)) is not None}
        if sites:
            # Share the saved space among methods that fit together. The
            # helper must still be shown after we shorten its caller.
            widths, imports = _allocate(list(widths), sites)
    lines: list[ExcerptLine] = []
    context: list[str] = []
    files = {method.file.path: method.file for method in widths}
    for path, file in files.items():
        if context:
            context.append("")
        context.append(f"# {path}")
        if n := imports.get(path):
            lines.append(ExcerptLine(path, n, file.lines[n], None, False))
            context.append(file.lines[n])
        members = sorted((m for m in widths if m.file is file), key=lambda m: m.fn.lineno)
        for method in members:
            context.append(f"# {method.name}")
            previous = method.fn.lineno - 1
            body = (
                [sites[method]]
                if method in sites
                else _window(method, widths[method] - len(method.signature), query.words)
            )
            for n in method.signature + body:
                if previous + 1 != n:
                    context.append("    # ...")
                text = file.lines[n]
                lines.append(ExcerptLine(path, n, text, method.name, n in body and _editable(text)))
                context.append(text)
                previous = n
            if method.fn.end_lineno != previous:
                context.append("    # ...")
    return PythonExcerpt(tuple(lines), "\n".join(context))


def _anchors(
    hits: list[tuple[str, int]] | tuple[tuple[str, int], ...],
) -> dict[str, list[tuple[int, int]]]:
    if type(hits) not in (tuple, list) or not 1 <= len(hits) <= 3:
        raise ValueError("Expected one to three ranked hits")
    result: dict[str, list[tuple[int, int]]] = {}
    for rank, hit in enumerate(hits, 1):
        if type(hit) not in (tuple, list) or len(hit) != 2:
            raise ValueError("Expected a path and a line number")
        path, number = hit
        if (
            type(path) is not str
            or len(path) > 1024
            or not repository_path(path)
            or not path.endswith(".py")
            or path.rpartition("/")[2] == ".py"
            or type(number) is not int
            or number < 1
            or any(number == n for _, n in result.get(path, ()))
        ):
            raise ValueError("Expected distinct Python locations with positive line numbers")
        result.setdefault(path, []).append((rank, number))
    return result


def python_edit_excerpt(
    query: str,
    hits: list[tuple[str, int]] | tuple[tuple[str, int], ...],
    sources: dict[str, str],
    *,
    compress_callers: bool = True,
) -> PythonExcerpt:
    """Select at most 42 original lines (32 per file) from supplied Python sources.

    Supply one to three ranked (repository path, one-based line) pairs and
    exactly their files at one authorized revision. The host checks that
    revision. A unique call to a named helper hit can shorten a caller to
    its signature and call site. Names alone cannot establish a call edge.

    Invalid inputs raise ValueError. No eligible body gives an empty excerpt.
    """
    question = _question(query)
    anchors = _anchors(hits)
    if type(compress_callers) is not bool:
        raise ValueError("Expected a boolean for compress_callers")
    if (
        type(sources) is not dict
        or len(sources) != len(anchors)
        or any(type(key) is not str for key in sources)
        or sources.keys() != anchors.keys()
    ):
        raise ValueError("Expected exactly the sources named by the hits")
    ranked = []
    for path, positions in anchors.items():
        source = sources[path]
        if (
            type(source) is not str
            or len(source) > _SOURCE_BYTES
            or len(source.encode()) > _SOURCE_BYTES
        ):
            raise ValueError("Expected a Python source string of at most 256 KiB")
        source = source.replace("\r\n", "\n")
        # Only LF separates physical lines for both the index and the parser.
        lines = ["", *source.removesuffix("\n").split("\n")]
        if "\r" in source or not source or any(n >= len(lines) for _, n in positions):
            raise ValueError("Hit does not identify a physical source line")
        tree, continuations = _parse(source)
        file = _File(path, lines, positions, _import_line(tree, lines))
        ranked.extend(_methods(file, tree, continuations, question))
    # On a named type, break ties in favor of complete logic over one-line accessors.
    ranked.sort(
        key=lambda m: (
            -_score(m, question),
            m.file.hits[0][0],
            m.type_query and m.short_protocol and len(m.body) == 1,
            m.fn.lineno,
            m.file.path,
        )
    )
    return _render(_select(ranked), question, compress_callers)
