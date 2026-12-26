"""Python excerpts keep original checkout locations and never run the supplied code."""

from __future__ import annotations

from collections import Counter
from dataclasses import FrozenInstanceError
from typing import Any

import pytest
from loom.python_excerpt import ExcerptLine, PythonExcerpt, python_edit_excerpt


def test_qualified_method_keeps_owner_signature_and_original_locations() -> None:
    source = '''from collections import deque
import uninstalled_module
raise AssertionError("source was executed")

class Writer:
    def read(self):
        return None

class Reader:
    @staticmethod
    async def read(
        key,
    ):
        """Read a record."""
        # A comment with a line separator\u2028inside it.
        return deque([key])
'''.replace("\n", "\r\n")
    path = "pkg/reader.py"
    excerpt = python_edit_excerpt("Fix pkg.Reader.read()", [(path, 6)], {path: source})
    assert (
        excerpt.context
        == """# pkg/reader.py
from collections import deque
# Reader.read
    async def read(
        key,
    ):
    # ...
        return deque([key])"""
    )
    assert excerpt.lines == (
        ExcerptLine(path, 1, "from collections import deque", None, False),
        ExcerptLine(path, 11, "    async def read(", "Reader.read", False),
        ExcerptLine(path, 12, "        key,", "Reader.read", False),
        ExcerptLine(path, 13, "    ):", "Reader.read", False),
        ExcerptLine(path, 16, "        return deque([key])", "Reader.read", True),
    )
    with pytest.raises(FrozenInstanceError):
        excerpt.lines[0].text = "changed"
    with pytest.raises(FrozenInstanceError):
        excerpt.context = "changed"


@pytest.mark.parametrize(
    "decorator", ["@cache\n", "@(\n    cache\n)\n", "@cache\n@option(\n    key,\n)\n"]
)
def test_preview_start_at_a_decorator_selects_its_owner(decorator: str) -> None:
    source = "def first():\n    return 0\ndef second():\n    return 1\n"
    source += decorator + "def target():\n    return 2\n"
    result = python_edit_excerpt("where", [("a.py", 5)], {"a.py": source})
    target = [line for line in result.lines if line.method == "target"]
    start = 5 + decorator.count("\n")
    assert target == [
        ExcerptLine("a.py", start, "def target():", "target", False),
        ExcerptLine("a.py", start + 1, "    return 2", "target", True),
    ]
    assert "@" not in result.context


@pytest.mark.parametrize(
    ("hit", "compress"), [(1, True), (2, False), (4, True), (5, False), (7, True), (8, False)]
)
def test_only_helper_declaration_starts_allow_compression(hit: int, compress: bool) -> None:
    sources = {
        "reader.py": """class Reader:
    async def read(self, data):
        value = await decode(data)
        return value.strip()
""",
        "codec.py": """@(
    cache
)
@option(
    key,
)
async def decode(data):
    return data.decode()
""",
    }
    result = python_edit_excerpt("Reader.read", [("reader.py", 2), ("codec.py", hit)], sources)
    assert [line.number for line in result.lines if line.method == "decode"] == [7, 8]
    assert ("return value.strip()" not in result.context) is compress


def test_a_decorator_spelling_in_a_string_has_no_owner() -> None:
    source = '''def first():
    return 0
def second():
    return 1
label = """
@cache
"""
def target():
    return 2
'''
    result = python_edit_excerpt("where", [("a.py", 6)], {"a.py": source})
    assert {line.method for line in result.lines} == {"first", "second"}


def test_a_unique_call_frees_space_for_the_helper_in_the_same_file() -> None:
    caller = """class Reader:
    def read(self, value):
        if not value:
            return None
        result = decode(value)
        self.last = result
        return result
"""
    helper = "def decode(value):\n" + "    value = value.strip()\n" * 50
    hits = [("read.py", 2), ("read.py", 8)]
    sources = {"read.py": caller + helper}
    compact = python_edit_excerpt("Reader.read", hits, sources)
    full = python_edit_excerpt("Reader.read", hits, sources, compress_callers=False)
    assert len(compact.lines) == len(full.lines) == 32
    assert [line.number for line in compact.lines if line.method == "Reader.read"] == [2, 5]
    assert [line.number for line in full.lines if line.method == "Reader.read"] == list(range(2, 8))
    assert compact.lines[-1].number == full.lines[-1].number + 4
    assert "    # ...\n        result = decode(value)\n    # ...\n# decode" in compact.context
    assert compact.context.endswith("    # ...")


@pytest.mark.parametrize(
    ("code", "line"),
    [
        ("decode(value) + decode(value)", 1),
        ("decode(value)", 2),
        ("decode(\n            value\n        )", 1),
    ],
)
def test_multiple_calls_body_hits_and_split_calls_keep_the_caller(code: str, line: int) -> None:
    sources = {
        "read.py": f"class Reader:\n    def read(self, value):\n        value = value.strip()\n        return {code}\n",
        "helper.py": "def decode(value):\n    return value\n",
    }
    excerpt = python_edit_excerpt("Reader.read", [("read.py", 2), ("helper.py", line)], sources)
    assert "value = value.strip()" in excerpt.context
    assert "# decode" in excerpt.context


def test_a_named_sibling_beats_call_text_and_nested_scopes() -> None:
    source = """class Reader:
    def read(self):
        label = "other()"
        def nested():
            return other()
        return self._read(label)
    def _read(self, label):
        return label
def other():
    return 1
"""
    excerpt = python_edit_excerpt("Reader.read", [("read.py", 9)], {"read.py": source})
    assert {line.method for line in excerpt.lines} == {"Reader.read", "Reader._read"}
    assert [line.number for line in excerpt.lines if not line.editable] == [2, 4, 7]


def test_a_type_question_keeps_its_short_data_model_methods() -> None:
    methods = ["__len__", "__bool__", "__repr__", "__hash__"]
    source = "class Buffer:\n" + "".join(
        f"    def {name}(self):\n        return 1\n" for name in methods
    )
    excerpt = python_edit_excerpt("Buffer length", [("buffer.py", 1)], {"buffer.py": source})
    assert {line.method for line in excerpt.lines} == {f"Buffer.{name}" for name in methods}


def test_crowded_type_keeps_the_branch_after_an_early_return() -> None:
    names = "str bytes bool len hash int float abs pos neg iter reversed".split()
    accessors = "".join(f"    def __{name}__(self):\n        return self.value\n" for name in names)
    source = (
        "class Packet:\n"
        + accessors
        + """    def __init__(self, value):
        self.value = value
        self.size = len(value)
        self.first = value[0]
        self.last = value[-1]
    def __eq__(self, other):
        if other is None:
            return False
        return self.value == other.value
    def __ne__(self, other):
        same = self == other
        return not same
"""
    )
    result = python_edit_excerpt("Packet", [("packet.py", 1)], {"packet.py": source})
    assert len(result.lines) == 32
    assert [line.number for line in result.lines if line.method == "Packet.__eq__"] == [
        31,
        32,
        33,
        34,
    ]
    assert "# ..." not in result.context


def test_three_files_share_a_limit_including_imports_and_a_called_helper() -> None:
    def long(name: str, last: str) -> str:
        return f"import os\ndef {name}():\n" + "    step()\n" * 60 + f"    return {last}\n"

    sources = {
        "b.py": long("parse", "value"),
        "a.py": long("dispatch", "payload()"),
        "c.py": long("payload", "value"),
    }
    hits = (("a.py", 2), ("b.py", 2), ("c.py", 2))
    excerpt = python_edit_excerpt("dispatch() and parse()", hits, sources, compress_callers=False)
    assert len(excerpt.lines) == 42
    counts = Counter(line.path for line in excerpt.lines)
    assert list(counts) == ["a.py", "b.py", "c.py"]
    assert all(3 <= n <= 32 for n in counts.values())
    assert sum(line.method is None for line in excerpt.lines) == 3
    assert len({(line.path, line.number) for line in excerpt.lines}) == len(excerpt.lines)
    for line in excerpt.lines:
        assert line.text == sources[line.path].split("\n")[line.number - 1]


def _wide(name: str, count: int, body: str = "    return arg0\n") -> str:
    args = "".join(f"    arg{i},\n" for i in range(count))
    return f"import os\ndef {name}(\n{args}):\n{body}"


def test_import_yields_to_a_signature_and_body_that_fill_the_file_limit() -> None:
    result = python_edit_excerpt("read()", [("a.py", 2)], {"a.py": _wide("read", 29)})
    assert [line.number for line in result.lines] == list(range(2, 34))
    assert result.lines[-1] == ExcerptLine("a.py", 33, "    return arg0", "read", True)
    assert "import os" not in result.context


@pytest.mark.parametrize(("args", "keep_import"), [(1, True), (28, True), (29, False)])
def test_long_body_keeps_the_import_when_there_is_room(args: int, keep_import: bool) -> None:
    source = _wide("read", args, "    step()\n" * 50 + "    return decode(arg0)\n")
    result = python_edit_excerpt("read() decode", [("a.py", 2)], {"a.py": source})
    assert len(result.lines) == 32
    assert (result.lines[0].text == "import os") is keep_import
    assert result.lines[-1].text == "    return decode(arg0)"
    assert "# ..." in result.context


@pytest.mark.parametrize(
    ("args", "helper", "imports"), [(18, False, []), (17, False, ["a.py"]), (16, True, [])]
)
def test_methods_share_the_total_limit_before_imports(
    args: int, helper: bool, imports: list[str]
) -> None:
    sources = {
        "a.py": _wide("dispatch", 18, "    return payload(arg0)\n"),
        "b.py": _wide("parse", args),
    }
    if helper:
        sources["c.py"] = "import os\ndef payload(value):\n    return value\n"
    hits = [(path, 2) for path in sources]
    result = python_edit_excerpt("dispatch() and parse()", hits, sources)
    assert len(result.lines) == 42
    assert [line.path for line in result.lines if line.method is None] == imports
    for path, source in sources.items():
        numbers = [line.number for line in result.lines if line.path == path and line.method]
        assert numbers == list(range(2, len(source.splitlines()) + 1))


def test_signature_that_leaves_no_room_for_a_body_does_not_consume_the_import() -> None:
    source = _wide("read", 30)
    hits = [("a.py", 2)]
    assert python_edit_excerpt("read()", hits, {"a.py": source}) == PythonExcerpt((), "")
    source += "def fallback():\n    return 1\n"
    result = python_edit_excerpt("read()", hits, {"a.py": source})
    assert [line.method for line in result.lines] == [None, "fallback", "fallback"]


def test_window_follows_query_terms_then_the_nearest_hit() -> None:
    source = "def dispatch():\n" + "    step()\n" * 80 + "    return check_boxes()\n"
    hits = [("form.py", 40)]
    sources = {"form.py": source}
    topic = python_edit_excerpt("checking boxes", hits, sources)
    anchor = python_edit_excerpt("where", hits, sources)
    assert [line.number for line in topic.lines] == [1, *range(52, 83)]
    assert [line.number for line in anchor.lines] == [1, *range(25, 56)]


def test_long_and_control_lines_are_omitted_without_splitting_or_rewriting_source() -> None:
    source = "def label():\n    a = 'a\x1bb'\n    b = '" + ("b" * 221) + "'\n    return a + b  "
    excerpt = python_edit_excerpt("label", [("a.py", 1)], {"a.py": source})
    assert [line.number for line in excerpt.lines] == [1, 4]
    assert excerpt.context.endswith("    # ...\n    return a + b  ")


def test_no_eligible_function_gives_no_source() -> None:
    source = 'import sys\nclass Example:\n    def explain(self):\n        """Only a docstring."""\n'
    assert python_edit_excerpt("Example", [("a.py", 2)], {"a.py": source}) == PythonExcerpt((), "")


@pytest.mark.parametrize("prefix", ["\n", "# note\n"])
def test_blank_and_comment_lines_do_not_widen_a_function(prefix: str) -> None:
    source = prefix * 1025 + "def read():\n    return 1\n"
    result = python_edit_excerpt("read", [("a.py", 1026)], {"a.py": source})
    assert [line.number for line in result.lines] == [1026, 1027]


def test_comments_and_nonterminating_newlines_count_toward_the_file_limit() -> None:
    source = "#\n" * 33_000 + "def read():\n    return 1\n"
    with pytest.raises(ValueError, match="token limit"):
        python_edit_excerpt("read", [("a.py", 33_001)], {"a.py": source})


def test_continuation_lines_share_a_single_expression_limit() -> None:
    # Four tokens in the assignment and brackets, two per element.
    def source(size: int) -> str:
        return "items = [\n" + "    1,  # item\n" * size + "]\ndef read():\n    return items\n"

    result = python_edit_excerpt("read", [("a.py", 1)], {"a.py": source(510)})
    assert result.lines[-1].text == "    return items"
    with pytest.raises(ValueError, match="token limit"):
        python_edit_excerpt("read", [("a.py", 1)], {"a.py": source(511)})


@pytest.mark.parametrize(
    "path",
    [
        "../a.py",
        "/a.py",
        "a//b.py",
        "a\\b.py",
        "-a.py",
        "a\nb.py",
        "x.txt",
        ".py",
        "x" * 1022 + ".py",
    ],
)
def test_bad_paths_are_rejected_even_if_the_key_matches(path: str) -> None:
    with pytest.raises(ValueError):
        python_edit_excerpt("read", [(path, 1)], {path: "pass"})


@pytest.mark.parametrize(
    "hits",
    [
        None,
        [],
        {("a.py", 1)},
        [["a.py"]],
        [("a.py", 1, 2)],
        [("a.py", 1)] * 2,
        [("a.py", n) for n in range(1, 5)],
        [(None, 1)],
        [("a.py", True)],
        [("a.py", 0)],
        [("a.py", 5)],
        [("a.py", 1.0)],
    ],
)
def test_only_bounded_ordered_physical_locations_are_accepted(hits: Any) -> None:
    with pytest.raises(ValueError):
        python_edit_excerpt("read", hits, {"a.py": "pass\n" * 4})


@pytest.mark.parametrize(
    "source",
    [
        None,
        b"pass",
        "",
        "a\rb",
        "a\0b",
        "broken(",
        "def broken():\npass\n",
        "x" * (256 * 1024 + 1),
        "é" * (128 * 1024 + 1),
        "pass\n" * 33_000,
        "value =" + "+" * 1100 + "1",
    ],
)
def test_malformed_or_excessive_input_rejects_the_whole_selection(source: Any) -> None:
    with pytest.raises(ValueError):
        python_edit_excerpt(
            "read",
            [("a.py", 1), ("b.py", 1)],
            {"a.py": "def read():\n    return 1", "b.py": source},
        )


@pytest.mark.parametrize(
    "sources", [None, {}, {"extra.py": "pass"}, {"a.py": "pass", "extra.py": "pass"}]
)
def test_sources_cover_exactly_the_ranked_paths(sources: Any) -> None:
    with pytest.raises(ValueError):
        python_edit_excerpt("read", [("a.py", 1)], sources)


@pytest.mark.parametrize("query", [None, "  ", "x" * 4097])
def test_invalid_query(query: Any) -> None:
    with pytest.raises(ValueError):
        python_edit_excerpt(query, [("a.py", 1)], {"a.py": "pass"})
