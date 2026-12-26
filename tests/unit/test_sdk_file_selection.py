"""A file picker can return one index definition without a model selection."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from loom.code import CodeClient

pytestmark = pytest.mark.asyncio


def _definition(**changes: Any) -> dict[str, Any]:
    row = dict(
        path="pkg/reader.py",
        symbol="pkg.reader::Reader",
        start_line=6,
        end_line=15,
        tier="treesitter",
        kind="symbol",
    )
    row.update(changes)
    return row


def _answer(**changes: Any) -> dict[str, Any]:
    return {"definitions": [_definition()], "ambiguous": False, "trace_run_id": "symbol", **changes}


def _agent(*answers: dict[str, Any]) -> Any:
    agent = Mock(org="docs")
    agent.transport.post = AsyncMock(side_effect=answers)
    return agent


@pytest.mark.parametrize(
    "query", ["Reader", "HTTP2Reader", "file_reader", "pkg.reader.Reader", "reader::Reader"]
)
async def test_one_exact_name_finishes_before_search(query: str) -> None:
    name = query if query.isidentifier() else "Reader"
    result = _answer(definitions=[_definition(symbol="pkg.reader::" + name)])
    agent = _agent(result)
    decision = await CodeClient(agent).file_selection(query, namespace="code-lib")
    assert decision.path == "pkg/reader.py"
    assert decision.shortlist == ("pkg/reader.py",)
    assert decision.definition is result
    assert decision.preview is None
    agent.transport.post.assert_awaited_once_with(
        "/v1/code.symbol",
        {
            "org": "docs",
            "namespace": "code-lib",
            "name": query,
            "include_body": False,
            "include_relationships": False,
            "include_examples": False,
            "include_lessons": False,
            "include_history": False,
            "lead": False,
        },
    )


async def test_server_ignoring_relationship_option_keeps_the_complete_reply() -> None:
    reply = _answer(ignored_args=["include_relationships"], documented_in=[{"path": "guide.md"}])
    agent = _agent(reply)
    decision = await CodeClient(agent).file_selection("Reader", namespace="code-lib")
    assert decision.path == "pkg/reader.py"
    assert decision.definition is reply
    agent.transport.post.assert_awaited_once()


@pytest.mark.parametrize(
    "query", ["where is the reader?", "reader", "1 + 2", "dir/module.py", "reader.py:9"]
)
async def test_no_extra_definition_request_on_prose(query: str) -> None:
    result = {"results": [], "abstain": True, "note": "index is incomplete"}
    agent = _agent(result)
    decision = await CodeClient(agent).file_selection(query, namespace="code-lib")
    assert decision.definition is None
    assert decision.preview is result
    assert decision.path is None
    agent.transport.post.assert_awaited_once_with(
        "/v1/code.search",
        {
            "org": "docs",
            "namespace": "code-lib",
            "query": query,
            "bodies": "preview",
            "top_k": 8,
            "annotate": False,
            "include_lessons": False,
            "llm_legs": "none",
            "rerank": "none",
        },
    )


@pytest.mark.parametrize(
    "reply",
    [
        _answer(ambiguous=True),
        _answer(ambiguous=None),
        _answer(definitions=[]),
        _answer(definitions=[_definition(), _definition(path="other.py")]),
        _answer(definitions=[_definition(symbol="pkg.reader::reader")]),
        _answer(definitions=[_definition(symbol="pkg.other::Reader")]),
        _answer(definitions=[_definition(path="tests/test_reader.py")]),
        _answer(resolved_by="registration"),
        _answer(candidates=[{}]),
        _answer(partial=True),
        _answer(epistemic="partial"),
        _answer(coverage={"complete": False}),
        _answer(as_of={"stale": True}),
        _answer(fanout=True),
        _answer(definitions=[_definition(namespace="code-other")]),
        _answer(definitions=[_definition(path="../other.py")]),
        _answer(definitions=[_definition(path="pkg/reader.py\nnext")]),
        _answer(definitions=[_definition(start_line=0)]),
        _answer(definitions=[None]),
    ],
)
async def test_uncertain_definitions_leave_the_full_preview_to_the_caller(
    reply: dict[str, Any],
) -> None:
    preview = {"abstain": False, "results": [{"path": "lib/a.py"}], "trace_run_id": "preview"}
    agent = _agent(reply, preview)
    decision = await CodeClient(agent).file_selection("reader::Reader", namespace="code-lib")
    assert decision.path is None
    assert decision.definition is reply and decision.preview is preview
    calls = agent.transport.post.await_args_list
    assert [c.args[0] for c in calls] == ["/v1/code.symbol", "/v1/code.search"]
    for c in calls:
        assert c.args[1]["org"] == "docs" and c.args[1]["namespace"] == "code-lib"


async def test_permission_error_is_not_a_miss() -> None:
    agent = _agent()
    agent.transport.post.side_effect = PermissionError
    with pytest.raises(PermissionError):
        await CodeClient(agent).file_selection("Reader", namespace="code-lib")
    assert agent.transport.post.await_count == 1


@pytest.mark.parametrize("namespace", ["", "-", "  ", " code-lib "])
async def test_repository_is_required(namespace: str) -> None:
    agent = _agent()
    with pytest.raises(ValueError, match="namespace"):
        await CodeClient(agent).file_selection("Reader", namespace=namespace)
    agent.transport.post.assert_not_called()


def _preview(*rows: tuple[str, str], **changes: Any) -> dict[str, Any]:
    return {
        "as_of": {"status": "fresh", "stale": False, "commit": "a" * 40},
        "retrieval_risk": "low",
        "results": [
            {
                "path": path,
                "symbol": symbol,
                "via": "both",
                "start_line": 1,
                "end_line": 4,
                "body": "1\tclass Service:\n",
                "granularity": "preview",
                "elided": False,
                "next": "code.read expected_commit=" + "a" * 40,
            }
            for path, symbol in rows
        ],
        **changes,
    }


@pytest.mark.parametrize(
    ("query", "rows", "expected"),
    [
        (
            "message dispatch",
            [("lib/messages.py", ""), ("lib/client.py", "")],
            ("lib/messages.py",),
        ),
        ("authentication flow", [("pkg/_auth.py", ""), ("pkg/misc.py", "")], ("pkg/_auth.py",)),
        ("data mapping", [("pkg/data.py", ""), ("src/data.py", "")], ()),
        ("media export helpers", [("pkg/helpers.py", ""), ("src/media/export.py", "")], ()),
        ("data handling", [("pkg/io.py", ""), ("pkg/data.py", "")], ()),
        ("why do retries work", [("pkg/retry.py", "")], ()),
        ("read options", [("tests/options.py", ""), ("src/options.py", "")], ("src/options.py",)),
        (
            "follow Buffer.push to write_page",
            [
                ("lib/mem.py", "lib.mem::Buffer::push"),
                ("lib/io.py", "lib.io::write_page"),
                ("lib/noise.py", ""),
            ],
            ("lib/mem.py", "lib/io.py"),
        ),
        (
            "follow Buffer.push to write_page",
            [
                ("lib/mem.py", "lib.mem::Buffer::push"),
                ("lib/io.py", "lib.io::write_page"),
                ("lib/other.py", "lib.other::write_page"),
            ],
            (),
        ),
        ("trace save_file to MissingTarget", [("src/save.py", "src.save::save_file")], ()),
    ],
)
async def test_shortlist_keeps_the_original_evidence(
    query: str, rows: list[tuple[str, str]], expected: tuple[str, ...]
) -> None:
    preview = _preview(*rows)
    agent = _agent(preview)
    result = await CodeClient(agent).file_selection(query, namespace="code-lib")
    assert result.shortlist == expected
    assert result.path is None and result.preview is preview
    agent.transport.post.assert_awaited_once()


@pytest.mark.parametrize(
    "change",
    [
        {"retrieval_risk": "medium"},
        {"partial": True},
        {"as_of": {"stale": True}},
        {"as_of": {}},
        {"abstain": True},
        {"coverage": {"complete": False}},
        {"fanout": True},
        {"legs_timed_out": ["lexical"]},
        {"epistemic": "partial"},
        {"results": [None]},
    ],
)
async def test_unreliable_preview_does_not_suggest_files(change: dict[str, Any]) -> None:
    preview = _preview(("src/reader.py", ""), **change)
    result = await CodeClient(_agent(preview)).file_selection(
        "reader configuration", namespace="code-lib"
    )
    assert not result.shortlist and result.preview is preview


@pytest.mark.parametrize(
    "change",
    [
        {"via": "vector"},
        {"path": "../reader.py"},
        {"namespace": "code-other"},
        {"next": ""},
        {"granularity": "card"},
        {"elided": True},
        {"body": "5\tdef invalid():\n"},
        {"start_line": False},
        {"symbol": 42},
        {"body": ""},
    ],
)
async def test_invalid_location_is_not_evidence(change: dict[str, Any]) -> None:
    preview = _preview(("src/reader.py", ""))
    preview["results"][0].update(change)
    result = await CodeClient(_agent(preview)).file_selection(
        "reader configuration", namespace="code-lib"
    )
    assert not result.shortlist and result.preview is preview


@pytest.mark.parametrize("suffix", [".pyi", ".d.ts", ".d.mts", ".d.cts", ".D.TS"])
async def test_a_type_stub_can_explain_a_result_but_cannot_supply_an_implementation(
    suffix: str,
) -> None:
    path = f"src/reader{suffix}"
    symbol = _answer(definitions=[_definition(path=path)])
    preview = _preview((path, "pkg.reader::Reader"))
    agent = _agent(symbol, preview)
    result = await CodeClient(agent).file_selection("Reader", namespace="code-lib")
    assert not result.path and not result.shortlist
    assert result.definition is symbol and result.preview is preview
    scan = await CodeClient(_agent(preview)).file_selection("reader options", namespace="code-lib")
    assert not scan.shortlist and scan.preview is preview


@pytest.mark.parametrize("weak", [False, True])
async def test_bare_function_name_keeps_each_matching_owner(weak: bool) -> None:
    preview = _preview(
        ("pkg/store.py", "pkg.store::Store::put"),
        ("pkg/model.py", "pkg.model::put::validate"),
        ("pkg/api.py", "pkg.api::put"),
    )
    for row in preview["results"]:
        row["kind"] = "function"
    if weak:
        preview["results"][-1]["via"] = "vector"
    agent = _agent(preview)
    result = await CodeClient(agent).file_selection("put", namespace="code-lib")
    assert result.shortlist == (() if weak else ("pkg/store.py", "pkg/api.py"))
    assert result.path is None and result.preview is preview
    agent.transport.post.assert_awaited_once()


@pytest.mark.parametrize(
    ("query", "kind", "expected"),
    [
        ("where does ItemBuffer fill", "class_skeleton", ("src/io.py",)),
        ("explain Buffer", "class_skeleton", ()),
        ("where does πItemBuffer fill", "class_skeleton", ()),
        ("where does a\u0301ItemBuffer fill", "class_skeleton", ()),
        ("where does 9ItemBuffer fill", "class_skeleton", ()),
        ("how does ItemBuffer call open_file", "class_skeleton", ()),
        ("where does ItemBuffer fill", "other", ()),
    ],
)
async def test_one_named_declaration_in_a_single_preview(
    query: str, kind: str, expected: tuple[str, ...]
) -> None:
    preview = _preview(("src/io.py", "src.io::ItemBuffer"))
    preview["results"][0]["kind"] = kind
    result = await CodeClient(_agent(preview)).file_selection(query, namespace="code-lib")
    assert result.shortlist == expected
    assert result.path is None and result.preview is preview


async def test_a_named_declaration_preserves_unicode_components() -> None:
    preview = _preview(("src/io.py", "src.io::πBuffer"))
    preview["results"][0]["kind"] = "class"
    result = await CodeClient(_agent(preview)).file_selection(
        "explain `io::πBuffer`.", namespace="code-lib"
    )
    assert result.shortlist == ("src/io.py",)


@pytest.mark.parametrize("other", ["pkg.api::Put", "pkg.api::put_more", "pkg.api::put::x"])
async def test_a_topic_and_a_near_match_do_not_identify_two_functions(other: str) -> None:
    preview = _preview(("lib/app.py", "lib.app::put"), ("lib/api.py", other))
    for row in preview["results"]:
        row["kind"] = "function"
    result = await CodeClient(_agent(preview)).file_selection("put", namespace="code-lib")
    assert not result.shortlist


def _python_preview(*definitions: tuple[str, str, str], **changes: Any) -> dict[str, Any]:
    preview = _preview(*[(path, symbol) for path, symbol, _ in definitions], **changes)
    for row, (_, _, opening) in zip(preview["results"], definitions, strict=True):
        row["body"] = "".join(f"{i}\t{line}\n" for i, line in enumerate(opening.splitlines(), 1))
        row["kind"] = "class_skeleton" if opening.startswith("class ") else "function"
    return preview


async def test_file_selection_prefers_one_module_function_over_a_method() -> None:
    preview = _python_preview(
        ("pkg/cache.py", "pkg.cache::Cache::read", "    def read(self):"),
        ("pkg/io.py", "pkg.io::read", "async def read(stream):"),
    )
    result = await CodeClient(_agent(preview)).file_selection("read", namespace="code-lib")
    assert result.shortlist == ("pkg/io.py",)
    assert result.preview is preview and result.path is None
    assert preview["results"][0]["path"] == "pkg/cache.py"


@pytest.mark.parametrize(
    ("query", "path", "symbol", "opening"),
    [
        ("frame parsers", "lib/io.py", "lib.io::frameparser", "def frameparser(data):"),
        ("frame decoding", "lib/frames.py", "lib.frames::decode", "def decode(data):"),
        ("asset storage", "lib/io.py", "lib.io::Assets::load_assets", "    def load_assets(self):"),
        (
            "XML field helpers",
            "lib/io.py",
            "lib.io::XMLReader::read_field",
            "    def read_field(self):",
        ),
    ],
)
async def test_python_preview_corroborates_a_topic(
    query: str, path: str, symbol: str, opening: str
) -> None:
    preview = _python_preview(
        ("pkg/api.py", "pkg.api::process", "def process():"),
        (path, symbol, opening),
    )
    result = await CodeClient(_agent(preview)).file_selection(query, namespace="code-lib")
    assert result.shortlist == (path,)
    assert result.path is None and result.preview is preview


async def test_specific_module_name_needs_the_same_phrase_in_its_opening() -> None:
    preview = _python_preview(
        ("pkg/frames.py", "pkg.frames::Frame", "class Frame:"),
        ("pkg/frameparse.py", "", '"""Frame parsing and encoding."""'),
    )
    preview["results"][1].update(kind="other", lexical_rank=1)
    for expected in ("pkg/frameparse.py", "pkg/frames.py"):
        result = await CodeClient(_agent(preview)).file_selection(
            "frame parsing and encoding", namespace="code-lib"
        )
        assert result.shortlist == (expected,)
        preview["results"][1]["body"] = "1\timport sys\n"


async def test_python_preview_keeps_independent_owners_for_two_questions() -> None:
    preview = _python_preview(
        ("pkg/io.py", "pkg.io::read_frame", "def read_frame(stream):"),
        ("pkg/core.py", "pkg.core::FrameDecoder", "class FrameDecoder:"),
    )
    result = await CodeClient(_agent(preview)).file_selection(
        "Where does read_frame get data and where is the frame decoder?", namespace="code-lib"
    )
    assert result.shortlist == ("pkg/io.py", "pkg/core.py")
    assert result.preview is preview and result.path is None


@pytest.mark.parametrize(
    "change",
    [
        {"via": "vector"},
        {"namespace": "code-other"},
        {"path": "src/test_parser.py"},
        {"path": "src/io.js"},
        {"next": "code.read expected_commit=" + "b" * 40},
        {"kind": "other"},
        {"body": "1\t# def frameparser():\n"},
        {"body": "1\tdef frameparser_extra():\n"},
    ],
)
async def test_unverified_declaration_cannot_win_a_topic(change: dict[str, Any]) -> None:
    preview = _python_preview(("pkg/io.py", "pkg.io::frameparser", "def frameparser():"))
    preview["results"][0].update(change)
    result = await CodeClient(_agent(preview)).file_selection("frame parsers", namespace="code-lib")
    assert not result.shortlist


async def test_two_matching_declarations_leave_the_choice_open() -> None:
    preview = _python_preview(
        ("pkg/io.py", "pkg.io::frameparser", "def frameparser(data):"),
        ("pkg/api.py", "pkg.api::frameparser", "def frameparser(*args):"),
    )
    result = await CodeClient(_agent(preview)).file_selection("frame parsers", namespace="code-lib")
    assert not result.shortlist


@pytest.mark.parametrize(
    "warning", [{"degraded": {"index": "partial"}}, {"note": "Incomplete index"}]
)
async def test_file_selection_preserves_warnings_without_a_shortlist(
    warning: dict[str, Any],
) -> None:
    preview = _python_preview(("pkg/io.py", "pkg.io::read", "def read():"), **warning)
    result = await CodeClient(_agent(preview)).file_selection("read", namespace="code-lib")
    assert not result.shortlist and result.preview is preview


async def test_python_preview_distinguishes_a_named_owner_from_a_noun() -> None:
    preview = _python_preview(
        ("pkg/core.py", "pkg.core::Registry::load", "    def load(self):"),
        ("pkg/view.py", "pkg.view::View::as_view", "    def as_view(self):"),
    )
    result = await CodeClient(_agent(preview)).file_selection(
        "how does Registry create a view", namespace="code-lib"
    )
    assert result.shortlist == ("pkg/core.py",)
    other = await CodeClient(_agent(preview)).file_selection(
        "how do Registry and View interact", namespace="code-lib"
    )
    assert not other.shortlist


async def test_python_preview_requires_evidence_beyond_a_repeated_identifier() -> None:
    preview = _python_preview(
        ("pkg/io.py", "pkg.io::read_frame", "def read_frame(stream):"),
        ("pkg/core.py", "pkg.core::ReadFrame", "class ReadFrame:"),
    )
    for query in ("Where is read_frame?", "Trace read_frame to MissingClass"):
        result = await CodeClient(_agent(preview)).file_selection(query, namespace="code-lib")
        assert not result.shortlist


@pytest.mark.parametrize("via", ["lexical", "vector"])
async def test_python_module_and_method_need_both_legs(via: str) -> None:
    preview = _python_preview(
        ("pkg/cache.py", "pkg.cache::Cache::read", "    def read(self):"),
        ("pkg/io.py", "pkg.io::read", "def read(stream):"),
    )
    preview["results"][0]["via"] = via
    result = await CodeClient(_agent(preview)).file_selection("read", namespace="code-lib")
    assert not result.shortlist


async def test_python_declarations_at_module_scope_keep_each_owner() -> None:
    preview = _python_preview(
        ("pkg/one.py", "pkg.one::read", "@cached\ndef read(stream):"),
        ("pkg/two.py", "pkg.two::read", "def read(stream):"),
    )
    result = await CodeClient(_agent(preview)).file_selection("read", namespace="code-lib")
    assert result.shortlist == ("pkg/one.py", "pkg/two.py")


@pytest.mark.parametrize(
    ("path", "symbol", "opening"),
    [
        ("pkg/io.go", "pkg.stream::ReadFrame", "func ReadFrame(data []byte) error {"),
        ("io.go", "/.stream::ReadFrame", "func ReadFrame() {"),
        ("src/io.mts", "src.io::readFrame", "export function readFrame(): Promise<Frame> {"),
        ("src/io.cts", "src.io::readFrame", "function readFrame() {"),
        ("src/io.ts", "src.io::readFrame", "function readFrame(): readonlyFrame {"),
        ("src/io.ts", "src.io::readFrame", "export async function readFrame(stream: Source) {"),
        ("io.tsx", "io::readFrame", "export default function readFrame(): Frame {"),
    ],
)
async def test_topic_matches_an_indexed_top_level_function(
    path: str, symbol: str, opening: str
) -> None:
    preview = _preview(("lib/codec.ts", "lib.codec::process"), (path, symbol))
    preview["results"][0].update(kind="function", body="1\tfunction process() {\n")
    preview["results"][1].update(kind="function", start_line=3, body=f"3\t{opening}\n")
    agent = _agent(preview)
    result = await CodeClient(agent).file_selection("read frame", namespace="code-lib")
    assert result.shortlist == (path,)
    assert result.path is None and result.preview is preview
    assert result.preview["results"][0]["path"] == "lib/codec.ts"
    agent.transport.post.assert_awaited_once()


async def test_topic_can_match_two_words_in_a_longer_question() -> None:
    preview = _preview(("src/codec.ts", "src.codec::decodeHeaders"))
    preview["results"][0].update(kind="function", body="1\texport function decodeHeaders() {\n")
    result = await CodeClient(_agent(preview)).file_selection(
        "where does the client decode response headers?", namespace="code-lib"
    )
    assert result.shortlist == ("src/codec.ts",)


@pytest.mark.parametrize(
    ("opening", "closing"),
    [
        ("keyof {", '} { return "field" }'),
        ("readonly{", "}[] { return [] }"),
    ],
)
async def test_typescript_return_type_braces_do_not_open_a_function(
    opening: str, closing: str
) -> None:
    preview = _preview(("src/io.ts", "src.io::readFrame"))
    preview["results"][0].update(
        kind="function",
        end_line=3,
        body=f"1\texport function readFrame(): {opening}\n2\t  field: number\n3\t{closing}\n",
    )
    result = await CodeClient(_agent(preview)).file_selection("read frame", namespace="code-lib")
    assert not result.shortlist and result.preview is preview


@pytest.mark.parametrize(
    ("path", "symbol", "opening"),
    [
        ("pkg/io.go", "pkg.stream::ReadFrame", "func ReadFrame(data []byte) error"),
        ("pkg/io.go", "pkg.stream::ReadFrame", "func ReadFrame() interface {"),
        ("pkg/io.go", "pkg.stream::ReadFrame", "func ReadFrame() []struct {"),
        ("pkg/io.go", "pkg.stream::ReadFrame", "func (s *Stream) ReadFrame() {"),
        ("pkg/io.go", "pkg.stream::Reader::ReadFrame", "func ReadFrame() {"),
        ("pkg/io.go", "other.stream::ReadFrame", "func ReadFrame() {"),
        ("pkg/io_test.go", "pkg.stream::ReadFrame", "func ReadFrame() {"),
        ("src/io.ts", "src.io::readFrame", "export function readFrame(): void;"),
        ("src/io.ts", "src.io::readFrame", "export function readFrame(): Promise<{"),
        ("src/io.ts", "src.io::readFrame", "export const readFrame = () => {"),
        ("src/io.ts", "src.io::readFrame", "export function readFrameExtra() {"),
        ("src/io.ts", "src.io::readFrame", "export function ReadFrame() {"),
        ("src/io.ts", "src.io::readFrame", "// function readFrame() {"),
        ("src/io.ts", "src.io::readFrame", "  function readFrame() {"),
        ("src/io.ts", "src.other::readFrame", "function readFrame() {"),
        ("src/io.d.ts", "src.io.d::readFrame", "function readFrame() {"),
        ("src/io.js", "src.io::readFrame", "function readFrame() {"),
    ],
)
async def test_topic_needs_the_function_body_and_matching_scope(
    path: str, symbol: str, opening: str
) -> None:
    preview = _preview((path, symbol))
    preview["results"][0].update(kind="function", body=f"1\t{opening}\n")
    result = await CodeClient(_agent(preview)).file_selection("read frame", namespace="code-lib")
    assert not result.shortlist


@pytest.mark.parametrize(
    "change",
    [
        {"via": "lexical"},
        {"via": "vector"},
        {"kind": "other"},
        {"body": "2\tfunc ReadFrame() {\n"},
        {"next": "code.read expected_commit=" + "b" * 40},
    ],
)
async def test_topic_requires_a_verified_opening_on_the_indexed_line(
    change: dict[str, Any],
) -> None:
    preview = _preview(("io.go", "/.stream::ReadFrame"))
    preview["results"][0].update(kind="function", body="1\tfunc ReadFrame() {\n")
    preview["results"][0].update(change)
    result = await CodeClient(_agent(preview)).file_selection("read frame", namespace="code-lib")
    assert not result.shortlist


async def test_two_function_implementations_leave_the_topic_open() -> None:
    preview = _preview(("io.go", "/.stream::ReadFrame"), ("io.ts", "io::readFrame"))
    preview["results"][0].update(kind="function", body="1\tfunc ReadFrame() {\n")
    preview["results"][1].update(kind="function", body="1\texport function readFrame() {\n")
    result = await CodeClient(_agent(preview)).file_selection("read frame", namespace="code-lib")
    assert not result.shortlist


async def test_topic_needs_two_distinct_words_in_the_function_name() -> None:
    preview = _preview(
        ("pkg/api.go", "pkg.stream::Connect"), ("pkg/frames.go", "pkg.stream::ReadFrame")
    )
    preview["results"][0].update(kind="function", body="1\tfunc Connect() {\n")
    preview["results"][1].update(kind="function", body="1\tfunc ReadFrame() {\n")
    for query in ("discard frames", "frame failures", "frame frame"):
        result = await CodeClient(_agent(preview)).file_selection(query, namespace="code-lib")
        assert not result.shortlist


async def test_a_mixed_preview_keeps_the_python_suggestion() -> None:
    preview = _preview(("io.py", "io::readFrame"), ("io.ts", "io::readFrame"))
    preview["results"][0].update(kind="function", body="1\tdef readFrame():\n")
    preview["results"][1].update(kind="function", body="1\texport function readFrame() {\n")
    result = await CodeClient(_agent(preview)).file_selection("read frame", namespace="code-lib")
    assert result.shortlist == ("io.py",)
