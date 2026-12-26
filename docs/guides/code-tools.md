# Code tools for model integrations

An indexed code namespace and a token with read access let an SDK tool loop investigate
definitions, behavior and relationships with `loom_code_lookup`. Enable it explicitly on
`AgentTools`; the memory tools keep their own namespace. The model chooses whether to call
the tool. Availability and guidance do not guarantee adoption or a performance gain.

```python
tools = bot.tools(
    code_namespace="code-repo",
    only=["loom_code_lookup"],
    max_result_chars=12_000,
)
definitions = tools.definitions("anthropic")
# Give definitions to the model; dispatch its selected name and arguments:
result = await tools.execute("loom_code_lookup", {"kind": "symbol", "target": "pkg.Reader.read"})
```

```ts
const tools = bot.tools(
  { userId: "u1", sessionId: "thread-42" },
  { codeNamespace: "code-repo", only: ["loom_code_lookup"], maxResultChars: 12000 },
);
const definitions = tools.definitions("openai");
const result = await tools.execute("loom_code_lookup", {
  kind: "callers",
  target: "pkg.Reader.read",
  depth: 2,
});
```

Omit `only` to offer the code lookup first, followed by the default memory tools. Without
a code namespace, the default memory tools and their order are unchanged. Explicitly
selecting `loom_code_lookup` without its namespace fails at construction. Generic,
Anthropic and OpenAI definitions use the existing provider formats; no model dependency
is required.

## Choose evidence by intent

Use indexed investigation first for definitions, behavior, callers and prospective
impact, including bug reports that quote an identifier or error. A quoted name does not
make a bug report a literal-search task. Use local tools for an explicit literal-search
request, uncommitted or unindexed files, or insufficient or abstaining results. Reuse
sufficient evidence already supplied. Unrelated work needs no code lookup.

| `kind`    | `target`                                               | Request bound                                                                     |
| --------- | ------------------------------------------------------ | --------------------------------------------------------------------------------- |
| `symbol`  | Named definition, preferably qualified, or `path:line` | 2500 estimated tokens, body enabled; history, examples, lessons and uses disabled |
| `search`  | Natural-language question about behavior               | 3 results, 2500 estimated tokens, lessons disabled                                |
| `callers` | Symbol reference or `path:line`                        | `depth` 1–3, default 1; at most 20 edges, lessons disabled                        |
| `impact`  | Symbol reference or `path:line`                        | `depth` 1–2, default 2; at most 20 impacted symbols per hop, lessons disabled     |

Named lookups accept compact references such as `pkg.Reader.read`,
`src.pkg::Reader::read`, `DB::Context::getSettingsRef`, `std::vector<int>::push_back`,
`Foo::~Foo`, `Foo::operator()` and `src/Foo.cpp:123`. Use a path and line when a signature
needs whitespace. Prose is rejected before these reference-only operations; use `search`
for conceptual questions. `depth` is rejected for `symbol` and `search`.

The application fixes the organization and code namespace. The model may send only
`kind`, `target` and optional `depth`; extra fields, including tenant scope, wire operation
and budgets, are rejected before a request. Authorization errors propagate without
retrying a different scope. Memory tools still address the Agent's memory namespace.

## Find files with the Python code tool

The Python code tool requests one file preview for a question such as
“Which files implement message dispatch?” or “Which file defines Reader?”
Use `search` with a single name or a two-word topic.

```python
result = await tools.execute(
    "loom_code_lookup",
    {"kind": "search", "target": "Which files implement message dispatch?"},
)
```

The tool searches the full question for a two-word topic. For a single name,
it searches the name alone. Both searches turn off reranking and model legs.
It asks for eight ranked hits and returns up to three files with up to three
verified opening lines each. A file without verified source keeps its location.
Check the revision hint before reading a larger range.

The tool suggests files to check first with the optional
`candidate_result_indexes`, a list of zero-based positions in `data.results`.
The [Python host](#select-implementation-files-in-a-python-host) applies
additional declaration checks to its `shortlist`. For example, the tool can
suggest both a module function and a method with the same name while the
host suggests only the module function.

A fresh, low-risk preview can show a single suggested implementation
ahead of tests or a verified Python module declaration ahead of a method
or property with a similar name. When no result names a symbol and every
opening is blank, the one file found by both text and vector search can
lead vector-only hits. The other files keep their order. Scores, warnings
and trace stay intact.
The tool omits the suggestions when the full reply and indexes
would exceed the character limit. Longer requests and questions about behavior
use ordinary search.

## Select implementation files in a Python host

When the next step needs a file name, the host can check the index before it
asks a model to choose. Pass a search question or a definition name and one
code namespace. The SDK sends the query text to the server.

```python
choice = await bot.code.file_selection("RecordReader", namespace="code-repo")
if choice.path is not None:
    print(choice.path)
elif choice.preview:
    # Inspect the search warnings and evidence before deciding what to read.
    print(choice.shortlist, choice.preview["results"])
```

For an identifier with a capital or underscore, or a qualified name, the
host asks `code.symbol` for locations. A single unambiguous implementation
definition matching the spelling and requested scope supplies `path`.
Python stubs and TypeScript declaration files cannot supply an implementation
path or a shortlist entry. Check the indexed revision before editing a checkout.
Keep `definition` for the original reply and its trace.

A miss or ambiguity costs a second request. It returns the same `code.search`
preview as a question, which goes straight to search. The host keeps
the complete `preview` for a model or a person, including any abstention,
partial results, source locations and revision hints. The SDK requests
neither model reranking nor text generation. The server may embed the query.

For triage, `shortlist` suggests the definition path or a tuple of likely files.
A search suggestion needs a fresh, low-risk preview, a common revision and
both lexical and vector support for each proposed file. The leading source
file can match a word by its file name, plural or prefix. A competing
file or directory name can rule that out. Several names in the question
can point to distinct owners in the index. A question naming one declaration
can also get a suggestion when that declaration is the only preview result.

For Python files the host checks the spelling and indentation of a declaration
against the indexed symbol. A bare name can favor one module declaration over
methods of the same name. Otherwise matching functions and methods stay in rank
order. A topic can match words in a class, member or module name. For example,
`XML field helpers` can point to `XMLReader.read_field`. A compound module name
can take precedence over a broader filename when the opening repeats the phrase
and the file ranks first in text search. A question about two declarations can
match one by name and the other by the words in its name.

For a topic such as `read frame`, the host can suggest a Go package function
such as `ReadFrame` or a TypeScript module function such as `readFrame`. The
function name must match two distinct words in the topic. The host checks the
indexed scope and spelling against the path and the first source line, which
must show a simple signature and the opening brace. This check skips methods
and runs only when the question names no symbols and the preview has no
Python implementation files.

A preview always leaves `path` unset and keeps the server order and trace.
An empty tuple leaves the choice open. A suggestion can omit relevant files,
especially for a question that spans modules. Use the full evidence for a
change or explanation.

Loom Lite can keep chunk text, descriptions, locations, search terms and
symbol names in memory for repeated preview searches. The first lexical
or hybrid search builds this index. With the default local model, a
repository with at most 4,096 chunks can qualify. The process keeps up
to three such indexes by default, each for two minutes. Size limits can
rule out a smaller repository too.

Loom checks the underlying tables and the erasure ledger before reuse.
A changed table invalidates the prepared data even when the commit stays
the same. Searches with path or language filters, requests with a deadline
and reads that cannot confirm freshness use regular database queries.
Loom computes vector scores when requested and verifies excerpts against
the indexed source.

### Reuse a file catalog at one commit

A host answering several questions about the same checkout can request a
bounded list of declaration owners once. A catalog contains names and paths.
Keep it in the host process, outside the model prompt. Building it can cost
more than looking up one name.

```python
catalog = await bot.code.file_catalog(
    namespace="code-repo", path_prefix="src/", extension=".py"
)
for question in questions:
    paths = catalog.shortlist(question, expected_commit=checkout_sha) if catalog else ()
    if paths:
        print(paths)
    else:
        choice = await bot.code.file_selection(question, namespace="code-repo")
        print(choice.shortlist, choice.preview)
```

Use the full commit hash from the checkout. The optional directory prefix
ends with a slash and the optional extension starts with a dot. A suggestion
applies only to that scope. The live lookup in this example searches the
whole code namespace.

The SDK requests `code.files` with `include_declarations=true` and up to
500 files. An incomplete or stale listing returns `None`. An empty tuple
means the commit differs or the catalog could not settle the question.
A name can identify an implementation file, two named endpoints can
identify two files, and a topic can match a module and its declarations.
For a two-word topic, one word can name the file and the other a declaration.
A type and an action shared by at least three of its methods can also point
to one file. Competing filenames or directories can rule out the suggestion.
These are suggestions for what to inspect. Verify the relevant source
before editing or explaining a dependency.

Each local lookup uses the original snapshot and makes no request. A
same-commit repair, erasure or change to access can make that snapshot
outdated. Keep it with the reader and repository that requested it. Discard
it when the reader, grants, index or checkout change. For current access and
freshness checks on every question, use the live lookup.

## List declarations across files

Use `await agent.code.files(glob="**", limit=500, include_declarations=True)`
to request declarations in the current code namespace. The glob includes files at
the repository root. Use a narrower glob such as `**/*.py` to limit the listing
to Python files. The default listing contains file metadata only.

Each file's `declarations` list gives the `kind`, `qualified_name`, `name`,
`start_line`, `end_line` and `tier` of each indexed declaration. The kinds are
function, method, fixture, class, struct, interface, enum, type, trait and record.
The tier identifies the source of the line span. An empty list means the index has
no declaration of those kinds for that file. Each span belongs to the file's
`indexed_commit`, which can predate the repository head for an unchanged file.

Loom omits `declarations` from every file if the listing is truncated, an index
error affects any listed file, or freshness or line spans cannot be confirmed.
The listing must fit the reply budget, a 2 MiB serialized size limit and a total
of 8,192 declaration rows across both tiers before duplicates are combined.
Check that the response is complete and every file has the field before using
the declarations. A filtered listing says nothing about files outside the filter.

## Inspect Python methods in a checkout

If the host already has the source, use `python_edit_excerpt` to inspect up
to 42 source lines, with at most 32 per file. Choose one to three distinct
`(path, start_line)` pairs from `choice.preview["results"]` in rank order
when [`file_selection`](#select-implementation-files-in-a-python-host)
returns a preview. Check the warnings, access and checkout commit
before supplying the corresponding files. The helper works on strings in memory. It cannot
check the revision, read files, run the source or send it anywhere.

```python
from loom.python_excerpt import python_edit_excerpt

hits = [("reader.py", 4), ("codec.py", 1)]
sources = {
    "reader.py": """from codec import decode

class Reader:
    def read(self, data):
        value = decode(data)
        return value.strip()
""",
    "codec.py": "def decode(data):\n    return data.decode()\n",
}
excerpt = python_edit_excerpt("How does Reader.read decode data?", hits, sources)
print(excerpt.context)
for line in excerpt.lines:
    if line.editable:
        print(line.path, line.number, line.method, line.text)
```

The helper ranks module functions and methods by names, words and hit
locations. The display labels each method and marks gaps in its body
with `# ...`. Each line record keeps the one-based number and original
text without the line ending. `editable` suggests implementation lines.
Check the source before editing.

A single call matching a helper declaration hit can shorten the caller
to its signature and call site. Names alone cannot establish a call
relationship. Pass `compress_callers=False` to keep more of the caller.

Supply exactly the named repository-relative `.py` files, each at most
256 KiB in UTF-8, and a question of at most 4,096 characters. The parser
limits each file to 65,536 tokens and each logical line to 1,024 tokens.
Invalid inputs raise `ValueError`. An empty excerpt means no eligible
function with a separate body line fit the limits.

## Read bounded results

The returned JSON contains `op`, `request_id`, `scope` and the server's `data`. Request IDs
come from the SDK transport and identify the call in the server ledger. Preserve source
commits, file and line citations, ambiguity, abstention, elision and graph uncertainty
when answering. Parser-tier edges and lower-bound counts do not establish an exhaustive
call graph; an empty edge list does not prove that no callers exist.

`max_result_chars` / `maxResultChars` defaults to 8000. With code lookup enabled it must
be an integer of at least 256. The 12000-character example above leaves more room for a
2500-token body response and its metadata; the character cap still applies.

Code responses remain valid JSON. If needed, the client removes whole bodies, retaining
their pointers and marking them `elided`, then removes whole evidence rows. A
`client_truncation` block reports `omitted_bodies`, `omitted_rows` by section,
`reason: "max_result_chars"` and `insufficient: true`. These client omissions make the
evidence incomplete even if the preserved server `epistemic` value says `exact`.
Do not infer absence from omitted evidence. Increase the application budget or read the
cited local source when needed.

If uncertainty metadata cannot fit, the result contains no partial `data` and explicitly
reports `metadata_omitted: true` and `insufficient: true`. If the scope and request
metadata also exceed the cap, only that insufficiency block is returned. The client never
slices JSON or silently turns a partial answer into an exact one. Memory-tool result
formatting retains its existing behavior.

The SDK examples demonstrate the dispatcher without an agent model:
[Python](../../sdk/python/examples/code_lookup.py) and
[TypeScript](../../sdk/typescript/examples/code-lookup/index.mjs). Supplying definitions
to a model still requires the application's ordinary tool loop. These helpers exercise
code lookup; they do not establish memory, imported coverage or test-gate effectiveness.
