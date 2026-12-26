# Headless bots

A headless bot runs with no person to paste a token, notice a silent failure or say
"remember this". This guide covers the bot's identity, a connection check, the runtimes
(a coding agent driven through its SDK or its headless command line, or the bot's own
process), what the bot writes, and how to diagnose a bot that has gone quiet.

## 1. Give the bot an identity

The `loom` CLI ships in the server image and installs from a clone with `pip install -e .`.
The SDK package (`clickhouse-loom`) installs no `loom` executable:
`python -m loom <command>` runs its client commands, and the commands of this section are
the server package's.

**With self-signup.** On a server with `LOOM_SELF_SIGNUP=open` the bot signs itself up:

```bash
loom init --agent nightly-triage --server-url https://<loom> --purpose "Files the nightly failures."
```

`loom init`:

1. Creates the namespace `agent-nightly-triage` (`--purpose` becomes its description).
2. Grants a service-account subject `writer` on it.
3. Writes the token to `~/.loom/token` (mode 0600) and the URL, namespace and org to
   `~/.loom/config.json` (`--token-path` and `--config-path` move them).
4. Prints a claim code and the claim page's address (`/oauth/agent-claim`). A person enters
   the code there once, with a password of their own, and from then on signs in with the
   namespace name and that password as its admin. The code never signs in, and a second claim
   with it is refused. The bot's token keeps working.

`--ttl-days` sets the token lifetime (default 365). `--org` picks an org other than the
server's self-signup org.

**In CI**, use `--no-files` to print the token rather than save the CLI's configuration
files, then store it as a secret. The token is the first output line. Create the
capture file with mode `600` before redirecting output:

```bash
install -m 600 /dev/null token.txt &&
  loom init --agent ci-reviewer --server-url https://<loom> --no-files | head -n 1 > token.txt
```

With `--json` the sign-up result is printed as JSON without the token; with
`--json --no-files` the token rides inside that JSON, the only place it lands.

**Without self-signup**, an operator mints the token, or a person creates one under
**Settings → Tokens** that reads only the bot's namespaces:

```bash
loom mint-token --subject ci-reviewer --org <org> --namespaces agent-ci --roles writer \
  --service-account --ttl-days 30 --save
```

For a bot that reads a shared namespace first and saves to its own, the token names both,
in read order, and says where its calls that name no namespace save:

```bash
loom mint-token --subject ci-reviewer --org <org> --namespace-role team-shared=viewer \
  --namespace-role agent-ci=writer --saves-to agent-ci --service-account --ttl-days 30 --save
```

See [tokens and grants](tokens-and-grants.md) for roles, lifetimes and rotation.

**A bot registered with a key** (`loom bot create`) needs no stored token: run it with
`LOOM_CLIENT_ID` and its key, and the SDK gets and renews an hour's token itself. With
`LOOM_DPOP=1` that token is bound to a key the process holds, so a copy of it is useless
alone: see [tokens bound to the bot's key](../operations/sso.md#tokens-bound-to-the-bots-key-dpop).

**A chat bot that answers conversations** is registered as a bot with a key, and with the
groups whose membership it may check before it answers a private conversation under one:

```bash
loom bot create --name support-chat --org <org> --namespace-role col-support=viewer \
  --generate-key support-chat.pem --audience-groups group:support
```

Its own token then calls `identity.members_in` for those groups alone
([choosing an audience](audience-scoped-retrieval.md#choosing-an-audience)). Changing the
groups is a replace (`--replace`), which ends the bot's earlier tokens.

### Which writer rule a credential follows

A write's label is computed under one of two writer rules, and the credential decides
which:

| Credential                         | Made by                                                               | Writer rule |
| ---------------------------------- | --------------------------------------------------------------------- | ----------- |
| `loom init --agent`                | the bot itself, on a server with self-signup                          | `bot`       |
| plugin self-signup                 | a coding-agent plugin's first run, on a server with self-signup       | `bot`       |
| `loom mint-token`                  | an operator                                                           | `bot`       |
| `loom mint-token --user-token`     | an operator, as a person's own token not pinned with `--read-user-id` | `person`    |
| Settings → Tokens, Standard token  | a person, for a script, a CI job or a shared bot                      | `bot`       |
| Settings → Tokens, My coding agent | a person, for a coding agent that acts as them                        | `person`    |
| `loom token create`                | a person, from a terminal                                             | `bot`       |
| `loom token create --personal`     | a person, for a coding agent that acts as them                        | `person`    |
| `loom bot create`                  | an operator, registering the bot                                      | `bot`       |
| sign-in and OAuth                  | a person signing in to the dashboard, the CLI or an MCP client        | `person`    |

Under the bot rules a write made from what the bot read carries the label of what it read,
so the bot declares `labels: []` only for content from outside Loom. Under the person rules
a write carries only what it declares, since the person's own reach stands in for their
runs ([labels](../architecture/labels.md#computing-a-writes-label)).

## 2. Check the connection before the first run

```bash
LOOM_BASE_URL=https://<loom> LOOM_API_KEY="$(cat token.txt)" loom doctor --client
```

`loom doctor --client` resolves the server and the token the way the plugin hooks and the SDK
do, and says where each came from. It probes `/v1/health` and `namespace.list_mine`, and
checks that the token can write the bot's namespace. Each problem is a `FAIL` line naming the
fix, and the exit code is non-zero, so the command works as a CI gate:

```yaml
- run: loom doctor --client --server-url ${{ vars.LOOM_BASE_URL }} --token ${{ secrets.LOOM_API_KEY }}
```

`--json` emits the checks and the problem list as JSON for a pipeline that parses them.

## 3. Connect the runtime

### Claude Agent SDK or `claude -p`

The Agent SDK and `claude -p` start the same agent. A session loads Loom in one of three
ways:

| Route                                                    | The session gets                                                                     | Needs                                                                           |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------- |
| [The plugin, loaded by path](#the-plugin-loaded-by-path) | the MCP tools, the hooks (capture, primer, recall, code shunt, gates) and the skills | a clone of the Loom repository, Node.js 18 or newer, a session that is not bare |
| [The MCP entry alone](#the-mcp-entry-alone)              | the tools and the server's startup instructions                                      | the instruction block in the project's `CLAUDE.md`                              |
| [Bare mode](#bare-mode)                                  | the tools, mounted by flag                                                           | the instruction block appended to the system prompt                             |

These sessions load no skill from an MCP server, so Loom's skills reach them only as
files: the plugin's, or a skills folder in the project
([coding agents](../features/integrations/index.md#coding-agents)).

#### The plugin, loaded by path

A session takes a plugin from a local directory, with no install step. Loom's is
`integrations/claude-code-plugin` in a clone of the repository. Loaded this way it works
as it does installed: its MCP entry connects to `LOOM_BASE_URL` on the `coding` toolset
with the token in the header, its hooks run and its skills are listed
([Claude Code plugin](../features/integrations/claude-code.md)).

```bash
export LOOM_BASE_URL=https://<loom> LOOM_API_KEY="$(cat token.txt)"
claude -p "Fix the failing retry test." \
  --plugin-dir /srv/loom/integrations/claude-code-plugin \
  --setting-sources project \
  --allowedTools "mcp__plugin_clickhouse-loom_loom__*" "Skill" \
  --output-format stream-json --verbose
```

The same session from the Python Agent SDK:

```python
import asyncio
import os

from claude_agent_sdk import ClaudeAgentOptions, SystemMessage, query

PLUGIN = "/srv/loom/integrations/claude-code-plugin"


async def main() -> None:
    options = ClaudeAgentOptions(
        cwd="/work/repo",
        plugins=[{"type": "local", "path": PLUGIN}],
        setting_sources=["project"],
        skills=[
            "clickhouse-loom:loom-code",
            "clickhouse-loom:loom-memory",
            "clickhouse-loom:loom-mentor",
        ],
        allowed_tools=["mcp__plugin_clickhouse-loom_loom__*"],
        env={
            "LOOM_BASE_URL": "https://<loom>",
            "LOOM_API_KEY": os.environ["LOOM_API_KEY"],
        },
    )
    async for message in query(prompt="Fix the failing retry test.", options=options):
        if isinstance(message, SystemMessage) and message.subtype == "init":
            plugins = [p["name"] for p in message.data.get("plugins", [])]
            down = [
                s["name"]
                for s in message.data.get("mcp_servers", [])
                if s["status"] in ("failed", "needs-auth")
            ]
            if "clickhouse-loom" not in plugins or down:
                raise RuntimeError(f"Loom did not load: plugins={plugins}, failed={down}")


asyncio.run(main())
```

And from the TypeScript Agent SDK, where `env` replaces the inherited environment:

```typescript
import { query } from "@anthropic-ai/claude-agent-sdk";

const plugin = "/srv/loom/integrations/claude-code-plugin";

for await (const message of query({
  prompt: "Fix the failing retry test.",
  options: {
    cwd: "/work/repo",
    plugins: [{ type: "local", path: plugin }],
    settingSources: ["project"],
    skills: [
      "clickhouse-loom:loom-code",
      "clickhouse-loom:loom-memory",
      "clickhouse-loom:loom-mentor",
    ],
    allowedTools: ["mcp__plugin_clickhouse-loom_loom__*"],
    env: { ...process.env, LOOM_BASE_URL: "https://<loom>" },
  },
})) {
  if (message.type === "system" && message.subtype === "init") {
    const loaded = message.plugins.some((p) => p.name === "clickhouse-loom");
    const down = message.mcp_servers.filter(
      (s) => s.status === "failed" || s.status === "needs-auth",
    );
    if (!loaded || down.length > 0) {
      throw new Error(`Loom did not load: ${JSON.stringify(down)}`);
    }
  }
}
```

| Setting                               | Why                                                                                                                                                                                                                               |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| The plugin's path                     | Absolute. The SDK does not expand `~` and skips a path that does not exist, so the check on `plugins` above is what catches a wrong one.                                                                                          |
| `mcp__plugin_clickhouse-loom_loom__*` | The plugin's server is `plugin:clickhouse-loom:loom`, so its tools are `mcp__plugin_clickhouse-loom_loom__<tool>`. Without the rule the agent sees the tools and cannot call them.                                                |
| The Skill tool                        | `Skill` in `--allowedTools`; in the SDK the `skills` option allows the skills it names. A harness that restricts the session's tool list keeps `Skill` and `ToolSearch` in it.                                                    |
| The `project` setting source          | Loads the project's `CLAUDE.md`, the home of [the instruction block](../features/integrations/claude-code.md#the-instruction-block). An empty list drops it; leaving the option out also loads the user's and the local settings. |
| No `--bare`                           | A bare session runs no hook, a plugin's included ([bare mode](#bare-mode)).                                                                                                                                                       |
| No `--strict-mcp-config`              | It drops the plugin's MCP entry (`strict_mcp_config` and `strictMcpConfig` in the SDKs); the hooks still run. A harness that needs it mounts [the MCP entry](#the-mcp-entry-alone) beside the plugin, as `mcp__loom__*`.          |
| `--output-format stream-json`         | The first message is the session's `system/init`. `claude -p` needs `--verbose` with it.                                                                                                                                          |

> **Warning:** gate on the load. The `system/init` message lists `plugins`, `plugin_errors`
> and `mcp_servers[]` with a `status` each. Trust the run only when `clickhouse-loom`
> is among the plugins and
> `plugin:clickhouse-loom:loom` is `connected`, or `pending` while it still connects;
> with `failed` or `needs-auth` the model ran without memory.

**The token and the server.** The plugin takes its MCP endpoint from `server_url` and
derives the hooks' server from it. The default appends
`/mcp?toolset=coding&schema_profile=plugin` to `LOOM_BASE_URL`, or to
`http://localhost:7777` if that variable is unset. Export `LOOM_BASE_URL` in every run
or set `server_url` (below); `loom init` saves credentials but does not set this
endpoint. The hooks read the token from `LOOM_API_KEY`, then `~/.loom/config.json`, then
`~/.loom/token`; the header helper, which authenticates the tools, reads only the two
files. So the token comes from `loom init` (section 1), run as the user the session runs
as, which writes both files, or from `LOOM_API_KEY`: the session's first hook then saves
the token and the URL to `~/.loom/config.json`, with mode 0600, for the header helper. A
saved token is never replaced, so a runner that keeps its home directory between bots
keeps sending the first bot's token from the tools ([the MCP entry and its header
helper](../features/integrations/claude-code.md#the-mcp-entry-and-its-header-helper)).
To give each bot its own token on such a runner, set `LOOM_CONFIG_FILE` in the job's
environment to a file that holds it (`{"token": "<token>", "url": "https://<loom>"}`,
mode 0600): the hooks and the header helper read that file in place of
`~/.loom/config.json`. Or pass `--strict-mcp-config` and mount
[the MCP entry](#the-mcp-entry-alone) beside the plugin, as `mcp__loom__*`: its
`Authorization` header carries the job's token, and the hooks read `LOOM_API_KEY`.

**The plugin's options.** A path-loaded plugin has no install dialog. To override a
default, pass `pluginConfigs` under the plugin's ID, `clickhouse-loom@inline`, in `--settings`
(`settings` in the SDKs). For a [code-only
session](../features/integrations/claude-code.md#modes), set `server_url` to the
complete endpoint with `schema_profile=plugin` and `mode=code`:

```json
{
  "pluginConfigs": {
    "clickhouse-loom@inline": {
      "options": {
        "server_url": "https://<loom>/mcp?toolset=coding&schema_profile=plugin&mode=code"
      }
    }
  }
}
```

Both the hooks and the MCP listing follow the mode in the endpoint. Omit `mode` to use
both planes. The Claude Code plugin does not use `LOOM_MODE`; a session whose
`LOOM_MODE` names another mode is told so in its primer.

**Stop gates.** Two of the plugin's Stop hooks can hold the end of a session once: the
validate gate, on findings about the memory keys the session wrote; and the
namespace-health line. A held stop is one more model turn. A harness that caps the
session's turns sets `LOOM_VALIDATE_GATE=off` and `LOOM_NAMESPACE_HEALTH=off` in the
session's environment. The test gate holds no stop unless the install turns it on
(`stop_test_gate`, or `LOOM_TEST_GATE=stop`): then it holds a session that changed code
and ran no test since. Mode `memory` runs no test gate, and mode `code` runs no gate at
a Stop without it
([what the hooks do](../features/integrations/claude-code.md#what-the-hooks-do)).

**The session's end.** The plugin's SessionEnd hook hands the session's close (the run's
close, the last turns, session memory, the brief) to a detached process and returns, so
the client does not wait for it and cannot cancel it. A harness that removes the machine
or container the moment the client exits ends that process too. Set
`LOOM_SESSION_END_WAIT=true` in such a session's environment: the hook then sends the
close itself and returns when the run's close is answered, inside the 1.5 s the client
gives the event (`CLAUDE_CODE_SESSIONEND_HOOKS_TIMEOUT_MS` raises that for a slow
server). Session memory and the brief leave through flushers that run beside it, and
the last turns through one started just before the hook returns; to keep those too,
wait until the session's `$TMPDIR` holds no `loom-flush-*.json` file before tearing the
host down.

#### The MCP entry alone

Mount Loom as an MCP server from a file and allow only its tools. A headless run has no
interactive OAuth, so the bearer rides the header:

```bash
cat > loom.mcp.json <<EOF
{"mcpServers": {"loom": {"type": "http",
  "url": "https://<loom>/mcp?toolset=coding",
  "headers": {"Authorization": "Bearer $LOOM_API_KEY"}}}}
EOF
claude -p --mcp-config loom.mcp.json --strict-mcp-config \
  --allowedTools "mcp__loom__*" \
  --output-format stream-json --verbose \
  "Triage the failures in the last nightly run; record each root cause you find."
```

| Flag                            | Why                                                                                                  |
| ------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `--strict-mcp-config`           | Keeps the bot on the servers the file names, not the user's config.                                  |
| `--allowedTools "mcp__loom__*"` | Pre-approves every Loom tool, so no permission prompt blocks the run.                                |
| `--output-format stream-json`   | The first message is the session's `system/init` (see below). `claude -p` needs `--verbose` with it. |

In the SDKs the same entry is the `loom` key of `mcp_servers` (Python) or `mcpServers`
(TypeScript), with `mcp__loom__*` in `allowed_tools` or `allowedTools`.

> **Warning:** gate on the connection. The `system/init` message lists `mcp_servers[]` with a
> `status` each. Trust the run only when `loom` is `connected`, or `pending` while it still
> connects; otherwise the model ran without memory
> ([a check for a CI job](#check-that-loom-connected)).

Pick the tool listing with `?toolset=`; the toolsets are listed in
[MCP toolsets](../reference/mcp.md#toolsets).

This route has no hooks and no skills. What makes the agent call the tools is the
[agent instructions](../features/integrations/agent-instructions.md) block in the
project's `CLAUDE.md`, read while the `project` setting source is on.

If the Loom plugin is installed for the user running `claude -p`, its hooks run too
([Claude Code plugin](../features/integrations/claude-code.md)). Its mentor hints follow only
the plugin's own server's tools (`mcp__plugin_clickhouse-loom_loom__*`), not a `loom` entry from
`--mcp-config`.

#### Bare mode

`claude --bare` skips the user's hooks, plugins, skills, MCP servers and `CLAUDE.md`. A
plugin passed with `--plugin-dir` still loads, but its hooks do not run, its MCP entry
does not connect and the session is not told which skills exist. What is left is what
flags carry: the MCP entry, and the instruction block appended to the system prompt.

```bash
claude --bare -p "Triage the failures in the last nightly run." \
  --mcp-config loom.mcp.json --strict-mcp-config \
  --append-system-prompt-file loom-instructions.md \
  --allowedTools "mcp__loom__*" \
  --output-format stream-json --verbose
```

`loom-instructions.md` holds the
[agent instructions](../features/integrations/agent-instructions.md#the-block) block with
its namespaces filled in. Bare mode reads no stored login, so the model's own API key
comes from the environment. An SDK session with an empty setting-sources list loses
`CLAUDE.md` the same way: pass the block as the `append` of the `claude_code` system
prompt preset. Nothing captures a bare session, so the bot writes what should outlive it
(section 4), and the [grep shim](../features/integrations/grep-shim.md) stands in for the
code shunt.

### Read-only and token-budgeted runners

For a job that reads and never saves, such as a pull request reviewer, mount one entry on
`?toolset=context` and add the read-only block. Save the entry as `loom.mcp.json`:

```json
{
  "mcpServers": {
    "loom": {
      "type": "http",
      "url": "https://<loom>/mcp?toolset=context",
      "headers": {
        "Authorization": "Bearer ${LOOM_API_KEY}",
        "X-Loom-Code-Scope": "<org>/<code-namespace>",
        "X-Loom-Prompt-Id": "<ci-job-id>"
      }
    }
  }
}
```

- **`Authorization`.** The client reads `${LOOM_API_KEY}` from its environment, so the file
  holds no secret. A token with `viewer` on the team's and the code namespace is enough.
- **`X-Loom-Code-Scope`** names the repository of a code call that names no namespace, and
  adds that repository's documents and decisions to `loom_search`.
- **`X-Loom-Prompt-Id`** labels every call of the job with an id you choose, or a variable
  such as `${GITHUB_RUN_ID}`: up to 128 letters, digits, `_`, `.`, `:` and `-`. It grants
  nothing.

From a clone of the Loom repository, write
[the read-only block](../features/integrations/agent-instructions.md#the-read-only-block) to
a file:

````bash
awk '/^## Loom: read-only memory and code index$/{f=1} f&&/^```$/{exit} f' \
  docs/features/integrations/agent-instructions.md > loom-instructions.md
````

Replace its `<code-namespace>` and `<team-namespace>` with the `namespace` and
`primary_namespace` of the repository's row in
[`code.repos`](../features/integrations/agent-instructions.md#the-block). For a repository
with no readable row, `<team-namespace>` is the namespace that holds the team's memories;
leave out `extra_namespaces` and the line on code.

Then run the job in [bare mode](#bare-mode) and keep its output for the two checks below:

```bash
claude --bare -p "Review this change against what the team decided." \
  --mcp-config loom.mcp.json --strict-mcp-config \
  --append-system-prompt-file loom-instructions.md \
  --allowedTools "mcp__loom__*" \
  --output-format stream-json --verbose > run.jsonl
```

The listing has four tools: `loom_search`, `loom_fetch`, `loom_query` and `loom_op`. Code
ops and the other reads go through `loom_op`; `loom_search` has no code part. A write
answers `UNKNOWN_OP` and changes nothing
([what the bot reads on a `context` connection](#what-the-bot-reads-on-a-context-connection)).
The connection makes no startup recall, so the block asks for `context.pack` first.

**Another listing.** Mount `?toolset=coding` for a bot that writes or mostly navigates code,
and `?toolset=core+context` for one that writes and also reads documents. `coding+context`
is larger than `coding`; the [footprint table](../reference/mcp.md#tool-schema-footprint) has
each listing's size. A bot that writes takes
[the full block](../features/integrations/agent-instructions.md#the-block) instead.

#### Check that Loom connected

This check fails the job when the model ran without Loom:

```bash
jq -se '[.[] | select(.type=="system" and .subtype=="init") | .mcp_servers[]?
    | select(.name=="loom") | .status]
  | length > 0 and all(. == "connected" or . == "pending")' run.jsonl > /dev/null \
  || { echo "Loom did not connect"; exit 1; }
```

`pending` means that the client was still connecting when the run started, for example
because it had the tool list cached; the next check shows whether the calls then worked. An
entry the client skipped as invalid is absent from `mcp_servers` and named in the same
message's `mcp_server_errors`.

#### Check that Loom answered

A small change can need nothing from Loom, so this check warns and never fails the job. The
`::warning::` prefix is GitHub Actions' form of a warning:

```bash
jq -rs '
  def answer: .content | if type=="array" then map(.text? // "") | join("") else . end
    | (fromjson? | objects) // {};
  def searched: any(has("results", "rows", "matches", "edges", "definitions"); .);
  def items: (.["results", "rows", "op_results", "matches", "edges", "definitions",
    "candidates", "files", "presence"], .candidate_sites.groups?)[]?;
  def sections: [.rendered // "" | scan("<([a-z_]+)>\n")[]] - ["mentor", "namespace_health"];
  def nothing:
    if .abstain==true then sections - ["memories", "decisions"] == []
    elif .total==0 or .section_count==0 then (.rendered // "")==""
    elif .rendered // "" | test("<(mentor|namespace_health)>\n") then sections == []
    else [., .[] | objects | select(searched)]
      | length > 0 and all(.abstain==true or [items]==[]) end;
  [.[] | select(.type=="assistant") | .message.content[]?
    | select(.type=="tool_use" and (.name | startswith("mcp__loom__"))) | .id] as $calls
  | [.[] | select(.type=="user") | .message.content[]?
    | select(.type=="tool_result" and (.tool_use_id | IN($calls[])))] as $answers
  | ($answers | map(select(.is_error==true)) | length) as $failed
  | ($answers | map(select(.is_error!=true and (answer | nothing))) | length) as $empty
  | "\($calls | length) \($failed) \($empty)"' run.jsonl |
while read -r calls failed empty; do
  if [ "$calls" -eq $((failed + empty)) ]; then
    echo "::warning::Loom connected but gave nothing: $calls calls, $failed failed, $empty found nothing"
  fi
done
```

A run with no call warns too. An answer found nothing when it abstains or holds no item; a
`loom_search` found nothing when that is true of every section. A call site that may call
the function (`candidate_sites`) is an item. The `abstain` of a `context.pack` covers only
its memories and decisions, so a pack that also holds the profile, pinned rows or a
procedure found something. Its `mentor` and `namespace_health` sections are the server's
advice on using Loom and never count as found. The plugin's tools are named
`mcp__plugin_clickhouse-loom_loom__<tool>`, so change the prefix for a run that loads the
plugin.

In the output of `codex exec --json`, Loom's calls are the lines that
`select(.type=="item.completed" and .item.type=="mcp_tool_call" and .item.server=="loom")`
keeps, and `.item.status` says whether each one failed.

For what one job cost Loom, call `cost.summary` with `group_by: ["prompt_id"]`, the job's
day as `from_date` and `to_date`, and no `namespace`: the job is the row whose `prompt_id`
is `<ci-job-id>`
([spend by turn](../features/observability/cost-and-usage.md#spend-by-turn-run-and-session)).

### Codex `codex exec`

```bash
export LOOM_API_KEY="$(cat token.txt)"
codex exec --json \
  -c 'mcp_servers.loom.url="https://<loom>/mcp?toolset=coding"' \
  -c 'mcp_servers.loom.bearer_token_env_var="LOOM_API_KEY"' \
  "Summarise what we decided about retries; record any decision that is missing."
```

Codex reads the bearer from the variable the entry names, in the environment `codex`
starts from. Codex cuts a long `loom_code_read`, `loom_code_rename_plan` or `loom_op`
reply to its default output limit unless the run also passes
`-c 'mcp_servers.loom.tools.<tool>.output_token_limit=25000'` for each of them. With the
Codex plugin installed its hooks run here too
([Codex plugin](../features/integrations/codex.md)).

### Kiro CLI

`kiro-cli chat --no-interactive` is Kiro's headless mode. Loom reaches it through three
files in the project, or their user-level copies under `~/.kiro/`: the MCP entry, a
steering file and the skills. Loom ships no hooks for Kiro, so nothing captures the
session, primes it or redirects a grep; the steering file's two calls stand in for the
primer, and section 4 covers what the bot writes.

1. **The MCP entry**, in `.kiro/settings/mcp.json`:

   ```json
   {
     "mcpServers": {
       "loom": {
         "url": "https://<loom>/mcp?toolset=coding",
         "headers": { "Authorization": "Bearer ${LOOM_API_KEY}" }
       }
     }
   }
   ```

   Kiro CLI expands `${LOOM_API_KEY}` from the environment it starts in.
   `loom install --client kiro --toolset coding` writes the entry, with the token itself,
   to the user-level `~/.kiro/settings/mcp.json`
   ([MCP clients](../features/integrations/mcp-clients.md#what-it-writes-per-client)).

2. **The steering file**, `.kiro/steering/loom.md`: the
   [agent instructions](../features/integrations/agent-instructions.md#where-each-client-reads-it)
   block. Kiro includes a steering file in every interaction unless its front matter says
   otherwise.

3. **The skills**, copied from a clone of the Loom repository:

   ```bash
   mkdir -p .kiro/skills
   cp -R /srv/loom/skills/loom /srv/loom/skills/loom-code .kiro/skills/
   ```

   `skills/loom` and `skills/loom-code` fit Kiro's skill rules: each name matches its
   folder, each description is under 1,024 characters, and the front matter holds only
   `name`, `description`, `license` and `metadata`. The skills under
   `integrations/claude-code-plugin/skills/` are written for a session that has the
   plugin's hooks; leave them out.

Then run the bot:

```bash
export LOOM_API_KEY="$(cat token.txt)"
kiro-cli chat --v3 --no-interactive --require-mcp-startup --trust-tools=@loom \
  "Summarise what we decided about retries; record any decision that is missing."
```

| Flag                    | Why                                                                                                                                          |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `--v3`                  | Names the agent harness, so the run does not depend on the headless default.                                                                 |
| `--require-mcp-startup` | Waits for the MCP servers and exits with code 3 when one does not start. Without it Kiro logs the problem and the model runs without memory. |
| `--trust-tools=@loom`   | Pre-approves the `loom` server's tools (Kiro CLI 3.3.0 or newer); a headless run denies a tool call that needs approval.                     |

A custom agent (`--agent <name>`) loads none of the three on its own. Its configuration
needs `"includeMcpJson": true`, and `file://.kiro/steering/**/*.md` and
`skill://.kiro/skills/*/SKILL.md` in `resources`.

A client that drives Kiro over the Agent Client Protocol (`kiro-cli acp`) sends Loom's
server in `mcpServers` on `session/new`, and again on `session/load`: the session does not
keep the servers a client supplies.

This recipe follows Kiro's documentation. What was run against a client is in the Checked
column of
[other editors and agents](../features/integrations/mcp-clients.md#other-editors-and-agents).

### The SDK, in the bot's own process

For a bot that is code rather than a coding agent, skip MCP and call the operations:

```python
from loom import Agent

async with Agent(org="acme", namespace="agent-nightly-triage", agent="nightly-triage") as a:
    # From a CI webhook payload, never read through Loom: its label is empty.
    await a.memory.set(
        "flaky/ingest_retry_test",
        "Times out against the storage mock.",
        tags=["failure", "ingest"],
        labels=[],
        wait_for_verdict=True,  # answers once a search finds the memory
    )
    hits = await a.memory.search("flaky tests in the ingest suite", top_k=5)
    ans = await a.memory.ask("which suites flaked this week?")
```

The store comes before the search, so the run has read nothing when it declares the empty
label.

`Agent` reads the server from `base_url=` or `LOOM_BASE_URL`, and the token from
`api_key=`, `LOOM_API_KEY`, then `~/.loom/token`. `audience=` or `LOOM_AUDIENCE` names who
will read the answers; a bot registered with `--require-audience` must send it
([clients that carry the audience](audience-scoped-retrieval.md#clients-that-carry-the-audience)).
Other entry points:

- `agent.tools()` hands a model Loom's verbs (`loom_remember`, `loom_recall`, `loom_ask`,
  `loom_offload`, `loom_read_parked`, `loom_note`) as tool definitions with one
  `execute()`.
- `agent.session(id)` is the unit an agent framework holds: resume, append, flush, close.
- A bot that answers a conversation names who will read the reply: `agent.with_audience(...)`
  around the reads, after `agent.audience.check_members(...)` and `choose_audience(...)`
  ([choosing an audience](audience-scoped-retrieval.md#choosing-an-audience)).
- A LangGraph graph passes `LoomStore` (`loom.integrations.langgraph`) to
  `compile(store=...)`; a Strands agent uses `LoomMemoryStore` (`loom.integrations.strands`).
- [`examples/claude_agent_loop.py`](../../examples/claude_agent_loop.py) is a minimal loop
  with the Anthropic SDK (needs `ANTHROPIC_API_KEY`).

See the [Python SDK reference](../reference/python-sdk.md) and
[framework integrations](../features/integrations/frameworks.md).

### Reading as the person who asks

A chat bot that answers people in a shared channel reads as the person who asked, once
that person has approved it, rather than with its own reach. The bot is registered with
`delegation` on and a key (`LOOM_CLIENT_ID`, `LOOM_CLIENT_KEY_*`;
[tokens and grants](tokens-and-grants.md#letting-a-bot-read-as-a-person)), and
`LOOM_DELEGATION_RETURN_URL` names one of its registered redirect URIs. Each turn makes one
call for a token, and resends once if the request is refused:

```python
from loom import Agent, AuthInvalid, DelegationRequired


async def answer(agent: Agent, person: str, question: str) -> str:
    try:
        tok = await agent.delegation.token_for(person)
        try:
            return await ask_as(tok.access_token, question)
        except AuthInvalid:  # revoked or replaced since it was handed out
            tok = await agent.delegation.token_for(person, refused=tok.access_token)
            return await ask_as(tok.access_token, question)
    except DelegationRequired as e:
        await send_privately(person, f"Approve me to answer as you: {e.consent_link}")
        return "I sent you a private message to approve me first."
```

`ask_as` sends the request with the token as its bearer, and `send_privately` is the
chat's direct message. A second refusal, or a `DelegationRequired`, goes back to the
person: show `consent_link` to that person alone, never in the channel, since it names
them. Their approval sends the return URL a `code`,
which the bot redeems once: `await agent.delegation.redeem(code, person=person)`.

Pass `person` as the address the person signs in with. When an org admin gave the bot a
group consent ([group consent](tokens-and-grants.md#group-consent-by-an-org-admin)),
`token_for` serves a member of the group with no approval: with no refresh grant for the
person and no `audience` asked, it exchanges a person assertion signed by the bot's key,
and keeps no grant. The same `DelegationRequired` comes back for anyone the group consent
does not cover, a member who opted out included, and for a person whose own consent binds
audiences; their approval then gives a consent of their own, which `token_for` uses first
from then on. Once they revoke a consent bound to audiences, the group path still raises
`DelegationRequired` for them until about 21 minutes after its approval. A group consent
binds no audience, so `token_for(person, audience=...)` never exchanges a person
assertion: with no grant it raises `DelegationRequired` with a link that asks for that
audience. A login handle that is no address is never exchanged this way.

The bot keeps a refresh grant and a PKCE verifier per person. By default they live in the
process's memory, and the SDK logs a warning: a restart, or another replica, asks every
person again. A bot on several replicas sets its own store once at start, an object with
`get`, `put` and `drop` over its secret store:

```python
from loom import DelegationClient

agent.delegation = DelegationClient(agent, store=vault_store, return_url=RETURN_URL)
```

When a token carries a `renewal_link`, the consent ends within
`auth_delegation_renew_notice_days`. Show the link to the person alone the next time they
talk to the bot, at most once a day; their approval extends the same consent, and the next
`token_for` keeps the grant it answers. A person lists and revokes the bots that read as
them under **Settings → Connected accounts → Bots that read as you**.

### A namespace's skills in the job's skills folder

A runtime that reads a skills folder and loads none of Loom's context gets a namespace's
published [skill](../features/skills.md) as files. Pull it in the job's setup step, before
the agent starts:

```bash
pip install clickhouse-loom
export LOOM_BASE_URL=https://<loom> LOOM_API_KEY="$(cat token.txt)"
mkdir -p "$SKILLS_DIR"
python -m loom skill pull team/deploy-notes --to "$SKILLS_DIR"
```

`$SKILLS_DIR` is the folder the runtime reads skills from. The command writes
`$SKILLS_DIR/deploy-notes/` with the published revision's files and a lock file that names
the revision. It exits non-zero when it wrote nothing, so the step fails the job. The
token needs `viewer` on the skill's namespace.

On a runner that keeps the folder between runs, the pull replaces the copy an earlier run
wrote, and `python -m loom skill status "$SKILLS_DIR"` exits 1 when a copy is behind the
published revision, was edited or is no longer served.

A runtime that loads Loom's context is offered the skill there. Pull it only for a runtime
that does not:
[use one route per client](../features/skills.md#pull-a-skill-to-a-folder).

### What the bot reads on a `context` connection

The entry, the instruction block and the checks for such a bot are in
[read-only and token-budgeted runners](#read-only-and-token-budgeted-runners).

On `?toolset=context`, as over HTTP, a search with no `namespaces` reads the namespaces
the bot's roles name, up to the
[fan-out limits](../features/unified-search.md#which-namespaces-it-reads) its coverage
reports. A bot registered `--acting-for strict` that acts for a person, or
that holds a person's delegation token, reads only the namespaces both its roles and the
person's live grants reach; a search names and counts nothing of the others. With
`namespaces`, the search reads those alone, and counts a name it cannot read in
`namespaces_unread_count` as it counts a name that does not exist. The catalogue's
[usage order](../features/unified-search.md#catalogue-cards) counts the cards the bot read
for one person only on the bot's searches for that person.

The connection runs no write and no `assistant.ask` for any token, so a synced document
that tells the bot to delete a memory or revoke a grant gets the read-only refusal
(`UNKNOWN_OP`, naming `?toolset=core+context`) and nothing changes
([the `context` toolset](../reference/mcp.md#the-context-toolset)).

## 4. Decide what the bot writes

The plugins capture a coding session on their own. A bot outside them decides what to write.
In short: record decisions and failures, not transcripts; recall once before a task, not once
per step; hand a finished run's transcript to `memory.set_from_messages`; and report what the
run used with `run.complete(memories_used=[...])`.
[Agent integration](agent-integration.md#3-decide-what-to-write) covers each choice.

### Reads that label writes

Loom records which namespaces each run of a bot that can write reads, before the read's
reply leaves ([run reads](../features/runs.md#run-reads-and-parent-runs)), and labels the
bot's writes from them. For a bot:

- Every credential that is not a person's follows the bot rules: a registered bot's own
  token and the delegation tokens it holds for people, an agent's token from agent
  sign-up, a service account's token, a token `loom mint-token` mints without
  `--user-token`, a workload's token, and a trusted caller acting for a person. A person's
  sign-in, a personal agent token and a public client follow the person rules
  ([writer rules](../architecture/labels.md#writer-rules)).
- A read-only bot records nothing. A read-only bot whose reads another bot writes up is
  registered with `loom bot create --read-only --companion-writer <writer>`: its reads are
  then recorded, and the writer may continue its runs (`run.begin` with `parent_run`) or
  cite them with `derived_from_run`
  ([the migration guide's labels step](migrate-agent-framework.md#12-write-under-labels)).
- `--declares-derivation` registers a bot that declares what each of its writes derives
  from: its writes may send `derived_from_complete: true` with `derived_from` or `labels`,
  and are then labelled from those alone. Any other writer that sends it is refused 422
  `declares_derivation_required`.
- A mirrored document a bot reads is recorded under its runs and under the bot itself for
  `labels_token_run_window_s` (8 hours by default), whatever run, person or audience it
  read for ([per-item reads](../architecture/labels.md#per-item-reads-and-attribution)).
  `--isolates-contexts` registers a bot whose host keeps the people and audiences it reads
  for apart: outside its runs, a write is then attributed only to what the bot read for the
  same delegating person and audience. Its cost, which `loom bot create` prints: writes
  are attributed only within the delegating person and audience that read, so declare it
  only for a bot whose host keeps those contexts apart.
- A write labels from the run the request names (`X-Loom-Run-Id`, or the MCP session's
  run) and the runs it continues. When those recorded no read, or the write names no run,
  it labels from what the bot's token read for the same person and audience; when they
  recorded reads, what only the token read is left out and named in the audit row
  (`token_run_excluded`).
- A read for one person (`audience: "user:<person>"`) makes what the bot writes from it
  that person's: the row is stored with the person as its `user_id` and served to the
  person, and to the bot reading for that person alone. A companion writer that cites
  such a run in `derived_from_run` carries the person's plain entry, `user:<person>`: its
  row is served to the person alone. A working-memory write names the person's login
  handle, spelled as the directory stores it, as its `user_id` itself, since a block is
  read by its exact identity; any other `user_id`, the handle in another case included, is
  refused 422 `person_entry_user`, whose message names the handle. Do not mix two
  people's reads in one run: such a write is refused 422 `label_too_wide` with
  `cause: persons`.
- A namespace whose `working_for` names the bot and that has a default label is read as the
  namespaces its default label names, so a bot's scratch namespace adds nothing of its own
  to a label.
- In a run for a person, under the person's delegation or acting for them strictly, the bot
  reads and writes that working namespace at its own role (at most writer) though the
  person holds no grant there. Its rows are still served only when the person and the
  audience read every namespace of its default label; otherwise the namespace answers as
  missing ([labels](../architecture/labels.md#a-bots-runs-for-people)). Register the bot
  with a role on each label namespace too, and on the working namespace itself. Under a
  delegation the person must also approve every namespace of the default label in the
  consent; the working namespace itself needs no approval.
- While the record cannot be stored, a bot that can write gets 503 `BACKEND_UNAVAILABLE`
  with reason `run_label_unavailable` on each read, and nothing the read found. Retry after
  `Retry-After`; `loom doctor` names the cause. A call that writes is refused only before
  it writes; once it has written, its run is marked incomplete and its reply is served.
- An answer that holds more items than Loom reads to record its namespaces is refused 422
  `SCOPE_TOO_LARGE` with reason `answer_too_large`, on every resend: ask for fewer items,
  with a lower limit or a narrower scope.

### Declaring what a write came from

A bot's write carries what its run read. A bot write whose run read nothing declares what
it came from, and so does one whose content came from elsewhere. One that declares nothing
after reading nothing is refused 422 `derivation_required` and stores nothing, on every op
that labels what it stores, stable or not; a bulk entry is refused on its own result. A
stored write answers `label_checked: true`.

- `labels: []` for content from outside Loom: a web page, a ticket, a build log.
- `labels: ["<namespace>", ...]` for content from namespaces the run did not record.
- `derived_from_run: "<run id>"` for a write built from another run's reads, such as a
  read-only companion bot's. A run of that bot is refused 422 `derivation_unknown` when
  neither it nor a run it continues recorded a read.
- `derived_from: ["memory:<namespace>/<key>", "knowledge:<namespace>/<source_uri>", ...]`
  for the memories and documents a memory write was built from (`knowledge.upsert` takes
  its source documents in its own `derived_from`).

The Python SDK's `agent.memory.set`, `agent.memory.pin` and `agent.knowledge.upsert` take
`labels` and `derived_from_run`; every field is on `agent.client`. The SDKs' `loom_remember`
and `loom_note` model tools take `labels`.

A write whose label names a namespace is stored apart from the target's other rows and
served only to a reader of every namespace it names; its answer lists them in
`input_namespaces`. While a replica of a build without migration 373 serves, such a write
answers 503 `OVERLOADED` with reason `rollout_incomplete` and stores nothing: retry after
`retry_after_s`. A replica of a build that runs migration 373 but computes no label, as
the previous release does during an upgrade, stores the write unlabelled in the target and
names the label fields in `ignored_args`. A bot whose derived writes must never be stored
unlabelled builds its client with `require_write_labels` (`requireWriteLabels` in
TypeScript, `RequireWriteLabels` in Go): until `ops.capabilities` reads `write_labels:
enforced`, which it does once every live replica runs migration 408 and so labels each of
these writes, the client refuses `memory.set`, `memory.pin`, `knowledge.upsert`, the
working-memory writes and the [bulk writes](#bulk-writes) with its not-applied error, naming `write_labels` with nothing
stored, and sends nothing. The client keeps `enforced` for its life and reads `pending`
again after 30 s. During an upgrade from a release at migrations 394 to 405, a replica of
that release answers `enforced` but stores a working-memory block unlabelled: finish the
upgrade before relying on the option for working-memory writes, or send a label field
(`labels: []` for content from outside Loom), which such a replica names in
`ignored_args`, so the client raises its not-applied error with the block stored. A
replica of a release whose bulk writes compute no label answers `enforced` too and
stores their entries unlabelled: during an upgrade from it, send a label field on each
entry, so the client raises its not-applied error with the entries stored. The option
guards only those ops, the writes that compute a label: every other write of content,
such as `knowledge.add`, `memory.update` and `memory.update_by_id`, is stored unlabelled
whatever the option, so a bot writes derived
content through them. [Run reads](../features/runs.md#labelling-a-write-from-its-run) has
the full rules, and [labels](../architecture/labels.md#storing-a-labelled-write) how the
row is stored.

### Bulk writes

`memory.bulk_set`, `memory.import` and `knowledge.bulk_add` take the same fields on each
entry, and label each entry on its own: an entry whose label is refused answers that
refusal on its own result, and the other entries are stored. Each result carries
`label_checked` and `input_namespaces`, and each op answers in `labels_applied` how many
entries sent `labels` and had their label computed from them; a server a release behind
answers none, and the SDKs then raise `NotAppliedError` for a call whose entries sent any
label field. An entry whose label names a namespace is stored as a single write, four
keys at once, so a call of `memory.bulk_set` or `knowledge.bulk_add` writes the first 200
of them and refuses each one past them `labelled_entries_over_limit` on its own result:
send those again in another call.

What a bot declares is reviewed by a person. A labelled row waits in the Review queue's
**Labelled outputs** tab for a holder of each namespace's declassify role, who
declassifies it after a dry run (`governance.declassify`, or `loom compliance declassify`).
A write declared complete with `derived_from_complete: true` is listed to the target's
admins under **Declared complete**, and a `labels: []` write under **External content**,
by writer and day; with `declassify_review` set on the target, each run's Declared
complete writes wait there until someone marks them reviewed. A bot's token can call
neither operation: a declassify role is a person's.

### Ingest writes and derived sources

A source worker's upload (`knowledge.source.worker.put`) is an ingest write: it stores
what the upstream holds, so it declares `labels: []` for itself while neither its run nor
its token recorded a read, and is stored unlabelled with the declaration `implicit`,
which its audit row records. Once the worker's run or token read a namespace, that read
labels the upload, and an upload whose label names a namespace is refused (422
`label_too_wide` with `cause: source_copy`, or `derived_from_mirror` on a mirrored
source): a copy is stored in the source's namespace, never apart. An upload is labelled
only where its copy is about to be written: one answered `unchanged` or `over_cap` reads
no run record, and one whose write is then refused (`over_budget`, a required suite)
counts no declaration. A table or push source assigned with `derived` (a flag on its
card, set by `knowledge.source.worker_assign` or `--derived true` in the CLI) carries
content built from Loom reads: each of its uploads sends `labels` (`[]` for one from
outside Loom) or `derived_from_run`, and one that sends neither is refused 422
`derivation_required` with `cause: derived_source`, while the turn goes on.

## 5. Read mirrored documents

A mirrored source's copies are read by the people each copy's access list names. A bot
reads as nobody by default, so it sees only the copies shared with anyone. Two ways let it
read more:

- **As a person who consented.** A bot registered with `--delegation consented` reads as
  each person who approves it, or each member of a group an org admin consented for,
  exactly what that person may read
  ([bots that read as a person](../architecture/delegation.md)). Use this for a bot that
  works for one person at a time; the mapping below refuses a person's email.
- **As a service user or a group, through a mapping.** For a bot that serves a team, an
  operator declares an identity label on the bot and a namespace admin maps it on a
  source:

  ```bash
  # The operator, once: a replace names every flag the bot keeps and ends its tokens.
  loom bot create --name triage-bot --org acme --namespace-role support=viewer \
    --public-key bot.pub --reads-as support-desk --replace

  # A namespace admin of `support`, on their own sign-in. The dry run writes nothing:
  loom call knowledge.source.update org=acme namespace=support name=drive dry_run:=true \
    reads_as:='{"support-desk": ["group:support-team@example.com", "user:desk@example.com"]}'
  # The same mapping again, with the dry run's hash, stores it:
  loom call knowledge.source.update org=acme namespace=support name=drive \
    reads_as:='{"support-desk": ["group:support-team@example.com", "user:desk@example.com"]}' \
    preview_sha256=<preview_sha256 of the dry run>
  ```

  The dry run answers, in `reads_as_preview`, each label's targets with how many of the
  source's copies each one's list names, and the `preview_sha256` that confirms the
  mapping. A group's copies admit the bot only while the source's last read of the group
  is recent and found it (below); the dry run counts them either way. A mapping that adds
  a target needs that hash: without one the call answers 409 `preview_required`, and with
  a hash of another mapping, or of a source added again since, 409 `preview_changed`, so
  run the dry run again. A mapping that only removes targets needs no dry run. A target
  the source already maps counts no copy when it admits nothing: it is marked
  `refused: reads_as_person` when it has since become a person, and `refused: unchecked`
  when Loom could not look it up, until a lookup answers. When the namespace's mirror
  holds more copies than one dry run counts, each count is `null` and the hash still
  confirms the mapping. Map a service user, a shared mailbox or a group: a `user:` target
  the mapping adds that is a person's account email, login handle or verified alias is
  refused with 422 `reads_as_person`.

  The answer names, in `labels_without_bot`, each label no active bot of the org
  declares, so a typo shows at once; the mapping is stored either way. Send `reads_as`
  alone, with its `dry_run` or `preview_sha256`, and `{}` to clear it.
  `knowledge.source.inspect` shows the mapping to the namespace's admins, and lists the
  targets that admit nothing: in `reads_as_person` a target that has become a person
  since it was mapped, and in `reads_as_unchecked` one Loom could not look up.

  The operator sees what a bot's labels read as before saving it:
  `loom bot create --name triage-bot --org acme --reads-as support-desk --dry-run` prints
  each source that maps the label, its targets and the copies each one's list names, and
  saves nothing. It counts each mirror's copies in one read, with the same limit, and at
  most 8 mirrors: past either, each target of that mirror's sources prints `not counted`.
  Users → Bots in the dashboard counts the same for a platform admin who asks.

The bot's own token then reads a copy of that source whose list names a mapped email or
a mapped group, within the bot's roles: a namespace it holds no role on is never read. A
mapped group admits while the source's last read of the group is within
`LOOM_KNOWLEDGE_SOURCE_ACL_STALE_SECONDS`, whoever its members are; a group removed
upstream admits nothing once the source reads it again. A source assigned to a worker
subject reads no group, so map its service users. Each source maps on its own: a mapping
on one source reads nothing of another. The bot's agents, its delegation tokens and a
bot acting for a person read through no mapping
([who may read](../architecture/document-sources.md#who-may-read)).

The assistant's answer to a question the bot asks on its own token (`assistant.ask`)
reads the same copies when two things hold:

- The ask sends `X-Loom-Session-Protection: v1`
  ([the session rule](../architecture/document-sources.md#the-session-rule)), as a
  Python client built with `declare_session_protection=True` does
  ([session protection](../reference/python-sdk.md#session-protection)). Without it the
  answer cites no mirrored copy.
- The bot holds a direct grant on the namespace (`grants.create` with
  `subject: "sa:<name>"`). The answer's token is delegated within the grants its caller
  holds, and the bot's registered roles are not a grant, so without one the ask is
  refused 403.

## 6. When the bot is quiet

Run `loom doctor --client` on the bot's machine. It reports each of the usual causes on its
own line:

| Symptom                               | Cause                                                                                               |
| ------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Reads and writes go to another server | `LOOM_BASE_URL` disagrees with `~/.loom/config.json`                                                |
| 401 on every call                     | The token expired or was rotated                                                                    |
| 403 on every write                    | The token is a `viewer` on the namespace the bot writes to                                          |
| Captures never appear                 | Nothing sent them: stranded `loom-flush-*.json` or `loom-record-*.json` files in the temp directory |

`loom doctor` does not report these two; the run's output shows them
([the checks](#check-that-loom-connected)):

| Symptom                                                                                        | Cause                                                                                                                                                                                                 |
| ---------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Connected, no Loom calls                                                                       | No instruction names Loom: bare mode reads no `CLAUDE.md`. Pass the [read-only block](#read-only-and-token-budgeted-runners) with `--append-system-prompt-file`. A small change can also need nothing |
| Every code answer says that the repository is not indexed, or that no code namespace was given | The call names no namespace and `X-Loom-Code-Scope` is missing, or the namespace named is not in `code.repos` for this token                                                                          |

## Related

- [Migrate an agent framework to Loom](migrate-agent-framework.md)
- [Tokens and grants](tokens-and-grants.md)
- [Agent integration](agent-integration.md)
- [MCP clients](../features/integrations/mcp-clients.md)
- [Debugging a request](debugging.md)
