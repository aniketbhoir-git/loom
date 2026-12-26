# Native assistant setup

The assistant runs inside Loom and uses the same dashboard, HTTP, MCP and SDK
interfaces. Viewer access to the namespace and a configured model route are required;
with auth off, the single user asks.
Changing configuration does not verify a provider or authorize a deployment.

## Configuration

Set `LOOM_ASSISTANT_ENABLED=true`. Select `LOOM_ASSISTANT_PROVIDER` and
`LOOM_ASSISTANT_MODEL` explicitly. Paid answers require both settings. The `fake`
provider defaults to `fake-echo-1` for offline verification. Both, and
`LOOM_LOCAL_LLM_BASE_URL`, are [live settings](runtime-settings.md): `loom settings set`
or **Admin → Settings** changes them for every process while Loom runs, under the same
checks as at start, so the `local` provider needs its model set first.
Local model jobs that follow the environment use `LOOM_LOCAL_LLM_BASE_URL` too.
If **Models & keys** sets a local model server explicitly, changing the live URL
moves the local assistant while model jobs keep using their saved API root.

| Provider    | Credentials and route                                                                                                          |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `anthropic` | Existing Anthropic key or guarded inference gateway; Messages streaming tools                                                  |
| `openai`    | Existing OpenAI key or guarded inference gateway; Responses API streaming tools                                                |
| `bedrock`   | Standard AWS credential chain, `LOOM_BEDROCK_REGION`, Converse streaming permission and an explicit model or inference profile |
| `vertex`    | Google Application Default Credentials, `LOOM_VERTEX_PROJECT`, `LOOM_VERTEX_LOCATION` and an explicit Gemini model             |
| `local`     | `LOOM_LOCAL_LLM_BASE_URL` (Ollama's by default) and an explicit model it serves; off the gateway its answers cost nothing      |
| `fake`      | No credentials, no model network; explicit offline verification only                                                           |

For a route alias, set `LOOM_ASSISTANT_PRICE_MODEL` to the model that supplies its
verified completion rate. A `local` server you run needs none, and the chat calls an
answer's tools make to it cost nothing either; an embedding service there, or another
provider sharing its address, is priced as usual. A `local` route that Loom sends a
credential or a meter to (a workload token, userinfo in `LOOM_LOCAL_LLM_BASE_URL`,
`LOOM_INFERENCE_CUSTOMER_HEADER`) or at a host `LOOM_INFERENCE_GATEWAY_HOSTS` lists may be
billed, so it needs one like any other route. A credential added outside Loom, such as
mesh mTLS or an egress proxy that injects a key, is yours to declare: set
`LOOM_ASSISTANT_PRICE_MODEL` for it.
The `openai` provider answers through the Responses API (`LOOM_OPENAI_BASE_URL` +
`/responses`), as Loom's other OpenAI calls do: Chat Completions refuses function tools
beside some reasoning models' default effort. A `local` server answers through Chat
Completions, so an endpoint that serves only Chat Completions answers as `local`: set
`LOOM_ASSISTANT_PROVIDER=local` and point `LOOM_LOCAL_LLM_BASE_URL` at it. The `local`
route sends no `OPENAI_API_KEY` (only an inference workload token, or userinfo in the URL
as basic auth) and asks for `max_tokens`, so an endpoint that needs a bearer key, or
forwards to a model that refuses `max_tokens`, has no assistant route. A refused request
logs the field the provider named (its `error.param`), except a status the identity
gateway's refusal table claims, which the gateway handles first. For any other non-2xx
status but a `local` server's 404, the error's message is
`the model provider answered HTTP <status>`. A 4xx other than 408 and 429 refuses the
request itself (a field, a key, a model), which the same request meets again, so that
error is not retryable (`category: configuration`); a 408, a 429 or a 5xx is retryable
after 5 s. A hosted provider that cannot be reached answers
`the model provider could not be reached`, also retryable. A `local` server that does not
answer gives `no model server answers at LOOM_LOCAL_LLM_BASE_URL: start it, or point the
setting at one`, also retryable; its 404 names the model it does not serve or the base URL's
path, and is not retryable (`category: configuration`). The person asking reads the
error's next step, never its message
([failures and next steps](../architecture/assistant.md#failures-and-next-steps)).
With `LOOM_ASSISTANT_PROVIDER=vertex`, select a Gemini model such as
`LOOM_ASSISTANT_MODEL=gemini-3.1-flash-lite`. The general LLM provider
(`LOOM_LLM_PROVIDER`) is independent. Bedrock and Vertex answer only over their direct
route: while `LOOM_INFERENCE_GATEWAY_REQUIRED`, `LOOM_INFERENCE_TOKEN_URL` or
`LOOM_INFERENCE_WORKLOAD_TOKEN_MODE=bearer` sends model calls through the gateway, the
`assistant` readiness check reports `bedrock_requires_direct_route` or
`vertex_requires_direct_route`. To use Bedrock or Vertex directly, unset those three
settings (and `LOOM_INFERENCE_TOKEN_AUDIENCE` with the token URL); they cover every model
call, not only the assistant's. To answer through the gateway instead, set
`LOOM_ASSISTANT_PROVIDER` to `anthropic` or `openai`, or to `local` with
`LOOM_LOCAL_LLM_BASE_URL` at a host `LOOM_INFERENCE_GATEWAY_HOSTS` lists; readiness reports
`local_requires_gateway_host` while it is at another host. That local route is billed, so it
needs `LOOM_ASSISTANT_PRICE_MODEL` unless its model is priced. See [Vertex AI
setup](../getting-started/models-and-keys.md#vertex-ai) for workload and local credentials.
An unknown price or missing credential refuses an answer. With auth off, so does a
revocation list or signing keyring this process has not read within
`LOOM_JWT_REVOCATION_MAX_STALE_SECONDS`: each answer's tool calls present a token checked
against both. The `assistant` readiness check reports it as `revocation_list_unready` or
`signing_keyring_unready`, and the refusal is retryable on every surface:
`revocation_list_unready` clears once the process next reads `loom.revoked_tokens`, and
`signing_keyring_unready` once it reads `loom.signing_keys` (each from Postgres under the
Postgres authority). The required checks stay ready. A second check, `assistant_provider`,
registered beside it and never required, reports `provider_failing` while this process's
last assistant model call failed (a provider's error, or an answer cut at
`LOOM_ASSISTANT_MAX_OUTPUT_CHARS`); `/v1/health` lists that call's error as
`provider_failing:<provider>:assistant`. The check reads the record of calls already made
and makes no model call; the reason refuses no answer, and the next call that succeeds
clears it. A price reference records an estimate from the configured rate, not a provider
invoice. `LOOM_ASSISTANT_ANSWER_CEILING_USD` at zero refuses every answer, and the readiness
check reports `budget_required`. Model calls never send temperature by default and do not
retry a paid 400 to learn which fields an endpoint supports. A provider must support the
streaming tool contract; an incompatible endpoint fails closed.
With `LOOM_ASSISTANT_PROMPT_CACHE` on (the default), the `anthropic` route marks the
prompt prefix with `cache_control` and the `bedrock` route with cache points
([prompt caching](../architecture/assistant.md#prompt-caching)). A Bedrock model or
inference profile without prompt caching can refuse the cache points, which fails every
answer with `provider_refused`; run such a model with `LOOM_ASSISTANT_PROMPT_CACHE=false`.

`LOOM_ASSISTANT_REASONING_EFFORT` (`low`, `medium` or `high`; unset by default, read at
start) is the reasoning effort an answer asks for when its request names none; a request
may ask for more or less ([reasoning effort](../architecture/assistant.md#reasoning-effort)).
Only the `anthropic` and `openai` providers take one: on any other, the `assistant`
readiness check reports `effort_unsupported` and answers are refused until it is unset.
In a rolling upgrade, set it once every replica runs a build that knows it.
A model that refuses the effort fails the answer that sent it with `provider_refused`.
Until a restart, Loom then sends that model no effort when the refusal named the field
and, on the `openai` route, none below the lowest effort a refusal names as supported. An
answer that asks for a refused effort level sends it again, so a
`LOOM_ASSISTANT_REASONING_EFFORT` the model does not take fails every answer that uses it
with `provider_refused`: lower or unset it.
Reasoning counts toward `LOOM_ASSISTANT_MAX_OUTPUT_TOKENS` (2,048 by default), so with an
effort set, raise it to the reply plus the reasoning expected before it, or a long
reasoning turn leaves little room for the answer.

`LOOM_ASSISTANT_THINKING` (empty by default, live) asks a Claude model on the `anthropic`
or `bedrock` provider for thinking: `adaptive` sends `thinking: {"type": "adaptive"}` on
every model turn of an answer ([thinking](../architecture/assistant.md#thinking)). It is
for the models listed here. Claude Opus 4.8 and 4.7 reason only with it, as do Claude Opus
4.6 and Claude Sonnet 4.6. Models that think by default (Claude Opus 5 and 5.5, Claude
Sonnet 5 and 5.5, Claude Haiku 5.5 and the Claude Fable models) need none, and think as
they do without it. Leave it empty for Claude 4.5 models (Opus, Sonnet, Haiku) and older:
they take thinking only with a token budget, which Loom does not send, and refuse
`adaptive`. On `anthropic`, a refusal whose message starts with the thinking field or
with `adaptive thinking` fails its answer with `provider_refused`, and later answers to
that model go without thinking until a restart. Any other refusal goes through the effort
rules: one that names `output_config` or quotes its `effort` key, and quotes no effort
level, is learned as a refusal of the effort, which leaves the effort out of that model's
answers until a restart, even once the setting is cleared. A refusal of thinking Loom
learns nothing from fails every answer to that model until the setting is cleared, as it
does on `bedrock`, and on `anthropic` its log line says the request asked for thinking.
The other providers ignore the setting. In a rolling upgrade, set it once every replica
runs a build that knows it. Thinking counts toward `LOOM_ASSISTANT_MAX_OUTPUT_TOKENS` as
reasoning does, and a turn whose thinking uses up that cap fails as `model_failed`. The
cap changes only at a restart, while `LOOM_ASSISTANT_THINKING` is live, so raise the cap
first (8,192 is a starting figure), restart, then turn thinking on. Each turn reserves its
whole cap against `LOOM_ASSISTANT_ANSWER_CEILING_USD` and `LOOM_ASSISTANT_MAX_TOKENS`, so
a larger cap needs a ceiling that holds it, and a long answer wraps up or ends as
`token_budget` sooner.

A model turn's tool calls are sent together, at most `LOOM_ASSISTANT_PARALLEL_TOOL_CALLS`
at a time (4 by default, from 1 to 16, a live setting), under the answer's one cost
allowance and in call order ([parallel tool calls](../architecture/assistant.md#parallel-tool-calls));
1 sends them one at a time. An answer's `insights.query` calls go one at a time whatever
the setting, since the op refuses a statement past `LOOM_CH_ANALYSIS_MAX_CONCURRENT_PER_ORG`.

`LOOM_ASSISTANT_PROVIDER_COMPACTION` (off by default, live) lets the `anthropic` provider
clear old tool results from its context once a request's input passes an eighth of
`LOOM_ASSISTANT_MAX_CONTEXT_BYTES` in tokens, 12,500 at the default bound
([provider-side clearing](../architecture/assistant.md#provider-side-clearing)): citations
still verify, but each clear rewrites the cached conversation, so cache reads drop. A
model or gateway that refuses provider-side clearing fails every answer with
`provider_refused`; run it with `LOOM_ASSISTANT_PROVIDER_COMPACTION=false`.

An answer whose next step would take a hard budget (steps, tool calls, tokens, the
context bound, cost or time) past `LOOM_ASSISTANT_WRAP_UP_SHARE` of its limit (0.8 by
default, from 0.5 to 0.95, a live setting) is asked once to answer from what it holds,
and completes as `ok_partial` with the calls it was refused listed as not checked
([wrap-up](../architecture/assistant.md#wrap-up)). A lower share leaves more of each
budget for the answer; the budgets themselves still end an answer that does not fit.
`loom.assistant.wrap_ups` counts wrap-ups by budget, and `loom.assistant.recoverable`
counts tool calls refused for their arguments, which the model corrects instead of the
answer failing.

In a namespace with documents, an answer's system block also holds the source catalogue
and the namespace's guide ([corpus context](../architecture/assistant.md#corpus-context)),
each within a live setting:

| Setting                        | Default | Bounds       | Past the bound                                                                       |
| ------------------------------ | ------- | ------------ | ------------------------------------------------------------------------------------ |
| `LOOM_ASSISTANT_CATALOG_CHARS` | 12,000  | 1,000–64,000 | item descriptions, then item names, then counts and dates, with a line counting them |
| `LOOM_ASSISTANT_GUIDE_CHARS`   | 8,000   | 0–32,000     | the guide is cut at a line break, with a note; 0 leaves it out                       |

Both bounds count characters, headings and fences included, so a guide bound too small to
hold the guide's heading and fence also leaves the guide out. A character takes up to 4
bytes of UTF-8, so at their defaults the two take 20,000 to 80,000 bytes of
`LOOM_ASSISTANT_MAX_CONTEXT_BYTES` (100,000 bytes). Every model turn sends the system
block again: a turn's request is checked against `LOOM_ASSISTANT_MAX_TOKENS` and its cost
reserved against `LOOM_ASSISTANT_ANSWER_CEILING_USD` by its size in bytes, and the input
the turn was billed for, cache reads included, counts toward the token bound after it. A
namespace whose catalogue and guide fill their bounds therefore brings an answer of
several turns to `token_budget` or `cost_ceiling` sooner: raise the context, token and
cost bounds before these two. Each process keeps a catalogue and a guide it read for 60
seconds, so an edit of a source's card or of the guide shows in answers within a minute.

Configure the total deadline, model steps, tool count, context, output, token and
cost bounds in the [configuration reference](../reference/configuration.md).
The namespace's assistant share and concurrency limit still apply, on the home namespace
of an answer that reads several. `LOOM_ASSISTANT_MAX_NAMESPACES` bounds how many
namespaces one answer reads, the home namespace included; a request over it is refused,
never cut ([answer sets](../architecture/answer-sets.md)). Real model verification
spends budget and needs its owner's authorization.

A request that carries a [turn key](../architecture/assistant.md#turn-keys) is refused
with a 409 while an answer with the same key from the same caller runs, and for
`LOOM_ASSISTANT_TURN_KEY_WINDOW_S` seconds (default 3600, 60 to 86400, a live setting)
after it completes. The window is capped at the 24 hour lifetime of an idempotency row.
`loom.assistant.duplicate_turns` counts the refused repeats by `state`, and
`loom.assistant.turn_key_unchecked` the answers that ran because the claim store could not
answer. A steady rate of the second means the lease store or `loom.idempotency` is
failing its reads, and repeats run as separate answers until it recovers:

```promql
sum by (state) (increase(loom_assistant_duplicate_turns_total[1h]))
sum(increase(loom_assistant_turn_key_unchecked_total[10m])) > 0
```

Helm's `assistant.nativeEnabled: true` sets the server switch. Put provider credentials in
the existing release Secret and model settings in `env` or `settingsFile`. Compose
uses the server's existing environment. No extra database or assistant service is
created. Network and gateway rules for Loom's own model traffic apply.

## Sizing a corpus deployment

The default bounds fit short answers, and they stay as they are: raising them raises
what every answer may spend. An answer over indexed documents sends its whole
conversation again at every model turn, so its last request is its largest, and its
tokens grow with the square of its rounds of reads. Size the bounds for the answers you
expect from what one request holds:

- P, the prefix: the instructions and corpus block (about 7 KB), the tool definitions
  (about 26 KB with SQL and facet counting offered), the catalogue and the guide, within
  `LOOM_ASSISTANT_CATALOG_CHARS` and `LOOM_ASSISTANT_GUIDE_CHARS`. About 54 KB of ASCII
  text at the defaults.
- H, the caller's thread, at most `LOOM_ASSISTANT_HISTORY_SHARE` (0.3) of the context
  bound; older messages past it are left out and counted in `history_used`.
- Q, the question, and the K results read so far, each at most
  `LOOM_ASSISTANT_MAX_TOOL_RESULT_CHARS` (20,000 characters): the planned search's and
  those of each round.

An answer is asked to wrap up before a turn would take a bound past
`LOOM_ASSISTANT_WRAP_UP_SHARE` (0.8) of it, so each rule divides by the share:

| Setting                             | At least                                                                                                            |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `LOOM_ASSISTANT_MAX_CONTEXT_BYTES`  | (P + H + Q + the K results) / 0.8, in bytes                                                                         |
| `LOOM_ASSISTANT_MAX_TOKENS`         | (the tokens of every turn before the last + the last request's bytes + a whole output) / 0.8                        |
| `LOOM_ASSISTANT_MAX_OUTPUT_TOKENS`  | a cited summary of several documents, about 8,192 visible tokens, plus the reasoning expected when an effort is set |
| `LOOM_ASSISTANT_ANSWER_CEILING_USD` | the measured p99 of the answers' `cost_usd`, plus the last turn's reservation                                       |

The token check counts the next request by its bytes, a bound on its tokens, and the last
turn's reservation is its request's bytes at the price's cache-write rate plus a whole
output. For example, a thread of 30 messages of 1,650 characters (about 50 KB, under the
history share, 0.3 × 260,000 = 78,000 bytes), a short catalogue and no guide (P about
34 KB), and five rounds of two 10 KB reads after the planned search: the last of six
requests is about 200 KB, 8 KB under 0.8 × 260,000. By that turn the answer has used
about 173,000 tokens, and its check adds the request's 200,000 bytes and 8,192 output
tokens: about 381,000, under 0.8 × 600,000. A thread of 30 messages of 2,500 characters
(75 KB) puts the last request at about 225 KB, past 0.8 × 260,000, so that answer is
asked to wrap up; a context bound of 285,000 holds it. At the defaults the same answer
reads one round: its thread is cut to 30,000 bytes, the history share of a 100,000-byte
context bound, and its second turn passes the token share and then the token bound,
ending on `token_budget`.
With a catalogue and guide at their bounds, P grows by about 20 KB, so raise the context
bound by 25,000 or plan on fewer results.

## Verification

First run focused fake-provider and fake-tool tests. They prove deterministic control
flow, bounds and failure behavior; they do not prove live provider compatibility or a
successful deployment. Check readiness and Health after an approved rollout, then
exercise the native answer route with a caller allowed to read the test namespace.
Confirm that context calls precede the first model generation, every tool row has the
caller's subject and answer run, citations name returned sources, cancellation joins
the work, and required private cost delivery precedes the terminal marker.

Keep a deployment's existing failure warning visible until its serving build and
native path have been verified. Configuration readiness alone is not that evidence.

## Retention and cutover

This code change does not stop or start any service, delete any database, or remove
any existing volume. The operator performs cutover only in a separately approved
maintenance window.

1. Inventory the serving builds, configured assistant routes, database volumes,
   volume claims, retention policies and backups. Record exact resource names outside
   public documentation. Keep the old stack stopped; starting it can drain durable
   queues and execute model work. Do not use orphan removal or volume deletion.
2. Back up the retained database and external chat exports using an approved offline
   or snapshot procedure. Preserve the original bytes, owner mapping and integrity
   hashes. This server's built-in chat was stateless: its clients supply history.
   A separate chat application's user messages are external state, not evidence that
   this server stored none there. Never discard that state based on this distinction.
3. Convert already exported conversations with the offline history converter. Require
   an explicit binding from each export owner to the importing Loom subject; keep
   conversation, message and parent ids. The converter rejects unknown owners, files,
   tools, oversized input and broken branches. It neither connects to a database nor
   executes queued work. The archive remains caller-held; bounded user and assistant
   history can be supplied to the existing native chat route.
4. Verify the native build with fakes before rollout approval. Keep assistant traffic
   disabled through a mixed serving fleet. Schema compatibility does not establish
   native provider or mirrored-source capability compatibility. A rollback must not
   restart an old runtime or its queues without another explicit decision.
5. Before a Helm upgrade removes a retired StatefulSet, verify that its existing
   persistent-volume-claim retention policy keeps claims on deletion and scale-down,
   and that the backing volume's reclaim policy and backups match the retention plan.
   These manifests create no replacement store. Compose keeps existing named volumes
   when service definitions are removed; do not run volume or system pruning.
6. After approved deployment and verification, retain all old database volumes,
   archives and provisioning metadata for the owner's chosen period. Data retirement,
   key retirement and any irreversible deletion require separate approval. There is
   no automatic destructive migration or rollback through a retired runtime.

Removing two runtime images reduces the deployment's required images. It does not
measure memory savings or shrink the Loom executable: the removed runtimes were
separate containers. Measure the final native deployment before claiming a footprint
or latency benefit.

## Offline history conversion

Run the converter from the Loom source checkout for the serving build. Its input
is one exported JSON object with `conversationId`, `user` and `messages`.
Each message carries `messageId`, `parentMessageId`, `text` and either `role` or
`isCreatedByUser`. Other archive formats need a separately verified adapter; this
command does not claim to recover missing exports or arbitrary database contents.
The owner-bindings JSON maps export owner ids to Loom subjects. Treat that mapping
as an operator-reviewed authorization input, not information supplied by a model.

```bash
python -m scripts.ops.assistant_history --input exported-chat.json \
  --owner-bindings owner-bindings.json --subject importing-subject \
  --org example-org --namespace example-namespace --output retained-chat.json
```

The command refuses an existing output path. Keep both the source export and output
archive. `server.assistant.domain.history.history` selects a bounded parent chain for
the existing caller-supplied history input and checks its subject and scope again.
It imports no tool instruction, permission, session or queued work into the server.

## Source entry points

The [assistant architecture](../architecture/assistant.md) describes the runtime,
authorization, citation receipts, accounting and storage boundaries.
