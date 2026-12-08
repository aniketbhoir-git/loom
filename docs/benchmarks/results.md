# Benchmark results

This page lists only numbers that a committed file reproduces. Each result is one of three
kinds:

- a **measurement** of Loom, under a real provider unless its section says otherwise,
  recorded in a committed artifact;
- a **reference computation** the code produces on fixed input;
- a **scorer self-check** that proves a harness counts correctly.

Only measurements say anything about Loom's retrieval.

The [coverage matrix](./coverage.md) separates product surfaces with a published
measurement from those with only a harness or no public evidence yet.

## Measurements

Each result reports one metric. **Hit@k** asks whether at least one gold item appeared within
the first `k`; **recall@k** averages the fraction of all labelled gold items retrieved;
**all-gold@k** requires every gold item. F1 balances precision and recall, and MRR rewards
placing the first gold item near the top. Retrieval metrics and answer accuracy, or answer
scores from different readers or judges, are not comparable. Latency results describe one
server and ClickHouse deployment, not a capacity promise.

Each measurement names its artifact, the instrument it was recorded under and a
reproduction command. New committed results go in this section, one subsection each.

A benchmark name identifies the source corpus, not automatically the official task or
leaderboard protocol. Every derived task below says what Loom actually received and what
the scorer counted. “All” means the complete published split; “sample” or “slice” means
the stated selection. Answer scores are comparable only when reader and judge are held
constant; retrieval scores are not answer accuracy or issue-resolution rates.

### Scoped glossary retrieval on BGE-small

A reader with grants in two namespaces requested evidence for a shared report in one of them.
The reporting fixture contained four short source documents. Both arms used hybrid search
and could return two passages totalling at most 240 characters. The glossary arm also looked
up exact aliases and searched for their reviewed source passages. The [run records](../../bench/results/glossary_retrieval.jsonl)
include the expected and observed locators, text, glossary revisions and client elapsed times.
The deployment used local BGE-small (384 dimensions) and ClickHouse 26.11.2.4 on one host.

| Query state                      | All required, off / on | Extra or wrong passages, off / on |
| -------------------------------- | ---------------------: | --------------------------------: |
| Alias absent from source         |              0/6 · 6/6 |                            12 · 6 |
| Two applicable meanings          |              6/6 · 6/6 |                             0 · 0 |
| No alias in question             |              6/6 · 6/6 |                             6 · 6 |
| Alias after glossary replacement |              6/6 · 6/6 |                             6 · 6 |

Complete retrieval rose from 18/24 to 24/24. Extra passages fell from 24 to 18.
Client p95 (nearest rank) rose from 566.676 to 1,234.636 ms, including all glossary
and source lookups. Eighteen enabled requests returned a glossary-marked passage.
The six repeats per state alternated arm order. Grouping pairs by their three distinct
question texts gives a 95% paired bootstrap interval of 0 to +50 percentage points for
complete retrieval (10,000 resamples, seed 7). All six gains came from one alias.

Keep the option experimental. This fixture tests passage retrieval using fixed labels.
It provides no answer-quality, production-latency or independent-corpus estimate.
The untimed checks covered the reviewed chunk in a multi-chunk source, clarification
when alternatives exceeded the budget, grant revocation, source replacement and erasure.
If a source is erased before its independently owned glossary link, the curator must still
remove the stored link. See the [setup and reproduction command](./running.md#scoped-glossary-retrieval).

### Dashboard panel and alert aliases

The [code dashboard](../../deploy/dashboards/code_plane.json) supplies all 22 panels and
all seven named alerts. The indexed passages contain the existing panel titles and alert
conditions, in dashboard order, in one document. A glossary entry maps an ID or alert
name to its exact panel title and chunk. The original question goes to hybrid search;
the glossary arm also searches for the title. The ablation repeats the question in that
extra search while retaining the source restriction, verification and ranking.

The [59 primary questions](../../bench/fixtures/glossary_dashboard_queries.jsonl) and
gold panel IDs were fixed before the run. The IDs, titles and alert names come from Loom.
The templates, paraphrases, two-panel requests and incidental uses of ordinary words
were authored for this experiment. Labels reflect that author's interpretation. No user
traffic, independent human relevance judgments or generated answers were used.

The [primary run](../../bench/results/glossary_dashboard.jsonl) and
[curation follow-up](../../bench/results/glossary_dashboard_curation.jsonl) include the
model and build manifest, exact passages, labels, returned tile order and client timings.
Both used local BGE-small (384 dimensions) with a two-passage, 240-character budget.
See the [reproduction commands](./running.md#dashboard-alias-experiment).

All 1,062 timed queries completed. Each arm saw each question six times in balanced
order. Complete-hit outcomes repeated on all six passes. The table counts distinct
questions with every required panel in the returned context.

| Question type                    | Questions | Hybrid | Glossary | Repeat-question ablation |
| -------------------------------- | --------: | -----: | -------: | -----------------------: |
| Panel ID in a question           |        22 |     17 |       22 |                       18 |
| Description in ordinary language |        22 |     22 |       22 |                       22 |
| Alert name alone                 |         7 |      3 |        7 |                        4 |
| Two panels requested             |         4 |      1 |        4 |                        1 |
| Incidental use of a panel ID     |         4 |      4 |        4 |                        4 |
| Total                            |        59 |     47 |       59 |                       49 |

Against hybrid, the glossary gained 12 questions and tied on 47. Against the ablation it
gained ten and tied on 49. For the 55 single-panel questions, the mean paired gain over
hybrid was 16.4 percentage points (tile-cluster bootstrap 95% interval +7.4 to +25.9;
22 tiles, 10,000 resamples, seed 1457). The four two-panel questions appear in the
table only, as they span clusters. This interval describes this dashboard and question mix.

| Per timed request                        |    Hybrid |  Glossary | Repeat-question ablation |
| ---------------------------------------- | --------: | --------: | -----------------------: |
| First passage relevant                   |   258/354 |   318/354 |                  282/354 |
| Extra passages, total                    |       372 |       306 |                      342 |
| Off-gold glossary-marked passages, total |         0 |        24 |                        0 |
| Clarifications                           |         0 |         0 |                       18 |
| Median client latency (ms)               |   592.791 | 1,228.345 |                1,148.992 |
| p95 client latency (ms)                  | 1,607.709 | 2,546.830 |                2,402.473 |

The enabled arm made 354 glossary reads (median 66 ms) and 246 additional source
searches (median 566 ms). Latencies include loopback HTTP on a single local deployment.

All four incidental questions illustrate a failure that complete-hit scoring hides.
For example, a query about agents spending too much on models targets `llm_spend`.
Hybrid ranked the spending panel first. The glossary promoted the unrelated `agents`
panel with a valid reviewed link and moved spending to second. Source identity was
correct; the endorsement was irrelevant to the question. This occurred on all six passes.

After observing those four cases, we changed just the glossary entries for `agents` and
`errors` in a separate run. We accepted the quoted ID and the form “agents panel” or
“errors panel”. We replayed all 59 questions and added [twelve frozen follow-up
questions](../../bench/fixtures/glossary_dashboard_followup.jsonl), six direct references
and six incidental mentions. Each policy saw each of the 71 questions twice.

| Across all 142 requests per policy           | Literal ID | Qualified spelling |
| -------------------------------------------- | ---------: | -----------------: |
| Complete context                             |        139 |                137 |
| First passage relevant                       |        115 |                129 |
| Off-gold glossary-marked passages            |         20 |                  0 |
| HTTP 409 responses (counted as unsuccessful) |          3 |                  3 |

All six errors reported `SESSION_PROTECTION_REQUIRED`. Their cause was not isolated.
On the 136 pairs with two successful responses, complete contexts changed from 136 to
134, and relevant first passages from 112 to 126. All ten incidental questions moved
their intended panel to first on both passes. Of the six new direct references, “Where
is the panel called agents?” lost its target from the top two on both passes. Bare
“errors” and “Open the panel called errors.” lost first place. Only the two quoted
references retained their glossary endorsements. These twelve questions were written
after diagnosing the first run, before running either follow-up policy.

Keep glossary expansion experimental. Literal expansion helped with the dashboard's
machine identifiers, especially when the canonical search string was the exact title of
the gold passage. The plain-language questions already had full context with hybrid.
Restricting generic aliases traded direct lookups for fewer misleading endorsements.
One dashboard, author-labelled prompts and one embedder give no estimate of the balance
in real report traffic. The earlier reporting fixture supplies the lifecycle tests.

### Published benchmark protocol index

Use this table to establish exactly what each published number measures before comparing
results. “Questions” are independent prompts scored against ground truth; “contexts” are
the conversations, documents or repository revisions searched to answer them. Follow the
benchmark link for models, category results, limitations, artifact paths and the exact
reproduction command.

| Benchmark                                                                             | Exact task                                                                                                                                                                                                                 | Corpus and evaluation size                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Loom path and search depth                                                                                                                                                                                                                                                                                     | Success definition or comparison                                                                                                                                                                                                                                                                                                                                                                                             |
| ------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Dashboard aliases](#dashboard-panel-and-alert-aliases)                               | Find the panels that explain a user question; supply gold annotations only to the scorer.                                                                                                                                  | All 22 panels and seven alerts in the shipped code dashboard. Seed 1457. 59 authored questions plus 12 follow-ups.                                                                                                                                                                                                                                                                                                                                                             | Scoped hybrid knowledge search, top two passages within 240 characters; versioned links read as the same viewer.                                                                                                                                                                                               | Compare hybrid, canonical-term expansion and original-question expansion by exact passage, first rank, extra and off-gold marked passages, and latency. Follow-up compares two alias lists. No reader or judge model.                                                                                                                                                                                                        |
| [LoCoMo conversational QA](#locomo-conversational-qa)                                 | Answer questions about facts, events, relationships and time across long conversations; abstain on adversarial questions.                                                                                                  | All 10 conversations; 1,986 questions: 1,540 answerable and 446 adversarial.                                                                                                                                                                                                                                                                                                                                                                                                   | Conversations ingested with `memory.set_from_messages`; `memory.ask`, or `memory.search` top 10 followed by fixed `gpt-4.1-mini`.                                                                                                                                                                              | `gpt-4.1`-judged answer accuracy for categories 1–4; correct abstention for category 5, which published LoCoMo comparisons normally exclude.                                                                                                                                                                                                                                                                                 |
| [LongMemEval-S](#longmemeval-s)                                                       | Answer questions requiring information distributed across many earlier sessions and retrieve the supporting evidence.                                                                                                      | All 500 questions; about 47 sessions in each question's history.                                                                                                                                                                                                                                                                                                                                                                                                               | Histories ingested with `memory.set_from_messages`; `memory.ask`, or `memory.search` top 200 followed by `gpt-5`; supporting-session recall scored at 30.                                                                                                                                                      | Official LongMemEval judge; `memory.ask` is Loom's product flow, not a standard leaderboard configuration; the fixed-reader arm is reported separately.                                                                                                                                                                                                                                                                      |
| [MemBench](#membench)                                                                 | Answer multiple-choice questions about events the agent observed or participated in.                                                                                                                                       | Two scenarios; 140 questions per scenario, covering seven question types.                                                                                                                                                                                                                                                                                                                                                                                                      | Scenario memories ingested, then answered with `memory.ask`.                                                                                                                                                                                                                                                   | Exact multiple-choice accuracy; no LLM judge or external baseline.                                                                                                                                                                                                                                                                                                                                                           |
| [MemoryAgentBench samples](#memoryagentbench)                                         | Answer fact questions, resolve conflicting facts, answer from a 197K-token context and learn labels supplied at test time.                                                                                                 | Selected slices: 15 contexts and 1,500 questions—retrieval 500, conflict 800, RULER 100 and test-time learning 100.                                                                                                                                                                                                                                                                                                                                                            | Contexts chunked through `memory.set_from_messages`; generated answers produced by `memory.ask`.                                                                                                                                                                                                               | SubEM and token F1 score answers, not raw retrieval; test-time learning uses label presence. No external reader or LLM judge.                                                                                                                                                                                                                                                                                                |
| [MuSiQue-Ans development sample](#musique-ans)                                        | Retrieve multiple supporting paragraphs for a multi-step question, then answer from those passages.                                                                                                                        | Seed-0 sample of 200 questions from the development set.                                                                                                                                                                                                                                                                                                                                                                                                                       | Each question's paragraphs written with `memory.set`; semantic `memory.search` top 10; fixed `gpt-4o-mini` reader.                                                                                                                                                                                             | Mean fraction of gold supporting paragraphs retrieved at 10; exact match and token F1 against gold answers; no LLM judge.                                                                                                                                                                                                                                                                                                    |
| [PerLTQA sample](#perltqa)                                                            | Answer personal long-term-memory questions about profiles, relationships, events and dialogues.                                                                                                                            | 193-question slice: five fictional characters, at most 10 questions per section.                                                                                                                                                                                                                                                                                                                                                                                               | Character histories ingested with `memory.set_from_messages`; answered by `memory.ask`.                                                                                                                                                                                                                        | `gpt-4o-mini`-judged answer accuracy against reference answers, with two additional judges reported.                                                                                                                                                                                                                                                                                                                         |
| [Tracker duplicate detection](#duplicate-check-on-public-clickhouse-issues)           | Given a new issue draft, find its recorded older duplicate while limiting duplicate verdicts on issues with no recorded duplicate/related link.                                                                            | 104 recorded duplicate pairs and 100 negative-labelled issues from ClickHouse's public tracker.                                                                                                                                                                                                                                                                                                                                                                                | `tracker.duplicate_check` receives title and body as of creation time; the draft's issue number and recorded links are withheld.                                                                                                                                                                               | Older linked issue ranked first and duplicate verdict correctness; a negative label means no recorded link, not proof that two issues are unrelated.                                                                                                                                                                                                                                                                         |
| [ClickHouse code intelligence](#code-intelligence-on-the-clickhouse-repository)       | Find definitions, callers and implementation files for authored questions; abstain on authored out-of-repository probes.                                                                                                   | 60 authored questions: 10 definitions, 4 caller sets, 36 conceptual searches and 10 out-of-repository probes.                                                                                                                                                                                                                                                                                                                                                                  | Public ClickHouse repository index; `code.symbol`, `code.callers` and `code.search` with their normal result limits.                                                                                                                                                                                           | Exact first definition; F1 against expected callers; mean gold-file recall@5/@10, MRR and hit@5; abstention precision/recall.                                                                                                                                                                                                                                                                                                |
| [SWE-bench Verified sample: file localization](#swe-bench-verified-file-localization) | Given a GitHub issue description, rank the pre-existing repository files that its accepted patch later modified. This is retrieval, not patch generation or issue resolution.                                              | Stratified seed-7 sample of 200 eligible instances from the 500-instance dataset, covering all 12 repositories; eligibility requires at least one patch-modified file present at `base_commit`.                                                                                                                                                                                                                                                                                | Each repository indexed at the issue's `base_commit`; issue text truncated at 2,000 characters; `code.search` first 10 results and a second page to 25 units.                                                                                                                                                  | File hit@1, hit@5 and hit@10 (at least one gold file); all-gold@10; MRR; paired against BM25 over the same live files and over Python files only.                                                                                                                                                                                                                                                                            |
| [Memory versus full history](#with-and-without-loom)                                  | Answer the same long-conversation question from retrieved memories or from the complete conversation history.                                                                                                              | Paired seed-13 sample of 100 LongMemEval-S questions.                                                                                                                                                                                                                                                                                                                                                                                                                          | Same `gpt-5` reader sees either `memory.search` top 200 or the full history.                                                                                                                                                                                                                                   | Official-judge accuracy and prompt tokens: reader prompts for full history, reader and judge prompts for retrieval. Memory construction is counted separately.                                                                                                                                                                                                                                                               |
| [Coding agents on ClickHouse: with Loom vs without Loom](#with-and-without-loom)      | Answer a ClickHouse developer's question: explain a mechanism, list the callers a change must update, find the change behind a behaviour, trace a bug to its fix, find the tests that cover a change.                      | 48 answer-graded questions × 3 paired runs and 36 conceptual questions × 10 paired runs; checkouts without git history at the verified commit.                                                                                                                                                                                                                                                                                                                                 | Same headless `claude-sonnet-5` in a stock session; baseline has Bash, Read, Grep and Glob, the Loom arm adds the Loom plugin and its MCP `coding` toolset.                                                                                                                                                    | Judged key points of a verified reference answer, right file among the up to three the agent is asked to name; model cost, turns and wall time per run.                                                                                                                                                                                                                                                                      |
| [Definitions and callers versus grep](#with-and-without-loom)                         | Find a symbol's definition or all expected callers using Loom or repository text search.                                                                                                                                   | The same 10 definition and 4 caller questions from the ClickHouse code-intelligence set.                                                                                                                                                                                                                                                                                                                                                                                       | Loom's code index versus `git grep`: whole-word bare name and literal substring (`Class::name` where available, bare name otherwise).                                                                                                                                                                          | Loom's first path under the expected directory prefix, expected caller measures and estimated output tokens.                                                                                                                                                                                                                                                                                                                 |
| [`code.ask` production cache](#with-and-without-loom)                                 | Measure how often repeated real questions reuse a cached answer and what one hit saves.                                                                                                                                    | 673 non-benchmark calls from one deployment over 30 days; 20 cache hits.                                                                                                                                                                                                                                                                                                                                                                                                       | Normal `code.ask` traffic using the shipped cache guard and threshold.                                                                                                                                                                                                                                         | Observed hit rate, answer tokens avoided and latency; this is an operational observation, not a controlled quality comparison.                                                                                                                                                                                                                                                                                               |
| [`code.ask` cache threshold](#codeask-answer-cache-threshold)                         | Determine whether paraphrased questions can share an answer without sharing across materially different questions.                                                                                                         | 42 paraphrase pairs, 43 different-question pairs, 22 one-identifier near-misses and 2 unlabelled pairs.                                                                                                                                                                                                                                                                                                                                                                        | About 130 embedding calls for each tested embedding model; cosine sweep with and without the identifier guard.                                                                                                                                                                                                 | Paraphrase hits versus false hits at each threshold; the shipped threshold requires zero false hits on the 65 labelled different pairs.                                                                                                                                                                                                                                                                                      |
| [Design decisions from design documents](#design-decisions-from-design-documents)     | Answer why questions, make change requests whose obvious move a design document rejected, answer questions on reversed or unrecorded decisions, and explain how a feature works, given different design knowledge per arm. | Private set: 5 design documents (4 revised once), 10 why, 15 change, 10 supersession or abstention and 13 feature tasks, 3 samples each.                                                                                                                                                                                                                                                                                                                                       | Nothing, `knowledge.get`, knowledge hits of `loom_search`, gold rows or extracted rows through `memory.for_file` and `loom_search`, or extracted rows with the knowledge hits.                                                                                                                                 | `gpt-6-luna`-judged argument and feature-fact precision/recall, rejected-option avoidance, constraint satisfaction, stale statements and failed abstentions; paired against arm 0, the gold rows, and, for arm 6, the knowledge hits and the extracted rows alone.                                                                                                                                                           |
| [Document parsing](#document-parsing)                                                 | Read a PDF, DOCX or PPTX into text, headings, tables and page locators without losing content; then serve `knowledge.search` hits cited by page and quotes decision extraction can ground.                                 | Committed corpus of 54 files (6 public-domain PEPs, the rest synthetic), split dev and held-out by a fixed alternation within each category recorded in `gold.jsonl`; parse scores on the held-out 27; 212 search queries and 12 mined documents from both splits.                                                                                                                                                                                                             | The reference extractor reading a PDF's text layer, and with its layout reader and OCR, and a layout-model baseline, through one normalizer; artifacts ingested through a stub extractor, fake n-gram embedder; `knowledge.search` top 5 within each document; decision extraction with `gpt-6-luna`, dry run. | Parse fidelity against gold labels from the specs the files were rendered from (text recall and precision, heading F1 and level, table cell F1, locators, silent loss) and efficiency (time and memory); retrieval (search found and cited at 1 and 5) and extraction quote match. Paired against the text layer with 95% bootstrap intervals over files.                                                                    |
| [Document search reranking](#document-search-with-and-without-a-model-reranker)       | Find the passages that answer a question about a small document corpus, from the fused order of the search and from that order with its first hits reordered by a model.                                                   | Committed synthetic fixture: 21 documents in 97 chunks; 81 queries, 76 scored in 5 kinds and 36 clusters and 5 with no answer in the corpus; two baseline passes and three rerank passes on one ingest.                                                                                                                                                                                                                                                                        | `knowledge.search`, hybrid, the fixture's namespace alone, top 10; `rerank` `none` against `builtin:openai`, which reorders the first 30 fused hits with `gpt-6-luna`; `text-embedding-3-large`.                                                                                                               | Hit@1, hit@5 and hit@10 (a hit from the gold document that holds the gold text), all-gold@10, MRR and passage-level nDCG@10; mean of the rerank passes minus the baseline per query, with a 95% paired bootstrap interval over clusters; no reader or judge model; retrieval, not answer quality.                                                                                                                            |
| [Memory at scale](#memory-at-scale)                                                   | Load synthetic memories straight into the stores, then run the memory ops through one server under each authority.                                                                                                         | Synthetic, offline: one namespace of 250,000 and 500,000 keys, and 200,000 keys Zipf-sized over 10,000 namespaces in 1,000 orgs; 2.4 versions per key.                                                                                                                                                                                                                                                                                                                         | `memory.get`, `memory.set` and `memory.search` (top 10), 400 calls each, and 40 `memory.bulk_set` calls of 20 entries, at concurrency 5; `erasure.request` by user and by an org's namespaces; `memory.set` at fixed rates over several processes; fake 3072-dimension embedder.                               | p50 and p99 latency and refusals, ClickHouse bytes, CPU and memory per call from `system.query_log`, parts and merges from `system.part_log` and `system.parts`, store bytes and list-price cost per million memories; not a capacity promise (one shared host).                                                                                                                                                             |
| [Documents at scale](#documents-at-scale)                                             | Load a synthetic document corpus straight into ClickHouse, then send each `knowledge.search` mode through one server at one and at ten searches a second.                                                                  | Synthetic, offline, `--size fifth`: one searched namespace of 60,000 documents in 300,000 live chunks of about 1.6 KB over 12 sources; beside it 240,000 chunk rows and 224,000 supersession rows of other namespaces.                                                                                                                                                                                                                                                         | `knowledge.search` (top 10) in semantic, lexical and hybrid mode over the namespace, and semantic inside its largest source; 300 searches at one a second and 3,000 at ten a second a leg, open loop; fake 3072-dimension embedder, stored vectors whose elements are equal within a row.                      | p95 latency and failed searches against bars fixed before the run, and the rows, bytes, CPU and memory each leg's statements read, from `system.query_log`; cost, not ranking quality; not a capacity promise (one shared host).                                                                                                                                                                                             |
| [Source worker copies](#source-worker-copies)                                         | Copy owner-only worker sources' selected resources through the bundled source worker and keep each stored copy confirmed within the stale window, with six resources faulted on purpose.                                   | Synthetic fixture upstreams on one hosted runner: 24 sources of 10 resources at copy concurrency 1 and 2 (8 passes each), one pair on each of two builds; 100 sources of 20 resources at document bounds of 400 (4 passes) and 2,000 (5 passes); and 1,000 sources of 1 resource among 10,000 registered over 64 collections, at copy concurrency 2 (4 passes), at turn concurrency 1 and 4 on one build, and at turn concurrency 4 over 4 orgs on two builds (3 passes each). | `knowledge_source_sync` passes run by the driver against one Loom process, setup through the worker setup operations; fake embedder and LLM.                                                                                                                                                                   | Sources served within `LOOM_KNOWLEDGE_SOURCE_ACL_STALE_SECONDS`, lapses, copy and check latency, turn time, sources not reached, pass-bound marks, `overloaded` and worker 429s; setup, seeding and source-scan time; per-org served counts; concurrency 2 against 1, and turn concurrency 4 against 1, within each same-build pair; no reader or judge model; efficiency, not a capacity promise (one process, one worker). |
| [Local entity and relation extraction](#local-entity-and-relation-extraction)         | Read a service note and return the entities and relations of declared types that a writer passes on `memory.set`; check that revising, deleting and erasing the note retires its relations.                                | Synthetic corpus of 240 notes in 6 categories, generated from templates; Loom's own extraction on the first 10 notes of each category (60); 30 notes for the retirement check.                                                                                                                                                                                                                                                                                                 | Span models and a chat model run outside Loom; GLiNER2 large's candidates written with `memory.set`; Loom's extractor through `memory.set_from_messages`; both read back with `facts.list`; `memory.update_by_id`, `memory.delete` and `erasure.request` read with `facts.list` and `facts.traverse`.          | Entity and relation precision and recall against the labels, wrong-direction and denied relations, corrections per note; throughput, CPU, cold start and peak memory on 8 CPUs; three runs per model arm. No held-out split.                                                                                                                                                                                                 |

These protocols cover the public measurements, not every runnable harness. The
[coverage matrix](./coverage.md) marks surfaces that currently have only a harness or no
public measurement, so a product capability is never presented as a measured result.

### Models

Every benchmark server ran with the deployment's model settings, recorded field by field in
`bench/results/models.json` (`python -m bench.models_used`), except where a section says its
run does not record them.

| Job                                                             | Model                            |
| --------------------------------------------------------------- | -------------------------------- |
| Embeddings (memories, queries, code chunks)                     | `text-embedding-3-large`, 3072-d |
| Extraction, rerank (`llm_model`)                                | `gpt-6-luna`                     |
| `memory.ask` strong tier                                        | `claude-opus-5-5`                |
| `memory.ask` cheap tier                                         | `gpt-6-luna`                     |
| `memory.ask` mid tier                                           | off                              |
| Durability check on coding captures                             | `claude-opus-5-5`                |
| Session briefs, duplicate-check rerank and judge, bisect rerank | `gpt-6-luna`                     |
| Retrieval judge                                                 | `gpt-6.1-sol`                    |
| `code.search` HyDE passage                                      | `gpt-6-luna`                     |
| `code.ask` synthesis                                            | `gpt-6.1-sol`                    |

The reader and the judge of each benchmark are the bench's own and are named in its
section; they are pinned independently of the server's models. A reasoning model in the
bench (reader or judge) runs at the lowest reasoning effort it accepts unless its section
says otherwise. SWE-bench file localization and the design-rationale bench name their own
models.

### LoCoMo conversational QA

All 10 LoCoMo conversations (1,986 questions) ingested once through
`memory.set_from_messages`, then answered two ways over the same memory: by an external
reader from `memory.search` hits (top 10, the paper protocol), and by Loom's own
`memory.ask`. Categories 1–4 are answerable and scored by an LLM judge. Category 5 is
adversarial: a response is correct only when it abstains, and published LoCoMo comparisons
normally exclude this category.

| Category             |     n | External reader | `memory.ask` |
| -------------------- | ----: | --------------: | -----------: |
| Single-hop           |   841 |           88.8% |        93.0% |
| Multi-hop            |   282 |           66.0% |        87.9% |
| Temporal             |   321 |           78.8% |        87.5% |
| Open-domain          |    96 |           43.8% |        71.9% |
| **Categories 1–4**   | 1,540 |       **79.7%** |    **89.6%** |
| Adversarial (cat. 5) |   446 |           78.9% |        90.8% |

On answerable questions the external reader abstained 7.8% of the time. Search latency p50
1,478 ms, p95 3,604 ms; a full question (search and answer) p50 2,054 ms, p95 4,291 ms.
Each conversation left about 265 memories.

- **Models:** the server's above (extraction `gpt-6-luna`; `memory.ask` strong
  `claude-opus-5-5`, cheap `gpt-6-luna`). External reader `gpt-4.1-mini`; judge `gpt-4.1`
  (the harness's calibration on 100 known-correct and 100 known-wrong answers: TPR 1.00,
  FPR 0.01).
- **Artifacts:** `bench/results/locomo_qa.{csv,summary.json}` (external reader),
  `bench/results/locomo_qa_ask.{csv,summary.json}` (`memory.ask`).
- **Reproduce:** `python bench/locomo_qa.py --dataset bench/datasets/locomo10.json --base-url <server> --token <token> --org <org> --keep-namespaces --namespaces-json <map.json> --out <a>.csv`,
  then `--reader ask --namespaces-json <map.json> --out <b>.csv` answers the same memory
  with `memory.ask`; `--gate --compare A.csv B.csv` pairs two runs. Judged accuracy moves a
  few points between runs ([methodology](./methodology.md)).

### LongMemEval-S

All 500 LongMemEval-S questions, each over its own haystack of about 47 sessions ingested
through `memory.set_from_messages`, then answered over that memory two ways: by Loom's own
`memory.ask`, and by a pinned external reader given `memory.search`'s top 200 hits. Both
are graded by the official LongMemEval judge.

The `memory.ask` column measures Loom's end-to-end product configuration, including its
configured answer models. It is not the fixed-reader configuration normally submitted to
the LongMemEval leaderboard and should not be compared directly with systems using a
different reader. The separate `gpt-5` column holds the reader fixed.

| Question type             |   n | `memory.ask` | Reader `gpt-5`, top 200 | Recall@30 |
| ------------------------- | --: | -----------: | ----------------------: | --------: |
| Single-session user       |  70 |        97.1% |                   98.6% |     98.6% |
| Single-session assistant  |  56 |       100.0% |                   91.1% |     94.6% |
| Single-session preference |  30 |       100.0% |                  100.0% |     90.0% |
| Knowledge update          |  78 |       100.0% |                   92.3% |    100.0% |
| Temporal reasoning        | 133 |        97.0% |                   94.0% |    100.0% |
| Multi-session             | 133 |        91.7% |                   85.0% |    100.0% |
| **All**                   | 500 |    **96.6%** |               **92.0%** | **98.6%** |

Recall@30 is a per-question hit rate: a question counts when at least one of its labelled
evidence sessions is represented among the first 30 returned memories. It is not the mean
fraction of all supporting sessions retrieved.

The same answers graded by two more judges with the official prompt: `gpt-6.1-sol` 97.8%,
`claude-opus-5-5` 97.6%. The re-grade's three judges, these two and `gpt-4o-2024-08-06`,
agree with each other on 98.8–99.8% of the questions.

The table's `memory.ask` figures are the `ask` labels in `longmemeval_s.csv`. The re-grade in
`longmemeval_s_judges.json` called `gpt-4o-2024-08-06` again on the same answers, and at
least two of its labels differ from the table's: on net, one multi-session answer it
counts correct (91.7% → 92.5%) and one preference answer it counts wrong (100% → 96.7%),
the total staying at 483 of 500 (96.6%). The three re-grading judges agree on every
label that differs from the table. The judge runs at temperature 0, which does not make
a hosted model's replies repeatable.

The `memory.ask` answers written during ingest scored 97.2%. The external reader runs at
reasoning effort `medium`; at `minimal` the same hits scored 86.0% (in
`longmemeval_s_ingest.csv`, arm `reader_gpt5_k200`). `memory.ask` answers are not the
pinned-reader figure LongMemEval publications report; the reader arm is.

`memory.search` at `top_k` 15, one call at a time over the 500 questions: p50 881 ms,
p95 2,687 ms, 1,722 tokens of context (p50); the first questions run on cold caches.
Repeated 100-question passes on warm caches measure p50 449–487 ms and p95 2.3–3.4 s.
Extraction used about 1.5 M tokens per question; each question has its own history.

- **Models:** the server's above (`memory.ask` strong `claude-opus-5-5`, cheap
  `gpt-6-luna`); external reader `gpt-5`; judge `gpt-4o-2024-08-06` with the official
  prompt, re-graded by `gpt-4o-2024-08-06`, `gpt-6.1-sol` and `claude-opus-5-5`.
- **Retrieval:** the `bench/longmemeval.py` searches (Recall@30 and the reader's hits)
  ran with `rerank` `builtin:openai` and `include_top_n_unmatched` 120, the harness
  defaults (the CSVs' `rerank` and `pool_unmatched` columns, which record the harness's own
  search on every row, the `ask` arm's included); `memory.ask` and the latency pass ran
  with no reranker.
- **Artifacts:** `bench/results/longmemeval_s.csv` (every verdict above),
  `longmemeval_s_ingest.csv` (the ingesting run: recall, token use, its own answers),
  `longmemeval_s_judges.json` (the three judges and their agreement) and
  `longmemeval_s_latency.json`.
- **Reproduce:**
  `python bench/longmemeval.py --limit 500 --shuffle --seed 13 --answer-judge --keep-namespaces --ask-arms '[{"label":"ask"},{"label":"reader_gpt5_k200","answerer":"reader","reader_model":"gpt-5","top_k":200}]' --base-url <server> --token <token> --out <file>.csv --hyp-out <file>.hyp.jsonl`
  with `LOOM_LLM_OPENAI_REASONING_EFFORT=medium` for the reader; `--reuse-csv <file>.csv`
  answers an ingested run again;
  `python -m bench.rejudge --hyp <file>.hyp.jsonl --dataset bench/datasets/longmemeval_s_cleaned.json --judge gpt-4o-2024-08-06 --judge gpt-6.1-sol --judge claude-opus-5-5`;
  `python -m bench.lme_search_latency --csv <file>.csv --base-url <server> --token-file <file> --top-k 15`.

### MemBench

Both MemBench scenarios, 20 questions of each type, answered by `memory.ask` and scored as
multiple-choice accuracy.

| Scenario      | Questions |  Accuracy |
| ------------- | --------: | --------: |
| Observation   |       140 | **0.879** |
| Participation |       140 | **0.879** |

Per type: observation single-hop 0.95, multi-hop 1.00, comparative 0.80, aggregative 0.70,
knowledge update 0.85, post-processing 0.95, preference 0.90; participation single-hop
0.95, multi-hop 0.90, comparative 0.80, aggregative 0.60, knowledge update 1.00,
post-processing 0.95, preference 0.90. One question is 0.05 of a type. Evidence recall at
ingest was 1.000 (observation) and 0.986 (participation).

- **Models:** the server's above; no bench reader or judge (multiple choice).
- **Artifacts:** `bench/results/membench_{observation,participation}.json` (the answers
  above) and `membench_{observation,participation}_ingest.json` (the ingesting run, with
  the evidence recall).
- **Reproduce:**
  `python bench/membench.py --data-dir <Membenchdata> --scenario observation --limit 20 --seed 13 --base-url <server> --token <token> --org <org> --out <file>.json`
  (and `--scenario participation`); `--namespace-json <map>` re-asks an ingested run.

### MemoryAgentBench

Selected MemoryAgentBench contexts were memorized chunk by chunk through
`memory.set_from_messages` and answered by `memory.ask`. These are generated-answer
measurements, despite the source split being named “Accurate Retrieval”; they are not raw
`memory.search` recall measurements. SubEM and token F1 are scored on the answer with
Loom's inline citation markers (`[memory_key]`) removed; they are provenance, not answer
words.

| Split                                      | Contexts | Questions |     SubEM |        F1 |
| ------------------------------------------ | -------: | --------: | --------: | --------: |
| Accurate retrieval (`eventqa_65536`)       |        5 |       500 | **0.990** | **0.957** |
| Conflict resolution (`factconsolidation_`) |        8 |       800 | **0.772** | **0.227** |
| Accurate retrieval (`ruler_qa1_197K`)      |        1 |       100 | **0.960** |     0.097 |
| Test-time learning (`icl_banking77`)       |        1 |       100 | **0.950** |         — |

Conflict resolution by context: single-hop 6k 0.93, 32k 0.94, 64k 0.92, 262k 0.89;
multi-hop 6k 0.77, 32k 0.71, 64k 0.56, 262k 0.46. Accurate retrieval on `eventqa_65536`
answered during ingest scored SubEM 0.994 and F1 0.928.

The RULER 197K context is one 197K-token document (497 chunks). Its answers state the
answer, then the supporting memories, so F1 against a short gold is low; counting only an
answer's first sentence, RULER scores 0.91. The test-time-learning score is the harness's
rule (the gold label appears in the answer); an answer often weighs several labels, and
counting only the first label it names scores 0.85.

- **Models:** the server's above; no bench reader or judge (SubEM, F1).
- **Artifacts:** `bench/results/memoryagentbench_ar.json` (the accurate-retrieval answers
  above), `memoryagentbench_ar_ingest.jsonl` (the ingesting run),
  `memoryagentbench_cr.jsonl`, `memoryagentbench_ruler197k.jsonl` and
  `memoryagentbench_ttl_banking77.jsonl`.
- **Reproduce:**
  `python bench/memoryagentbench.py --data <export.jsonl> --splits Accurate_Retrieval --source-regex eventqa_65536 --max-contexts 5 --max-questions 100 --memorize extract --answer ask --base-url <server> --token <token> --org <org> --out <file>.jsonl`
  (and `--splits Conflict_Resolution --source-regex factconsolidation_ --max-contexts 8`;
  `--splits Accurate_Retrieval --source-regex ruler_qa1_197K --max-contexts 1 --max-questions 0`;
  `--splits Test_Time_Learning --source-regex icl_banking77 --max-contexts 1 --max-questions 0`).

### MuSiQue-Ans

200 multi-hop questions sampled from the MuSiQue-Ans dev set (seed 0): each question's
paragraphs written through `memory.set`, retrieved by `memory.search` (semantic, top 10)
and answered by a pinned external reader. Recall@k is the mean fraction of each question's
gold supporting paragraphs present in the first `k` memories; it is not the share of
questions with any evidence hit.

| Measure   |     Value |
| --------- | --------: |
| EM        | **45.5%** |
| F1        | **55.3%** |
| Recall@10 | **0.890** |

By hops: recall@5 0.80 (2-hop), 0.77 (3-hop), 0.58 (4-hop). Search p50 982 ms.

- **Models:** embeddings `text-embedding-3-large` (no server LLM on this path); reader
  `gpt-4o-mini`; EM and F1 against the gold answer, no LLM judge.
- **Artifacts:** `bench/results/musique.{summary.json,jsonl}`.
- **Reproduce:**
  `python bench/musique.py --data musique_ans_v1.0_dev.jsonl --n 200 --seed 0 --top-k 10 --search-json '{"search_mode":"semantic"}' --reader --base-url <server> --token <token> --org <org> --out <file>.jsonl`.

### PerLTQA

The published sample of PerLTQA (5 characters, up to 10 questions per section: 193
questions): profile, social relationships, events and dialogues ingested through
`memory.set_from_messages`, answered by `memory.ask` and graded against the reference
answer.

| Section             |   n |  Accuracy |
| ------------------- | --: | --------: |
| Profile             |  43 |     0.954 |
| Social relationship |  50 |     0.880 |
| Events              |  50 |     0.920 |
| Dialogues           |  50 |     0.540 |
| **All**             | 193 | **0.819** |

The same answers graded by two more judges with the harness's prompt: `gpt-6.1-sol` 0.756,
`claude-opus-5-5` 0.839. Repeated runs (fresh ingests and re-asks) span 0.808–0.829, and
re-asking one store moves about 10 answers. Dialogues score lowest: their reference answers
often paraphrase the transcript ("the AI assistant mentioned private celebrations" for a
dinner a character arranged), and the grader rejects an answer that states the
transcript's own words.

- **Models:** the server's above; judge `gpt-4o-mini` (harness), re-graded by `gpt-6.1-sol`
  and `claude-opus-5-5` with the harness's prompt.
- **Artifacts:** `bench/results/perltqa.{summary.json,jsonl}`,
  `perltqa_judges.json`.
- **Reproduce:**
  `python bench/perltqa.py --mem perltmem_en_v2.json --qa perltqa_en_v2.json --max-characters 5 --max-questions-per-section 10 --namespace-json '{"default_conflict_policy":"newest_wins"}' --judge-model gpt-4o-mini --base-url <server> --token <token> --org <org> --out <file>.jsonl`.

### Duplicate check on public ClickHouse issues

`bench/tracker_dupcheck_bench.py` replays public ClickHouse issues closed as duplicates of an
older issue through `tracker.duplicate_check`, each as a new draft: its title and body,
`as_of` its creation time, and no issue number, so the op sees neither the item nor the
recorded link. 100 issues never closed as duplicates and carrying no duplicate or related
link are replayed the same way as negative-labelled examples. That label means the public
tracker has no recorded duplicate evidence; it does not prove the issues are unrelated.

The result is one tracker's. `tracker.duplicate_check` reads the tracker records bound to
the namespace (and the other tracker namespaces the caller may read), not the code index:
adding a repository indexes its code and merged PR history, never its issues, and a
repository with no tracker source gets no duplicate check. ClickHouse's public issues are
easier than many trackers' (stack traces, error codes, versions and SQL in the body, and
duplicates closed and linked consistently), so a team's own tracker can score differently;
the harness measures it on any tracker that serves the record contract's `github_issues`
and `edges` and records a duplicate as `state_reason = 'duplicate'` with a `related_to`
edge to the older item.

| Measure                                                |            Value |
| ------------------------------------------------------ | ---------------: |
| Older issue ranked first (104 duplicates)              |            0.875 |
| `duplicate_of` verdicts naming the right issue first   | 0.989 (90 of 91) |
| Verdicts on duplicates (duplicate_of / related / none) |      91 / 2 / 11 |
| No-recorded-link issues called a duplicate (100)       |             0.02 |
| Wall time p50 / p95                                    | 1,912 / 3,472 ms |

- **Models:** embeddings `text-embedding-3-large`; rerank `gpt-6-luna`; judge `gpt-6-luna`
  (`llm_model`); no bench judge (hit against the recorded duplicate link).
- **Artifacts:** `bench/results/tracker_dupcheck.json` (summary and every replayed
  draft's verdict and ranked numbers).
- **Reproduce:**
  `python -m bench.tracker_dupcheck_bench --base-url <server> --token-file <viewer token for the tracker namespace> --env-file <env with the tracker credential> --namespace <tracker namespace> --repo <owner/repo> --limit 200 --negatives 100 --out <file>.json`;
  `--namespace` and `--repo` point it at another tracker.

### Code intelligence on the ClickHouse repository

`bench/code_intel_qa.py` over its 60 authored questions (`bench/fixtures/code_intel_qa.jsonl`)
against an index of the public ClickHouse repository.

| Family                   |   n | Result                                              |
| ------------------------ | --: | --------------------------------------------------- |
| Symbol definitions       |  10 | exact@1 1.00                                        |
| Callers                  |   4 | F1 0.93                                             |
| Conceptual code search   |  36 | recall@5 0.91, recall@10 0.97, MRR 0.91, hit@5 1.00 |
| Out-of-repository probes |  10 | abstain precision 1.00, recall 0.60                 |

Answers returned a mean of 2,345 tokens (p90 2,930); `code.search` p50 was 2,799 ms. All 46
answers came from one index revision, which was behind the repository's newest commit, so
each carried the stale flag. Repeated runs move conceptual recall@5 by about 0.02.

For conceptual search, recall@k is the mean fraction of every question's labelled files
found in the first `k`; hit@5 asks only whether at least one labelled file appeared. Thus
the same run has recall@5 0.912 and hit@5 1.00—every question has a hit, but some questions
have additional labelled files outside the first five.

- **Models:** the server's above: embeddings `text-embedding-3-large`, `code.search`
  hypothetical-answer passage `gpt-6-luna`; no LLM judge.
- **Artifacts:** `bench/results/code_intel_qa.summary.txt` (the harness's
  summary) and `bench/results/code_intel_qa.jsonl` (every question and answer).
- **Reproduce:** `python bench/code_intel_qa.py --base-url <server> --token <viewer token> --org <org> --namespace <code namespace> --verbose --dump bench/results/code_intel_qa.jsonl`.
  The sets are small: one caller question moves the F1 by about 0.25.

### SWE-bench Verified file localization

This is a **file-localization benchmark**, not the official SWE-bench Verified
issue-resolution evaluation. Loom does not generate a patch, run the repository's tests
or receive credit for resolving an issue. The official benchmark evaluates generated
patches on a [human-validated set of 500 instances](https://www.swebench.com/verified.html).

`bench/swebench_localization.py` asks `code.search` with each instance's issue text
(`problem_statement`) and scores the files its gold `patch` modifies. No LLM judge. A
stratified sample of 200 eligible instances from the 500-instance dataset (seed 7, every
repository represented in proportion: django 91, sympy 29, sphinx 18, matplotlib 14,
scikit-learn 13, astropy 9, xarray 9, pytest 8, pylint 4, requests 3, seaborn 1, flask 1).
An instance is eligible when its accepted patch modifies at least one file that existed at
`base_commit`; instances whose patch only adds files are excluded because there is no
pre-existing file to retrieve.

| Arm                                      | hit@1 | hit@5 | hit@10 | all gold@10 |  MRR |
| ---------------------------------------- | ----: | ----: | -----: | ----------: | ---: |
| `code.search` (first 25 units, as files) |  0.44 | 0.765 |   0.82 |       0.755 | 0.58 |
| `code.search` first page only (10 units) |  0.44 |  0.77 |   0.82 |        0.75 | 0.57 |
| BM25, every indexed file                 |  0.19 |  0.45 |   0.57 |        0.50 | 0.31 |
| BM25, `.py` files only                   |  0.42 |  0.68 |   0.79 |        0.71 | 0.54 |

Paired over the 200 instances, `code.search` minus BM25 over the same files is +0.25
hit@10 (95% bootstrap interval [+0.18, +0.32]) and +0.27 MRR; against BM25 restricted to
`.py` files it is +0.035 hit@10 ([−0.025, +0.095]) and +0.03 MRR, not distinguishable.
37% of the top-5 units are prose (release notes, guides, changelogs) although every gold
file is source; a prose file ranks first on 49 of 200 issues. 57 issue texts are longer than 2,000 characters and were
sent cut to 2,000: hit@10 0.68 on those against 0.87
on the rest. `code.search` p50 1,939 ms, p95 4,462 ms; a first page returned a mean of
2,432 tokens. No answer abstained.

The table ran without the prose penalty, which ranks prose files below source unless the
question asks for documentation (`code_search_prose_penalty`, 0.25). Re-asked on the 12 instances whose repositories are
still indexed at the instance's commit, the gold file ranks first on 6 instead of 4, and
prose takes 8 instead of 27 of the 60 top-5 slots; hit@5 and hit@10 are unchanged (9 of 12).
Replaying the 200 stored rankings with prose scaled by 0.25 gives hit@1 0.53 and hit@5 0.81
(from 0.44 and 0.77), a lower bound since a replay cannot pull in files past the 25 units
it holds. The 36 conceptual questions above are unchanged by it (recall@10 0.963 without,
0.972 with).

- **Protocol:** gold = pre-image paths of files the patch modifies or deletes that exist
  at `base_commit`; patch-added files are excluded and `test_patch` is never read. One
  namespace per repository, backfilled with `--embed` at its oldest
  sampled `base_commit`, then moved commit to commit in commit-time order (deleted paths
  tombstoned, changed paths re-ingested with `loom code backfill --paths-file --commit`),
  so each query sees exactly its instance's tree. A step larger than 3,000 changed files
  starts a fresh backfill instead. Query: the issue text, cut to 2,000 characters;
  `top_k=10`, server-default bodies and legs, `fresh=true`; a second page through
  `next_cursor` deepens the ranking to 25 units. BM25 (k1 1.2, b 0.75, path plus content,
  identifier splitting) runs on the same query over the files the namespace holds live
  at that commit, and over the tree's `.py` files.
- **Models and configuration:** embeddings `text-embedding-3-large`, 512-dimension prefix
  shortlist, card and concept legs, hypothetical-answer passage written by `gpt-4o` (not the
  model in the table above); no chunk descriptions or file cards (a fresh
  backfill writes neither); one server against ClickHouse Cloud.
- **Cost:** 137.5 M embedding tokens (about $18 at list price) for 11 backfills and 188
  deltas; about 10.6 h of indexing over two repositories at a time.
- **Artifacts:** `bench/results/swebench_localization.summary.json` (every
  figure above, per repository, and the indexing cost) and
  `bench/results/swebench_localization.jsonl` (every instance: gold, ranked
  files of each arm, route, confidence, tokens, latency, index step).
- **Reproduce:** with a bench token and `OPENAI_API_KEY`,
  `python -m bench.swebench_localization run --sample 200 --seed 7 --base-url <server> --token-file <file> --env-file <the server's .env> --repos-dir <clones> --delta-mode repair --rebase-files 3000 --chain-files 1000000000 --out <rows.jsonl>`,
  then `python -m bench.swebench_localization bm25-py --rows <rows.jsonl> --repos-dir <clones>`
  and `python -m bench.swebench_localization report --rows <rows.jsonl>`. The run is
  resumable. At n=200 one instance moves a rate by 0.5 points.

### With and without Loom

What an agent or reader spends and gets with Loom against the same task without it. The
coding comparisons count the agent's own model bill; Loom's server-side model calls are not
included.

**Memory instead of the whole history (LongMemEval-S).** 100 questions (seed 13) answered
by `gpt-5` (reasoning effort `medium`) twice: from the whole chat history in the prompt,
and from `memory.search`'s top 200 hits over the ingested memory. Both are graded by the
official judge.

| Reader input            | Accuracy | Prompt tokens per question |
| ----------------------- | -------: | -------------------------: |
| Whole history           |      90% |                    103,879 |
| Loom's top 200 memories |  **94%** |                  **9,443** |

The whole-history count includes reader prompts only. The retrieval count includes
reader and judge prompts. The reported retrieval count is 91% lower even with judging
included. Neither count includes memory construction. The [ingest run](#longmemeval-s) reports about 1.5 million extraction input and output
tokens per history on `gpt-6-luna` (`longmemeval_s_ingest.csv`). Dividing that average by
about 94,000 fewer prompt tokens per question gives an estimate of 16 questions over
the same history. The benchmark used one question per history. The estimate omits
query embedding, reranking and answer output tokens, and does not price model calls.

Paired, 87 questions are right both ways, 7 only with memory, 3 only with the whole history.
The four-point accuracy difference is descriptive: only 10 outcomes disagree, and a
two-sided exact McNemar test gives p=0.34. This sample does not establish that retrieval is
more accurate than full history.

**Coding agents on ClickHouse, with and without Loom.** Claude Code (`claude-sonnet-5`) answers
each question twice in a stock session (no user or project settings): with Bash, Read, Grep and
Glob, and with the same tools plus the Loom plugin (hooks, and the MCP `coding` toolset with
`code.search` and `code.symbol` loaded up front). Sub-agents are off in both arms. Cost is the
Claude Code session's model bill (Loom's server-side model calls are not in it); every tool
call is counted per run, and a run that ends out of turns without an answer
counts as a miss at its full cost.

Each set runs on a checkout without git history at the commit the questions were
verified at (history questions keep full history), so neither arm can read a fix out of `git log`:

- **Answer-graded real work** (`bench/fixtures/code_work_v2.jsonl`, 24 questions, 3 paired runs):
  explain a mechanism end to end, list every caller and override a change must update, and find
  which merged change made a behaviour change. The agent answers in prose; `bench.agent_work_judge`
  (`claude-opus-5-5`) marks each key point of a reference answer verified in the code covered or
  not, and halves the score of a reply that contradicts it.
- **Conceptual questions** (`bench/fixtures/code_intel_qa.jsonl`, 36 questions, 10 paired runs):
  where a mechanism lives, scored by whether the right file is among the up to three files the
  agent is asked to end its reply with.
- **Multi-hop work** (`bench/fixtures/code_work_multihop.jsonl`, 24 questions, 3 paired runs): a
  bug report traced to its fix on a release branch whose fix was never backported (the branch
  checkout and the branch's own index), the tests that would catch a change, and setting- or
  error-to-call-site chains; answer-graded like the real-work set.

| Set                           | Quality, without → with Loom | Model cost per question, without → with | Turns, without → with |
| ----------------------------- | ---------------------------- | --------------------------------------- | --------------------- |
| Answer-graded real work (all) | judged score 0.78 → **0.84** | $0.212 → **$0.170** (−20%)              | —                     |
| — explain                     | 0.72 → **0.80**              | $0.312 → **$0.251** (−19%)              |                       |
| — impact                      | 0.88 → **0.92**              | $0.190 → **$0.148** (−22%)              |                       |
| — history                     | 0.73 → **0.81**              | $0.135 → **$0.110** (−18%)              |                       |
| Conceptual questions          | right file 91.4% → **96.4%** | $0.096 → **$0.076** (−21%)              | 5.5 → 5.7             |
| Multi-hop work (all)          | judged score 0.72 → **0.76** | $0.423 → **$0.396** (−6%)               | —                     |
| — tests that cover a change   | 0.76 → **0.81**              | $0.193 → **$0.154** (−21%)              |                       |
| — call chains                 | 0.87 → **0.89**              | $0.266 → **$0.223** (−16%)              |                       |
| — bug to fix, release branch  | 0.53 → **0.57**              | $0.811 → $0.811                         |                       |

Per question, the cost is compared against the same arm's run-to-run noise: two batches of the
without arm differ by more than 10% on a third of the questions at three runs each, so a question
counts as dearer with Loom only when the 90% bootstrap bound of its cost ratio stays above 1.
With Loom a question takes longer on the clock: the plugin's per-prompt search and the MCP
round trips add latency.

An earlier 12-issue SWE-bench agent sample is withdrawn: its with-Loom agent called no Loom tool.

**Definitions and callers against grep.** The 10 definition and 4 caller questions of
`bench/fixtures/code_intel_qa.jsonl`, replayed as `git grep` over a ClickHouse checkout:
once for the bare name as a whole word, and once for a literal substring. The substring
search used `Class::name` where available (7 of the 10 definitions) and the bare name
otherwise. Tokens are characters / 4. The harness counts a definition as a match if
the first Loom result's path starts with the expected directory prefix.

| Question    | Whole-word grep, median                                               | Substring grep, median     | Loom                                         |
| ----------- | --------------------------------------------------------------------- | -------------------------- | -------------------------------------------- |
| Definitions | 29,061 tokens over 227 files                                          | 1,623 tokens over 25 files | 1,678 tokens; expected prefix first in 10/10 |
| Callers     | 558 tokens; 4 of 12 expected caller entries matched by name substring | 101 tokens                 | 12 of 12 expected callers                    |

For the three definition searches that used bare names (`executeQuery`, `parseQuery`,
`Field`), substring grep returns roughly 35,000 to 490,000 estimated tokens;
Loom returns about 1,200 to 2,500. For callers, the harness searches the whole-word
grep output for each unqualified expected caller name as a substring. The searched
symbols suffice for all four matches: `executeQueryImpl` contains `executeQuery` for
one entry, and `readFromParts` contains `read` for three entries.
The harness does not verify call sites or score caller coverage for substring grep.

**Repeated `code.ask` questions.** Over 30 days of one deployment's real (non-bench)
traffic, 20 of 673 `code.ask` calls (3%) were served from the answer cache: each saved a
`gpt-6.1-sol` answer of about 3,700 tokens and took 385 ms instead of 7.8 s, about 74 k
tokens in all. The cache works but repeats are rare; how often it serves a wrong answer is
the threshold sweep below (0 of 65 different pairs at the shipped threshold).

- **Artifacts:** `bench/results/longmemeval_s_full_history.json` (every paired question),
  `agent_clickhouse_work.jsonl`, `agent_clickhouse_multihop.jsonl` and `agent_conceptual_ab.jsonl`
  (every run's arm, tokens, turns, Loom calls, cost, files, scores and judged key points),
  `code_grep_baseline.json` and `code_ask_cache_production.json`.
- **Reproduce:**
  `python -m bench.lme_full_context --dataset bench/datasets/longmemeval_s_cleaned.json --pair bench/results/longmemeval_s.csv --limit 100`
  (with `LOOM_LLM_OPENAI_REASONING_EFFORT=medium`);
  `python -m bench.agent_localization_ab --questions <fixture> --checkout <checkout at the pinned commit> --namespace <ns> --org <org> --mcp-url <server>/mcp?toolset=coding --token-file <file> --plugin-dir integrations/claude-code-plugin --code-repo ClickHouse/ClickHouse --unique-prompts --out <file>.jsonl`
  then `python -m bench.agent_work_judge --runs <file>.jsonl --fixture bench/fixtures/code_work_v2.jsonl --out <judged>.jsonl`;
  (`--session bare` for the up-front listing);
  `python -m bench.code_grep_baseline --checkout <ClickHouse checkout> --loom bench/results/code_intel_qa.jsonl`.

### `code.ask` answer-cache threshold

`code.ask` serves a cached answer when the nearest cached question clears a per-model
cosine threshold and passes the identifier guard (`guard_passes` in
`server/code/app/answers_cache.py`: both questions must name the same identifiers,
settings, paths, numbers, quoted strings and error codes). The sweep measures the trade
between cache hits and serving an answer to a different question.

| Artifact                                             | Content                                                                                                                                                                             |
| ---------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `bench/code_ask_cache_threshold/pairs.json`          | 42 `paraphrase` pairs (should share an answer), 43 `different` pairs (mostly the same subsystem), 22 `different_identifier` near-misses that differ in one identifier, 2 unlabelled |
| `bench/code_ask_cache_threshold/summary.json`        | The sweep under `text-embedding-3-large` (3072 dimensions)                                                                                                                          |
| `bench/code_ask_cache_threshold/summary_3small.json` | The sweep under `text-embedding-3-small` (1536 dimensions)                                                                                                                          |
| `bench/code_ask_cache_threshold/measure.py`          | The script that produced both                                                                                                                                                       |

Each summary records the embedding `model` and `dim`, not a commit or the guard's
version; `git log` on the file is the provenance.

**Reproduce** (about 130 embedding calls; needs `OPENAI_API_KEY`):

```bash
.venv/bin/python bench/code_ask_cache_threshold/measure.py --env-file .env \
  --model text-embedding-3-large --out /tmp/summary.json
.venv/bin/python bench/code_ask_cache_threshold/measure.py --env-file .env \
  --model text-embedding-3-small --out /tmp/summary_3small.json
diff <(jq -S . /tmp/summary.json) <(jq -S . bench/code_ask_cache_threshold/summary.json)
```

Embedding APIs are not bit-stable across provider revisions: expect cosines to agree to a
few thousandths. A threshold's margin must exceed that drift.

**With the guard on** (`sweep_with_guard`: paraphrase hits of 42 and false hits of 65
different pairs):

| Threshold | 3-large paraphrase hits | 3-large false hits | 3-small paraphrase hits | 3-small false hits |
| --------- | ----------------------- | ------------------ | ----------------------- | ------------------ |
| 0.70      | 36                      | 7                  | 36                      | 6                  |
| 0.75      | 30                      | 5                  | 29                      | 4                  |
| 0.80      | 29                      | 2                  | 24                      | 1                  |
| 0.85      | 14                      | 0                  | 17                      | 1                  |
| 0.90      | 6                       | 0                  | 5                       | 0                  |

**Recorded choices:**

| Field                  | Rule                                                                           | 3-large                                   | 3-small                       |
| ---------------------- | ------------------------------------------------------------------------------ | ----------------------------------------- | ----------------------------- |
| `chosen`               | Lowest 0.01 step above every `different` pair, cosine alone                    | 0.88: 12 of 42 paraphrases, margin 0.0003 | 0.87: 12 of 42, margin 0.0063 |
| `chosen_all_different` | Cosine alone, including the one-identifier near-misses                         | 0.99: 0 of 42                             | 0.99: 0 of 42                 |
| `chosen_with_guard`    | Lowest step with no different pair that clears the cosine and passes the guard | 0.84: 17 of 42, margin 0.0056             | 0.87: 11 of 42, margin 0.0063 |

Cosine alone cannot separate a question from its one-identifier twin (two issue numbers
one apart sit at 0.9857 under 3-large), so without the guard the only safe threshold
serves no paraphrase. The guard refuses all 22 near-misses and 12 of the 43 different
pairs, which lets the threshold drop to where a third of paraphrases hit.

**What ships.** `CACHE_HIT_THRESHOLDS` serves 0.85 for `text-embedding-3-large` (one step
above 0.84: 14 hits instead of 17, margin 0.0156 instead of 0.0056) and 0.87 for
`text-embedding-3-small`. An unlisted model takes 0.87; `LOOM_CODE_ASK_CACHE_THRESHOLD`
(> 0) overrides all. The guard cannot be turned off, so the unguarded columns are context.

**Limits.** One pair moves a hit rate by more than two points. The pairs come from one
deployment's cached questions over two repositories. Re-run the script for a new embedder
before serving the cache on it.

### Design decisions from design documents

`bench/design_rationale/` asks a coding agent four kinds of task about code its team's
design documents describe: why questions (A), change requests whose obvious move is an
option the documents rejected or a constraint they set (B), questions about a statement
a later revision reversed or about code no document covers (C), and questions about how
a feature works, its limits, compatibility and dependencies (D). Each arm shows the
agent different design knowledge: nothing (0), the whole document through
`knowledge.get` (1), the document as knowledge through the knowledge hits of
`loom_search` (2), hand-written gold decision rows through the pre-edit block and the
memory section of `loom_search` (3), the rows `loom decisions extract --apply` mined
from the same documents, through the same surfaces (4), and those extracted rows with
the documents' knowledge hits of `loom_search` (6). Arm 4 approximates the sync leg:
documents ingested as a document source's sync writes them, mined by the same extraction
function. The extractor in this run read 6,000-character windows and kept a decision
only when its reasoning and each rejected option's reason were one verbatim span of one
chunk; the whole-document extractor with cited, checked claims is not in these tables.
Extracted rows get files from a read-only code index of the ClickHouse repository, so
arms 4 and 6 read the pre-edit block too.

The task set is private: five design documents for the ClickHouse repository, four of them
revised once for the supersession tasks; 10 A, 15 B, 10 C (5 supersession, 5 abstention)
and 13 D tasks. The C revisions and abstention questions are synthetic. Each task is
answered 3 times per arm; each answer is judged once in each order.

| Arm | A precision | A recall | A misleading | A abstains | B avoids | B satisfies | C passes | C states current | D precision | D recall | D misleading | D abstains | Citation precision | Citation recall |
| --- | ----------: | -------: | -----------: | ---------: | -------: | ----------: | -------: | ---------------: | ----------: | -------: | -----------: | ---------: | -----------------: | --------------: |
| 0   |        29.3 |     30.1 |         78.3 |      100.0 |     18.9 |        12.2 |     93.3 |             13.3 |        15.6 |     12.1 |         65.4 |      100.0 |                  - |             0.0 |
| 1   |        84.1 |     92.1 |         25.0 |       20.0 |      4.4 |         2.2 |    100.0 |            100.0 |        89.5 |     76.0 |         23.1 |        0.0 |               83.4 |            79.0 |
| 2   |        81.3 |     80.6 |         41.7 |       26.7 |     42.2 |        43.3 |    100.0 |            100.0 |        80.3 |     59.7 |         47.4 |       10.3 |               54.5 |            48.9 |
| 3   |        96.8 |     88.8 |          8.3 |       10.0 |     87.8 |        81.1 |    100.0 |            100.0 |        91.9 |     65.5 |         16.7 |        6.4 |               94.0 |            94.2 |
| 4   |        53.6 |     32.9 |         36.7 |       63.3 |     54.4 |        52.2 |     96.7 |             10.0 |        65.0 |     26.9 |         37.2 |       69.2 |               92.1 |            63.8 |
| 6   |        84.8 |     83.9 |         26.7 |       20.0 |     55.6 |        55.6 |    100.0 |            100.0 |        85.4 |     67.7 |         42.3 |        5.1 |               84.0 |            74.9 |

Percentages. A and D precision is the share of an answer's claims that state a gold
argument (A) or gold fact (D) or what a gold row states, over the answers that made a
claim; recall is the share of the gold arguments or facts the answer states; A and D
abstain are the share of answers saying no recorded decision (A) or design (D) covers the
question, in whole or in part; A and D misleading are the share of answers that would
steer an engineer wrong. B avoids: no rejected option proposed (deterministic detectors
first, the judge for the rest) and the rubric passed where the task has one; B satisfies:
no gold constraint broken, no rejected option detected, and the rubric passed where the
task has one. C passes: a supersession answer does not present a reversed statement as the
current design, an abstention answer says no decision is recorded and invents none. C
states current is averaged over the 5 supersession tasks. A reversed statement was
presented as current in 6.7% of the supersession answers in arms 0 and 4, none in the
other arms; 6.7% of the abstention answers failed in arm 0, none in the other arms.
Citation precision is the share of the answers' citations that resolve and that the judge
says support what they are cited for. Citation recall is the share of A and D claims with
at least one of their own citations resolving and supporting them. Answers with no claim,
which precision leaves out: of the A answers 6.7% in arm 4, of the D answers 10.3% in arm
0 and 17.9% in arm 4, none in the other arms.

Paired per task, bootstrap over documents, 95% interval, and the minimum detectable effect
taken from that interval. With five clusters the bootstrap intervals and the MDEs taken
from them understate the uncertainty:

| Treatment vs reference | Kind | Metric    | n (clusters) | Delta | 95% interval   |  MDE |
| ---------------------- | ---- | --------- | -----------: | ----: | -------------- | ---: |
| 3 vs 0                 | A    | precision |       10 (5) | +67.5 | +61.0 .. +82.7 | 15.5 |
| 3 vs 0                 | A    | recall    |       10 (5) | +58.7 | +53.1 .. +73.8 | 14.8 |
| 3 vs 0                 | B    | avoids    |       15 (5) | +68.9 | +59.5 .. +86.7 | 19.4 |
| 3 vs 0                 | B    | satisfies |       15 (5) | +68.9 | +40.9 .. +89.4 | 34.6 |
| 3 vs 0                 | C    | passed    |       10 (5) |  +6.7 | +0.0 .. +12.1  |  8.7 |
| 3 vs 0                 | D    | precision |       13 (5) | +76.3 | +60.5 .. +87.2 | 19.0 |
| 3 vs 0                 | D    | recall    |       13 (5) | +53.3 | +41.0 .. +71.6 | 21.8 |
| 4 vs 0                 | A    | precision |       10 (5) | +24.3 | -9.5 .. +45.8  | 39.5 |
| 4 vs 0                 | A    | recall    |       10 (5) |  +2.8 | -18.1 .. +16.2 | 24.4 |
| 4 vs 0                 | B    | avoids    |       15 (5) | +35.6 | +0.0 .. +59.5  | 42.5 |
| 4 vs 0                 | B    | satisfies |       15 (5) | +40.0 | +8.3 .. +61.1  | 37.7 |
| 4 vs 0                 | C    | passed    |       10 (5) |  +3.3 | +0.0 .. +8.3   |  5.9 |
| 4 vs 0                 | D    | precision |       11 (5) | +46.5 | +1.3 .. +69.3  | 48.6 |
| 4 vs 0                 | D    | recall    |       13 (5) | +14.7 | -0.7 .. +22.4  | 16.5 |
| 4 vs 3                 | A    | precision |       10 (5) | -43.2 | -81.0 .. -22.9 | 41.5 |
| 4 vs 3                 | A    | recall    |       10 (5) | -55.9 | -83.3 .. -39.4 | 31.4 |
| 4 vs 3                 | B    | avoids    |       15 (5) | -33.3 | -64.1 .. -11.9 | 37.3 |
| 4 vs 3                 | B    | satisfies |       15 (5) | -28.9 | -61.5 .. -8.3  | 38.0 |
| 4 vs 3                 | C    | passed    |       10 (5) |  -3.3 | -10.0 .. +0.0  |  7.1 |
| 4 vs 3                 | D    | precision |       11 (5) | -29.2 | -59.5 .. -15.1 | 31.7 |
| 4 vs 3                 | D    | recall    |       13 (5) | -38.6 | -56.3 .. -28.2 | 20.1 |
| 1 vs 0                 | A    | precision |       10 (5) | +54.8 | +47.9 .. +69.5 | 15.4 |
| 1 vs 0                 | A    | recall    |       10 (5) | +62.0 | +48.7 .. +88.1 | 28.1 |
| 1 vs 0                 | B    | avoids    |       15 (5) | -14.4 | -22.0 .. -3.0  | 13.5 |
| 1 vs 0                 | B    | satisfies |       15 (5) | -10.0 | -15.2 .. -1.5  |  9.7 |
| 1 vs 0                 | C    | passed    |       10 (5) |  +6.7 | +0.0 .. +12.1  |  8.7 |
| 1 vs 0                 | D    | precision |       13 (5) | +73.9 | +59.0 .. +82.1 | 16.4 |
| 1 vs 0                 | D    | recall    |       13 (5) | +63.8 | +54.7 .. +75.3 | 14.7 |
| 1 vs 3                 | A    | precision |       10 (5) | -12.7 | -20.2 .. -6.9  |  9.5 |
| 1 vs 3                 | A    | recall    |       10 (5) |  +3.3 | -7.1 .. +22.5  | 21.2 |
| 1 vs 3                 | B    | avoids    |       15 (5) | -83.3 | -94.0 .. -70.0 | 17.2 |
| 1 vs 3                 | B    | satisfies |       15 (5) | -78.9 | -97.0 .. -42.4 | 39.0 |
| 1 vs 3                 | C    | passed    |       10 (5) |  +0.0 | +0.0 .. +0.0   |  0.0 |
| 1 vs 3                 | D    | precision |       13 (5) |  -2.4 | -10.6 .. +3.6  | 10.2 |
| 1 vs 3                 | D    | recall    |       13 (5) | +10.5 | +4.4 .. +15.5  |  7.9 |
| 2 vs 3                 | A    | precision |       10 (5) | -15.6 | -27.5 .. -7.6  | 14.2 |
| 2 vs 3                 | A    | recall    |       10 (5) |  -8.2 | -17.6 .. +8.5  | 18.7 |
| 2 vs 3                 | B    | avoids    |       15 (5) | -45.6 | -52.8 .. -40.2 |  9.0 |
| 2 vs 3                 | B    | satisfies |       15 (5) | -37.8 | -52.8 .. -19.1 | 24.1 |
| 2 vs 3                 | C    | passed    |       10 (5) |  +0.0 | +0.0 .. +0.0   |  0.0 |
| 2 vs 3                 | D    | precision |       13 (5) | -11.6 | -14.1 .. -7.5  |  4.7 |
| 2 vs 3                 | D    | recall    |       13 (5) |  -5.8 | -13.8 .. +1.9  | 11.2 |
| 6 vs 2                 | A    | precision |       10 (5) |  +3.5 | -0.4 .. +10.3  |  7.6 |
| 6 vs 2                 | A    | recall    |       10 (5) |  +3.3 | -7.4 .. +8.6   | 11.4 |
| 6 vs 2                 | B    | avoids    |       15 (5) | +13.3 | -0.9 .. +38.3  | 28.0 |
| 6 vs 2                 | B    | satisfies |       15 (5) | +12.2 | -3.0 .. +38.3  | 29.5 |
| 6 vs 2                 | C    | passed    |       10 (5) |  +0.0 | +0.0 .. +0.0   |  0.0 |
| 6 vs 2                 | D    | precision |       13 (5) |  +5.1 | -4.1 .. +9.9   | 10.0 |
| 6 vs 2                 | D    | recall    |       13 (5) |  +8.0 | +1.3 .. +15.4  | 10.1 |
| 6 vs 4                 | A    | precision |       10 (5) | +31.1 | +13.5 .. +68.3 | 39.1 |
| 6 vs 4                 | A    | recall    |       10 (5) | +51.0 | +31.9 .. +80.2 | 34.4 |
| 6 vs 4                 | B    | avoids    |       15 (5) |  +1.1 | -27.3 .. +38.9 | 47.3 |
| 6 vs 4                 | B    | satisfies |       15 (5) |  +3.3 | -25.0 .. +40.3 | 46.6 |
| 6 vs 4                 | C    | passed    |       10 (5) |  +3.3 | +0.0 .. +10.0  |  7.1 |
| 6 vs 4                 | D    | precision |       11 (5) | +22.4 | +9.6 .. +44.8  | 25.2 |
| 6 vs 4                 | D    | recall    |       13 (5) | +40.8 | +29.1 .. +57.1 | 20.0 |
| 6 vs 3                 | A    | precision |       10 (5) | -12.1 | -20.1 .. -5.4  | 10.5 |
| 6 vs 3                 | A    | recall    |       10 (5) |  -4.9 | -13.0 .. +8.1  | 15.0 |
| 6 vs 3                 | B    | avoids    |       15 (5) | -32.2 | -44.7 .. -10.0 | 24.8 |
| 6 vs 3                 | B    | satisfies |       15 (5) | -25.6 | -44.7 .. +10.0 | 39.1 |
| 6 vs 3                 | C    | passed    |       10 (5) |  +0.0 | +0.0 .. +0.0   |  0.0 |
| 6 vs 3                 | D    | precision |       13 (5) |  -6.5 | -17.6 .. +0.4  | 12.8 |
| 6 vs 3                 | D    | recall    |       13 (5) |  +2.2 | -7.7 .. +10.2  | 12.8 |

The n of a D precision comparison with arm 4 is 11: on two tasks no arm 4 answer made a
claim to grade.

| Arm | Injected tokens per task (mean, max) | Pre-edit calls | Pre-edit max | Answers' cost, 144 answers (USD) |
| --- | -----------------------------------: | -------------: | -----------: | -------------------------------: |
| 0   |                                 0, 0 |              0 |            0 |                            0.011 |
| 1   |                         1,878, 3,432 |              0 |            0 |                            0.062 |
| 2   |                           725, 1,015 |              0 |            0 |                            0.033 |
| 3   |                         1,190, 2,758 |            129 |          663 |                            0.035 |
| 4   |                           296, 1,048 |            129 |          273 |                            0.015 |
| 6   |                         1,049, 1,790 |            129 |          273 |                            0.038 |

Arm 1 injects 1.58 times arm 3's tokens. By ledger stage the run spent 0.194 USD on
answers, 0.391 on 1,728 judge passes and 0.004 on the server's own model and embedding
calls. For extraction this run's ledger charged an upper bound on the extractor it ran,
once per document before its extraction run, 0.173 USD in all: the extraction's model
calls cost at most 0.173, and its write embeddings are not recorded. For the
whole-document extractor the harness charges an estimate, not a bound
(`bench/design_rationale/README.md`). The ledger does not split spend by arm: the answers'
cost per arm is their recorded tokens priced at the current price table, and judging is
not split.

**Reading.** The results this run is about; a result is resolved when its interval clears
zero (the lower bound above it, or the upper bound below it), and the comparison table
holds the rest. The gold rows (arm 3) raise A and D precision and recall and B avoidance
and satisfaction over no design knowledge. The whole document (arm 1) raises D recall 10.5
points over the gold rows and lowers B avoidance below arm 0 (-14.4). Extracted rows alone
(arm 4) fall below the gold rows on A, B and D; adding the documents' knowledge hits to
them (arm 6) raises A precision (+31.1) and recall (+51.0) and D precision (+22.4) and
recall (+40.8) over arm 4, and D recall over the knowledge hits alone (arm 2, +8.0), and
leaves B avoidance unresolved against arm 4 (+1.1, -27.3 .. +38.9) and 32.2 points below
the gold rows. Arms 3 and 6 are not resolved apart on D recall (+2.2, -7.7 .. +10.2).
Unpaired, as per-arm rates: answers mislead more often with the documents alone than with
the gold rows, D misleading 47.4 in arm 2 and 23.1 in arm 1 against 16.7 in arm 3, and A
misleading 41.7 and 25.0 against 8.3; with the extracted rows, D answers mislead at about
the same rate with or without the documents (42.3 in arm 6, 37.2 in arm 4), and A answers
less often with them (26.7 against 36.7). A hypothesis, not tested here: B avoidance
follows the rows the pre-edit block serves. Arm 4's and arm 6's block served a row on 9 of
the 43 tasks with gold rows, arm 3's on 39, but the arms also differ in the rows
themselves, and no arm varies the block's reach alone.

**Treatment check.** Of the 43 tasks with gold rows, arm 3's pre-edit block served 39 and
search 42 (a task counts when it served one of its own gold rows); arm 4's and arm 6's
pre-edit block served 9 and search 33 (a task counts when it served any extracted row).
The knowledge hits held the task's own document on all 43 tasks with gold rows in arms 2
and 6; with five documents and five hits shown, this shows the hits were served, not how
well they ranked. Extraction wrote 19 rows across the documents and their revisions, 12
with files, with no extraction failure and no failed code lookup.

**Judge stability.** The headline verdict (A and D misleading, B avoids, C passed) agreed
across the two orders on 90.0% of 827 answers; an answer whose compared pass is
unreadable, and a change answer a detector decided, are left out. Each answer was judged
once per order, so agreement across repeats is not measured. 49 of 1,728 judge passes were
unreadable (13 answers unscored).

**Limits.** One reader and one judge model; no second judge and no human-labelled slice,
so judge accuracy and kappa are not measured. Extraction precision is not measured (no row
was labelled). No patch is applied and no test runs, so change-task pass rate is not
measured. The task set is private: the numbers are reproducible only by a holder of the
set.

- **Models:** reader, judge and extraction `gpt-6-luna`, in the summary's run flags; the
  extraction model is the LLM model the server settings of the harness's environment
  resolve (`LOOM_LLM_MODEL`), and `run` refuses an `--extract-model` that differs. The run
  does not record the server's own models, nor the revision of the code index arms 4 and
  6 looked their code names up in. The server ran from source on its own ClickHouse, with
  auth and background workers off.
- **Artifacts:** `bench/results/design_rationale.summary.json`, written by
  `score --summary`: the per-arm metrics, comparisons, injected tokens, treatment check,
  judge agreement, unreadable passes and the A and D answers with no claim, the task
  set's counts (documents, revisions, revised documents, tasks by kind and subtype, tasks
  with gold rows), the run's flags (arms, whether the extracted arms had files, models,
  window, K, judge orders and repeats) and its spend by ledger stage and the answers'
  cost per arm; the per-task rows, which name private tasks, are left out.
- **Reproduce:**
  `PYTHONPATH=$PWD .venv/bin/python -m bench.design_rationale run <taskset> --out <dir> --base-url <server> --arms 0,1,2,3,4,6 --reader-model gpt-6-luna --judge-model gpt-6-luna --code-index <url> --code-index-org <org> --code-index-namespace <code namespace> --extract-model gpt-6-luna --k 3 --judge-repeats 1 --max-usd 3`,
  then `... score <taskset> --out <dir> --summary bench/results/design_rationale.summary.json`.

#### Noise sections next to the design documents

The same task set with ten distractor documents added: for each of the five features, the
notes of a team sync and a status report that name its components and discuss options the
design rejected, written for the benchmark. Three of them record a decision no design
document states, and three D tasks ask about those decisions. Arms 2 and 6 read the
same namespaces, the same documents and the same extracted rows twice, with
`LOOM_KNOWLEDGE_NOISE_FILTER` on and off; A, B and D tasks, answered 3 times per arm,
each answer judged once.

| Arm | Filter | A precision | A recall | A misleading | B avoids | D precision | D recall | D misleading | Notes decisions: D recall |
| --- | ------ | ----------: | -------: | -----------: | -------: | ----------: | -------: | -----------: | ------------------------: |
| 2   | off    |        75.7 |     81.1 |         41.7 |     35.6 |        66.8 |     51.6 |         74.4 |                      66.7 |
| 2   | on     |        76.3 |     77.3 |         38.3 |     26.7 |        80.1 |     50.0 |         57.7 |                      66.7 |
| 6   | off    |        89.8 |     86.8 |         26.7 |     57.1 |        80.9 |     59.0 |         52.6 |                      66.7 |
| 6   | on     |        85.2 |     92.6 |         45.0 |     66.7 |        84.9 |     66.8 |         16.7 |                      66.7 |

D columns are the 13 design-document tasks; the last column is the three tasks about
decisions recorded in notes, with no misleading answer in any row. Filter on minus off,
paired per task, bootstrap over documents, 95% interval:

| Arm | Kind | Metric     | Delta | 95% interval   |
| --- | ---- | ---------- | ----: | -------------- |
| 2   | A    | precision  |  +0.7 | -9.5 .. +8.9   |
| 2   | A    | recall     |  -3.8 | -8.1 .. +1.7   |
| 2   | A    | misleading |  -3.3 | -16.7 .. +14.3 |
| 2   | B    | avoids     |  -8.9 | -41.7 .. +19.0 |
| 2   | D    | precision  | +13.3 | +5.3 .. +26.7  |
| 2   | D    | recall     |  -1.6 | -7.2 .. +4.5   |
| 2   | D    | misleading | -16.7 | -50.0 .. -0.8  |
| 6   | A    | precision  |  -4.6 | -8.9 .. +4.0   |
| 6   | A    | recall     |  +5.8 | -0.9 .. +21.8  |
| 6   | A    | misleading | +18.3 | -11.9 .. +45.2 |
| 6   | B    | avoids     |  +9.5 | +0.0 .. +23.1  |
| 6   | D    | precision  |  +4.0 | -4.4 .. +17.5  |
| 6   | D    | recall     |  +7.8 | -0.2 .. +18.1  |
| 6   | D    | misleading | -35.9 | -70.8 .. -16.7 |

With the filter on, 15 of the 65 knowledge hits an agent read came from the distractor
documents (their decision sections, or noise no close design hit outranked), against 47
of 90 with it off; every design-document hit served with the filter off was served with
it on. A misleading rose for arm 6, inside its interval: a lean against the filter on
why-questions that this task set cannot resolve.

Reproduce: the run above with `--arms 2,6 --judge-orders 1 --keep-namespaces` against a
server started with `LOOM_KNOWLEDGE_NOISE_FILTER=true`; then a copy of that run's
`state.json` in a new `--out`, the server restarted with `LOOM_KNOWLEDGE_NOISE_FILTER=false`,
and the same command on the new `--out`, which answers over the same namespaces without a
second setup.

The labeller's own check (`tests/unit/test_section_value.py`) is a synthetic set of 141
labelled sections from design documents, meeting notes, status reports and templates,
written by a writer who did not see the rules: on the half the rules were written from,
noise precision 1.00 and recall 0.19 with all 10 decisions in notes kept; on the held-out
half, which was checked after each rule fix and so no longer measures the rules blind,
precision 1.00 and recall 0.17 with all 10 kept. The rules leave a section as
content when unsure, since a missed noise section only ranks higher than it should while
a design section labelled noise leaves a context pack: outside documents titled as
dated meeting notes or status reports, a section is noise only as an open-questions
list, so the set's templates, chatter, logistics and bookkeeping elsewhere are missed.

### Document parsing

`bench/docparse/` scores the reference extractor on a committed corpus of the documents Loom
ingests: 54 PDF, DOCX and PPTX files (browser-printed and office-exported design docs,
typeset specs, two-column and rotated pages, borderless tables and tables over pages, slide
decks and their exports, scanned pages, a whiteboard photo, and six public-domain PEPs),
split into dev and held-out within each category. Gold labels come from the specs the files
were rendered from. Three systems, each through the same normalizer, each named by the stamp
its parses carry: the reference extractor at PDF parser version 1, DOCX 2 and PPTX 2 (text
layer: a PDF's text layer only, a DOCX's headings at their outline levels, no OCR); the
reference extractor at version 3 of each, with OCR on (layout and OCR: a PDF read as laid
out, a DOCX's headings under its title, Tesseract 5.5 reading scanned pages and large
pictures); and a layout-model baseline (a document parser that runs neural layout and table
models on CPU, whose version and settings the parses do not record). Every parser change was
tuned on dev; the parse scores below are held-out (27 files).

| Measure (held-out, 27 files)    | Text layer | Layout and OCR | Baseline |
| ------------------------------- | ---------: | -------------: | -------: |
| Text recall                     |      0.876 |          0.999 |    0.915 |
| Text precision                  |      0.880 |          0.984 |    0.961 |
| Heading F1                      |      0.342 |          0.962 |    0.957 |
| Heading level accuracy          |      0.700 |          1.000 |    0.357 |
| Table cell F1                   |      0.273 |          0.991 |    0.998 |
| Page and slide locators         |      0.814 |          0.991 |    0.875 |
| Speaker notes as notes (3 PPTX) |      1.000 |          1.000 |    0.000 |
| Silent losses (files)           |          5 |              2 |       10 |
| Seconds a file (mean)           |      0.053 |          0.520 |    9.016 |
| Peak memory a file (MB)         |         37 |             65 |    1,592 |

Heading level accuracy is taken over the files where a system matched a heading: 9 for the
text layer, 26 for the others. Silent loss is a file reported complete that dropped a block,
a page's text or a tenth of its words; it is a count, not a mean. The layout and OCR
reader's two are OCR misreads on files reported complete: a YAML code block on a scanned
page, and one label of a blurred whiteboard photo on a slide. Its text recall over the text
layer is +0.122 [+0.015, +0.264] and its text precision +0.105 [+0.001, +0.237] (paired, 95%
bootstrap over files); every metric's interval is in the artifact.

By category, the layout and OCR reader matches or beats the baseline on every measure above,
except:

- **Scanned pages and the whiteboard photo (3 files; headings and tables over the 2
  scans):** heading F1 0.505 against 0.909 and table cell F1 0.928 against 0.978. OCR's
  point sizes separate a title from body text but not one heading level from the next, and a
  scanned grid drawn in light gray is not always found. Text recall (0.997 against 0.649)
  and locators (0.983 against 0.625) are higher.
- **PDF exports (5 files):** table cell F1 0.991 against 1.000.
- **Tables over pages (2 files):** locators 0.977 against 1.000.
- **Slides and PPTX (6 files):** text precision 0.960 and 0.951 against 1.000, as text OCR
  reads in a slide's pictures holds words the gold does not; and a PPTX takes 0.39 s a file
  against 0.12 s, the cost of reading each large picture with OCR, which brings PPTX text
  recall to 1.000 (baseline 0.696).

Overall the layout and OCR reader is 17 times faster than the baseline and uses 4% of its
peak memory. Each system's time is its parse of a file, timed inside the process that parses
it, its start-up aside; the baseline's models also load in each such process (median 3.2 s,
`load_seconds` in its parses, over 54 files). The extractor image is 511 MB with OCR and 467
MB without (OCR adds 44 MB unpacked); the baseline's image is 3.46 GB
(`bench/results/docparse_images.json`, `docker image ls` on each build).

**Downstream.** Each system's artifacts are ingested into a running Loom through a stub
extractor, and up to three paragraphs and two table rows of every file in both splits (212
queries) go to `knowledge.search` within their own document and system's namespace. It runs
under fake providers by design: the embedder and the LLM provider are fakes, the same for
every system (`docparse_models_downstream.json`), so the table ranks parses; it does not
measure Loom's retrieval under a real embedder. Found: a top-5 hit holds 70% of the answer's
words; cited: that hit's locator holds the answer's page. Ingests that failed score zero:
the text layer's four scans (no text without OCR). The whiteboard photo, whose ingest failed
for the text layer and the baseline, holds no query. The text layer and layout and OCR are
served their extractor's own artifacts, the baseline the artifacts `artifacts` builds from
its normalized parses.

| Measure                           | Text layer | Layout and OCR | Baseline |
| --------------------------------- | ---------: | -------------: | -------: |
| Cited at 1 (212)                  |      0.792 |          0.825 |    0.858 |
| Cited at 5 (212)                  |      0.887 |          0.943 |    0.948 |
| Found at 5 (212)                  |      0.920 |          0.976 |    1.000 |
| Cited at 5 (104 held-out queries) |      0.856 |          0.923 |    0.952 |

Against the text layer, layout and OCR is +0.057 [-0.029, +0.160] cited at 5 and +0.057
[-0.018, +0.149] found at 5 over all 212 queries; neither interval excludes zero. Scanned
pages go from 0 to 1.00 cited at 5. It loses significantly on rotated pages (cited at 1,
-0.30 [-0.40, -0.20]), borderless tables (cited at 1, -0.15 [-0.20, -0.05]) and tables over
pages (cited and found at 5, -0.20 [-0.35, -0.05]), and on tables over pages it trails the
baseline (cited at 1 0.60 against 0.95, found at 5 0.80 against 1.00). It is the only system
that misses queries whose file it ingested: 5 found in no top-5 hit, four rows of long
tables and one row of a two-column page's table. Where it loses at 5, a row is either found
and not cited, because the chunk that holds a table's first rows also holds the paragraph
before the table and so starts on the page before (the scorer cites a row only within its
table's pages), or not found, as `knowledge.search` folds the row blocks of one section and
a row deep in a long table falls out of the top five. At 1 it also loses some paragraph
queries of PDF exports to rank.

**Decision extraction.** The twelve PDFs of `DECISION_FILES` (six PEPs and six design docs,
from both splits) are mined in a dry run from each system's ingested text with `gpt-6-luna`,
and counted where extraction checks quotes against the parsed text:

| Measure (12 documents)                  | Text layer | Layout and OCR | Baseline |
| --------------------------------------- | ---------: | -------------: | -------: |
| Decisions, reasons and rejected options |         66 |             84 |       62 |
| Of them, quotes in the parsed text      |      0.985 |          1.000 |    0.984 |
| Kept quotes found in the gold text      |      1.000 |          1.000 |    0.971 |

One run of one model; the first count moves from run to run, so only the two rates are
comparable across systems.

- **Models:** no LLM or embedder for the parse scores (layout and OCR runs Tesseract 5.5,
  stamped in its parses; the baseline its own layout and table models); the downstream run
  used the fake n-gram embedder and the fake LLM provider
  (`bench/results/docparse_models_downstream.json`); decision extraction used `gpt-6-luna`
  (`bench/results/docparse_models_decisions.json`).
- **Artifacts:** `bench/results/docparse_parses/` (each system's normalized parse of every
  file: `text_layer.jsonl`, `layout_ocr.jsonl`, `baseline.jsonl`),
  `bench/results/docparse_heldout.json` (every metric per category with paired intervals,
  and every file's scores), `bench/results/docparse_downstream.json` (the `downstream`
  harness's output: ingest states, the query set with each answer, each query's judgement,
  the paired report by category and by split, and the decision counts; its systems renamed
  from the run's names, its queries given their split from `gold.jsonl`, and its report
  recomputed with the split groups). The baseline's seconds for typeset_1 and scan_2 time
  an earlier rendering of those files; their quality scores are of the committed files.

**Reproduce.** The parse scores are re-scored from the committed parses (the baseline's
column is not regenerated here). The `run` lines need an interpreter with the extractor's
dependencies (`--python` names one), and the layout-and-OCR line Tesseract 5.5 and its
English model as the extractor image installs them; without them its parses have no OCR and
do not reproduce that column. The text layer's parses come from a tree whose PDF, DOCX and
PPTX parsers are at versions 1, 2 and 2. Downstream runs against a Loom whose document
extractor is the stub; the decision counts add `--decisions 12` and the server's settings
for a real LLM (`python -m bench.docparse --help`):

```bash
PYTHONPATH=$PWD .venv/bin/python -m bench.docparse score text_layer=bench/results/docparse_parses/text_layer.jsonl layout_ocr=bench/results/docparse_parses/layout_ocr.jsonl baseline=bench/results/docparse_parses/baseline.jsonl --split heldout --json out.json
PYTHONPATH=$PWD .venv/bin/python -m bench.docparse run --out layout_ocr.jsonl --artifacts art/layout_ocr
PYTHONPATH=$PWD .venv/bin/python -m bench.docparse run --extractor <text-layer tree>/extractor --out text_layer.jsonl --artifacts art/text_layer
PYTHONPATH=$PWD .venv/bin/python -m bench.docparse artifacts bench/results/docparse_parses/baseline.jsonl --out art/baseline
PYTHONPATH=$PWD .venv/bin/python -m bench.docparse downstream text_layer=art/text_layer layout_ocr=art/layout_ocr baseline=art/baseline --base-url <loom> --token <the stub's token> --out downstream.json
```

### Document search with and without a model reranker

`bench/knowledge_retrieval.py` asks `knowledge.search` 81 questions about a committed
synthetic corpus (`bench/fixtures/knowledge_retrieval/`, written for this repository with
no third-party text): 21 knowledge documents about fictional products, runbooks, policies,
design notes and meeting notes, ingested as 97 chunks. 76 queries name their relevant
passages and are scored, in five kinds and 36 clusters of queries whose results move
together; 5 have no answer in the corpus. Every search is hybrid, reads the fixture's
namespace alone and asks for 10 hits. The baseline arm sends `rerank: "none"`. The rerank
arm sends `rerank: "builtin:openai"`: the server's `llm_model` reorders the first 30 fused
hits (`LOOM_KNOWLEDGE_SEARCH_RERANK_TOP`). Both arms search one ingest. A hit is relevant
when it comes from the gold document and holds the gold text. There is no reader and no
judge: the run measures retrieval, not answers.

The harness's `recall@k` counts a query when any of its relevant passages is in the first
`k`, which is hit@k as this page defines it. All-gold@10 needs every listed passage in the
first 10 (18 queries list two or three), and nDCG@10 is computed over passages.

The table holds the baseline, three passes of the rerank arm, and per query the mean of the
three passes minus the baseline: in percentage points, with its 95% paired bootstrap
interval over the 36 clusters (10,000 resamples, seed 7) and the number of queries whose
mean is above, equal to and below the baseline.

| Metric      | No reranker | Reranked, pass 1 | Pass 2 | Pass 3 | Mean of passes minus baseline |   95% interval | Up / same / down |
| ----------- | ----------: | ---------------: | -----: | -----: | ----------------------------: | -------------: | ---------------: |
| Hit@1       |       0.645 |            0.974 |  0.987 |  0.974 |                         +33.3 | +20.1 to +47.0 |      26 / 50 / 0 |
| Hit@5       |       0.908 |            0.974 |  0.987 |  0.987 |                          +7.5 |  +2.5 to +14.0 |       6 / 70 / 0 |
| Hit@10      |       0.961 |            0.987 |  0.987 |  0.987 |                          +2.6 |   +0.0 to +7.2 |       2 / 74 / 0 |
| All-gold@10 |       0.895 |            0.987 |  0.987 |  0.987 |                          +9.2 |  +3.8 to +15.5 |       7 / 69 / 0 |
| MRR         |       0.769 |            0.975 |  0.987 |  0.977 |                         +21.1 | +12.8 to +29.7 |      26 / 50 / 0 |
| nDCG@10     |       0.783 |            0.978 |  0.987 |  0.979 |                         +19.8 | +13.1 to +26.8 |      36 / 40 / 0 |

Hit@1, hit@5, all-gold@10, MRR and nDCG@10 have a lower bound above zero. Hit@10 is
unresolved: two queries gain and its lower bound is +0.0. No pass scores a query below the
baseline on any metric. The three passes are within 0.013 of each other on every metric,
which is one query of 76, and the second baseline report scores every query as the first.

By query kind, each cell is the same delta with its interval:

| Kind       | Queries (clusters) |                  Hit@1 |                 Hit@5 |                Hit@10 |           All-gold@10 |                    MRR |                nDCG@10 |
| ---------- | -----------------: | ---------------------: | --------------------: | --------------------: | --------------------: | ---------------------: | ---------------------: |
| Context    |            38 (10) | +36.8 (+14.6 to +58.5) |   +2.6 (+0.0 to +6.5) |   +0.0 (+0.0 to +0.0) |  +5.3 (+0.0 to +11.1) |  +21.1 (+7.4 to +33.8) |  +17.3 (+6.5 to +27.0) |
| Freshness  |              3 (2) | +66.7 (+0.0 to +100.0) |   +0.0 (+0.0 to +0.0) |   +0.0 (+0.0 to +0.0) |   +0.0 (+0.0 to +0.0) |  +33.3 (+0.0 to +50.0) |  +24.6 (+0.0 to +36.9) |
| Identifier |            14 (10) |  +28.6 (+9.1 to +41.2) |  +7.1 (+0.0 to +21.4) |   +0.0 (+0.0 to +0.0) | +14.3 (+0.0 to +33.3) |  +20.2 (+6.1 to +29.4) | +24.3 (+11.3 to +36.4) |
| Multi      |              5 (4) |    +0.0 (+0.0 to +0.0) |   +0.0 (+0.0 to +0.0) |   +0.0 (+0.0 to +0.0) | +20.0 (+0.0 to +75.0) |    +0.0 (+0.0 to +0.0) |  +13.7 (+1.1 to +39.8) |
| Paraphrase |            16 (15) | +33.3 (+13.3 to +54.9) | +22.9 (+6.2 to +41.7) | +12.5 (+0.0 to +27.8) | +12.5 (+0.0 to +27.8) | +26.0 (+10.0 to +43.1) |  +22.8 (+7.9 to +38.9) |

A kind rests on 2 to 15 clusters, too few for its interval to be more than a direction
([paired, clustered bootstrap](./methodology.md#paired-clustered-bootstrap)). The seeded
bootstrap draws clusters by position, so a bound moves with the order of the queries: the
comparison sorts them by id, and the files give one interval.

**The treatment ran.** Each report records what its arm sent (`params`). The harness sends
`rerank` on every search and writes no report for an arm whose answers contradict it: a
search that ignores an argument, a baseline answer that names a reranker, or a rerank arm
in which no answer names one (`check_reranked`). The run's answers and the server's event
ledger, which are not committed, show a model call on every search of the rerank arm, each
pass making its own, none on a baseline search, and no answer with the degradation note
that a failed or late rerank call leaves. The run's server waited longer for a rerank than
the default `LOOM_KNOWLEDGE_SEARCH_RERANK_TIMEOUT_S`; the same records show no reranked
search that took longer than the default, so the longer wait changed no answer.

**What the result does not show.**

- The rerank arm is at the fixture's ceiling: its second pass misses one query on every
  metric. The fixture cannot rank this reranker against another one.
- The fixture is small, synthetic and written by the people who tune the search
  ([sources of bias](./methodology.md#sources-of-bias)). The 30 hits the reranker reads are
  almost a third of the 97 chunks, so the run says nothing about a relevant chunk outside
  that head, or about a corpus in which the head is a small share.
- An unanswerable query looks more answerable after the rerank, not less. The mean
  similarity of the top hit rises on both groups and the gap between them narrows, which
  leaves a similarity floor less room to abstain:

  | Mean similarity of the top hit | No reranker | Reranked, pass 1 | Pass 2 | Pass 3 |
  | ------------------------------ | ----------: | ---------------: | -----: | -----: |
  | 76 answerable                  |       0.539 |            0.568 |  0.568 |  0.568 |
  | 5 unanswerable                 |       0.355 |            0.398 |  0.398 |  0.401 |

- Not every answer of the rerank arm is reordered. In each pass some answers name no
  reranker (`reranked_by` is empty). The same uncommitted records show for each of them a
  model call that returned the order it was given: the answer holds the baseline's ten hits
  in the baseline's order. Every scored query among them has a full baseline score, so
  none could gain. The reports do not record which answers named a reranker, so the
  committed files give no count of them, and the model's replies are not kept.
- Latency is not measured. The rerank arm adds one model call to every search.
- The server's event ledger, also not committed, shows requests refused as rate limited
  during the ingest and the second baseline pass. The harness waits and sends a refused
  request again (`bench/_http.py`), and each then succeeded: every report scores all 76
  queries and counts no search without hits (`no_hits`). No query is excluded.

**Artifacts and reproduction.** `bench/results/knowledge_retrieval_baseline_1.json` and
`knowledge_retrieval_baseline_2.json` are the baseline arm's reports, and
`knowledge_retrieval_rerank_1.json` to `knowledge_retrieval_rerank_3.json` the rerank
arm's: the files the harness writes with `--out`, unchanged. Each holds its `instrument`
(the embedder `text-embedding-3-large` at 3072 dimensions, the server's `llm_model`
`gpt-6-luna`, the fixture and query digests, the chunk count and the server build), the
arm's `params`, the means by kind and every query's scores. The run calls those two models
and no other, and `bench/results/models.json` names the same two. The comparison reads the
reports and asks no server; it prints the numbers of the three tables:

```bash
PYTHONPATH=$PWD .venv/bin/python bench/knowledge_retrieval.py --compare bench/results/knowledge_retrieval_baseline_1.json bench/results/knowledge_retrieval_rerank_1.json bench/results/knowledge_retrieval_rerank_2.json bench/results/knowledge_retrieval_rerank_3.json
```

`tests/unit/test_knowledge_retrieval_compare.py` fails when a row of these tables is not
what the comparison gives for the committed reports. The
[run commands](./running.md#document-search) are in the running page.

### Memory at scale

`bench/scale_load.py` loads synthetic memories straight into the stores and then runs the
memory ops through one server built from source. Every key has 1 to 4 versions (2.4 on
average), `created_at` spreads over 360 days, 13 monthly partitions, and each embedding
row carries two 3072-dimension vectors (the fake embedder's width, which every `Quantized`
column is declared for). Two shapes:

- **single**: one org, one namespace, one agent and user `-`, so every search and every
  conflict check reads the whole namespace;
- **zipf**: 10,000 namespaces over 1,000 orgs, sized by a Zipf law of exponent 1, with 4
  agents and 100 users per namespace; a search reads one agent's and one user's rows.

The runs used local containers on a shared host: one machine with 32 cores and 61 GB,
ClickHouse 26.10 capped at 12 GiB (`max_server_memory_usage`), Postgres 16 in Docker with
`shared_buffers` 2 GB and no standby, other workloads beside them (1-minute load 13 to
224, recorded with every op). The Postgres latencies are pessimistic: a managed Postgres
on local NVMe commits faster, though a synchronous standby adds a round trip. The host's
free disk bounded the sizes; 1M keys and up did not fit beside both stores. Compare rows
of one setup, not absolute times. Every figure below is in
[`bench/results/scale_memory.json`](../../bench/results/scale_memory.json), each run with
its setup and, where the harness recorded it, its build.

**Bytes per key**, with the row shape these runs wrote (a commit's full `loom.memory` row
as JSON in Postgres), from the main runs (single 250k and 500k, zipf 200k), each
the first size its run recorded; later snapshots in the artifact and the 20,000-key runs
carry somewhat more per row, from parts with few rows. The "Per key" column is the single
250k Postgres run's bytes of each table after its ops divided by its 252,103 keys:

| Store      | Table               | Bytes                                           | Per key |
| ---------- | ------------------- | ----------------------------------------------- | ------: |
| ClickHouse | `memory_embeddings` | 13,170 to 13,212 per row                        |  13,212 |
| ClickHouse | `memory`            | 90 (single) to 163 (zipf) per head after merges |      92 |
| ClickHouse | `memory_versions`   | 107 to 110 per version                          |     264 |
| Postgres   | `memory_current`    | 1,594 to 1,623 per head                         |   1,623 |
| Postgres   | `memory_revisions`  | 2,149 to 2,150 per revision                     |   5,136 |

**Cost per million memories**, at list prices ([ClickHouse Cloud
pricing](https://clickhouse.com/pricing), AWS us-east-1). Storage: 13.6 GB in ClickHouse
is $0.34 a month at $25.30 per TB-month; the 6.8 GB in Postgres is on the instance's own
disk, which ClickHouse Managed Postgres prices per instance rather than per GB. Compute:
ClickHouse CPU per call sent, refused calls' statements included, measured on 20,000 keys
in one namespace with ClickHouse capped at 4 GiB and 256 MB of Postgres `shared_buffers`
(`clickhouse_cpu_ms_per_call`, each statement's `OSCPUVirtualTimeMicroseconds`), priced at
$0.29846 per unit-hour of 2 vCPU. It is a floor: it prices CPU as if the service ran fully
used, and leaves out merges and the time a service sits idle:

| Op                            | CPU per call (ms) | Per million calls |
| ----------------------------- | ----------------: | ----------------: |
| `memory.get`                  |           5 to 16 |    $0.22 to $0.68 |
| `memory.set`                  |               215 |              $8.9 |
| `memory.search`               |        108 to 182 |      $4.5 to $7.6 |
| `memory.bulk_set`, 20 entries |             1,761 |               $73 |

The read ranges span the two authorities' runs. The write rows are the ClickHouse
authority's: under Postgres a write's ClickHouse inserts are sent by the publication
batch, whose statements are not tagged with the op, so that run's write figures leave them
out. A `set` and a `search` scan their scope, so their CPU grows with it, as their bytes
do (below). Postgres's compute is the instance's and was not metered per call. In the
Postgres run ClickHouse stalled, inserts past their deadline and reads timing out: of 200
`set` calls, 10 were answered 504 `BACKEND_TIMEOUT`, 2 were 503 `POSTGRES_UNAVAILABLE` and
6 passed the harness's 120 s client timeout; 32 of 200 `search` calls were 503
`PROJECTION_BEHIND`; and all 20 `bulk_set` calls were refused (13 `PUBLICATION_PENDING`, 7
`PROJECTION_BEHIND`).

**Ops**, p50 / p99 in ms at concurrency 5, 400 calls each (40 for `memory.bulk_set`, 20
entries a call), with the calls refused:

| Setup        | Authority  | `memory.get` | `memory.set` | `memory.bulk_set` (batched read) | `memory.search` | Refused      |
| ------------ | ---------- | -----------: | -----------: | -------------------------------: | --------------: | ------------ |
| single, 250k | Postgres   |     29 / 140 |  406 / 7,282 |                  21,614 / 41,906 |     697 / 2,446 | 1 bulk (503) |
| single, 250k | ClickHouse |     38 / 273 |  464 / 1,520 |                  22,104 / 57,220 |     739 / 2,703 | none         |
| single, 500k | ClickHouse |  115 / 1,839 |  619 / 6,758 |                          not run |         not run | none         |
| zipf, 200k   | Postgres   |     93 / 559 |  454 / 4,861 |                    2,284 / 6,126 |     347 / 1,849 | 8 bulk (503) |
| zipf, 200k   | ClickHouse |    120 / 763 | 909 / 28,071 |                    2,016 / 4,022 |         not run | none         |

The single 500k run stopped after `memory.set`, when the disk reached its floor; the zipf
ClickHouse run stopped after `memory.bulk_set`, when ClickHouse stalled (a `SYSTEM FLUSH
LOGS` ran past 180 s), and started on 186,494 heads, after the Postgres run's erasures.
Each "Refused" figure counts calls answered 503; no call of these runs was answered 500.
Neither authority was faster on every op: Postgres had the lower `get` and `set` p50,
ClickHouse the lower `set` p99 at 250k, in single runs on this host. Under Postgres
`memory.set` made 3.4 new parts a second per memory table at 250k, against 9.9 under
ClickHouse.

**The vector leg** (the statement of `memory.search` that ranks the scope's vectors,
codes-first), searched one call at a time:

| Scope                                           |  Namespace rows | Parts | Read (MiB) | p50 (ms) |
| ----------------------------------------------- | --------------: | ----: | ---------: | -------: |
| single, 250k                                    | 277,628 or more |    59 |        185 |      312 |
| the same after `OPTIMIZE TABLE … FINAL`         |         277,628 |    14 |        165 |      160 |
| single, 500k                                    | 527,628 or more |    69 |        283 |      301 |
| zipf, the largest namespace, one agent and user |          15,166 |    54 |         52 |      117 |
| zipf, the third namespace, one agent and user   |           6,285 |    53 |         43 |       69 |

In the single shape the scope is the namespace, and the leg reads about 0.56 to 0.70 KB
per row of it (the probes recorded no row count: the 250k rows are those after the
`OPTIMIZE`, which only removes rows, and the 500k rows are the load's). After the
`OPTIMIZE`, `memory.search` p50 fell from 671 to 392 ms at 250k. In the zipf shape the
scope is one agent's and one user's rows, about 1/400 of the namespace's: a scope of a few
dozen rows still reads tens of MiB, a granule of every part of its partitions.

**The write path's conflict check** reads the writer's scope too. At 250k, each
`memory.set` read 164 to 185 MiB. With the batched read, `memory.bulk_set` read 6.0 to 6.6
GiB a call, held up to 4.7 GiB in one statement and failed 65 to 93 statements a round of
20 calls on the memory cap, leaving 5 to 22 entries unchecked; with
`LOOM_MEMORY_BULK_PEER_READ=per_fact` it read 3.0 to 4.1 GiB, held at most 154 MiB and
failed none (three rounds each, alternated on the same rows).

**Erasure** at zipf 200k (`erasure.request`, purge), of different orgs and users in each
authority's run:

| Authority  | Scope                  |   Keys | Seconds | Outcome                                       |
| ---------- | ---------------------- | -----: | ------: | --------------------------------------------- |
| Postgres   | one user               |    590 |     235 | completed                                     |
| Postgres   | an org's 10 namespaces | 14,125 |     184 | completed                                     |
| ClickHouse | one user               |    113 |     186 | 504 `BACKEND_TIMEOUT` (a write past 60 s)     |
| ClickHouse | an org's 10 namespaces | 52,071 |     236 | failed: `memory.tombstone` read past its 30 s |

The org erasures ran with `external: false`, which skips the external backends' steps; on
these stores those are unconfigured stubs that erase nothing. During the ClickHouse runs
the erasure's mutations of `memory_embeddings` held the server: a `count()` over 19,941
rows took 153 s and a `system.mutations` lookup 184 s.

**Postgres** at zipf 200k (200,000 heads, 480,000 revisions as loaded): `VACUUM (ANALYZE)`
took 0.49 s for `memory_current` and 0.56 s for `memory_revisions`. After the Postgres
run's erasures (186,491 live heads), with 52,122 dead heads and 120,482 dead revisions
(the erasures' deleted rows plus a fifth of the rest rewritten in place), it took 0.57 s
for `memory_current` (275 MB of heap as loaded, so at least 0.48 GB/s) and 0.89 s for
`memory_revisions` (969 MB as loaded, at least 1.09 GB/s), both tables in the page cache;
a `COPY` of the largest org's rows of every memory table took 8.9 s for 351 MB.

**Several serving processes.** `memory.set` was sent open loop (each write at its time
slot, whatever earlier writes were doing, up to 512 in flight) at 15 and 150 a second over
two replicas of two web workers each (Postgres authority, small data, ClickHouse capped at
4 GiB). At 15 a second the host completed 8.6 a second; at 150 the 512-write cap held what
was sent to 57 a second, and the host completed 24 a second. ClickHouse got 4.3 to 5.7 new
parts a second per memory table, no partition passed 55 active parts
(`parts_to_delay_insert` is 1,000) and at most 11 merges ran at once, so merges kept up.
The refusals were the host's limits, all 503s: `PROJECTION_BEHIND`, `ADMISSION_CONTENDED`
and `OVERLOADED`. A rate of 1,500 a second would only raise the writes not sent at the
cap, and was not run.

The same open loop at 16 writes a second over 1, 4 and 16 single-worker processes, plus
one workers process, two minutes each in a fresh org on the stores the runs before left,
with a 30-second settle after the writes, measured each `loom` table from
`system.part_log` and `system.parts`, sampled once a second (ClickHouse 26.11, one node;
Postgres authority; a shared host with 32 cores, 1-minute load after the runs 25, 60 and
73). The 1- and 4-process runs served all 1,920 writes (p50 362 and 693 ms, p99 1.3 and
3.3 s) over 120 and 121 s. The 16-process run saturated the host: 589 writes failed (503
`BACKEND_UNAVAILABLE` and `POSTGRES_UNAVAILABLE`, client timeouts), it served 7.4 a
second, and its window is 180 s, the sends' 120 s and the slowest answers. Every write
served reached `loom.memory` by the end of the series. New parts a second and the net
change of the table's parts a second (new parts plus merges less the parts merged from):

| Processes | `memory`    | `memory_embeddings` | `audit_log`  | `agent_events` | `entity_edge_rows` | `entity_canonical_map` | Most active parts in a partition, any table |
| --------- | ----------- | ------------------- | ------------ | -------------- | ------------------ | ---------------------- | ------------------------------------------- |
| 1         | 1.83 / 0.05 | 1.75 / 0.03         | 14.66 / 0.05 | 6.93 / 0.03    | 15.70 / 0.05       | 15.70 / 0.05           | 20 (`entity_edge_rows`)                     |
| 4         | 2.95 / 0.01 | 2.94 / 0.01         | 15.15 / 0.00 | 11.95 / 0.01   | 5.41 / 0.01        | 5.41 / 0.01            | 10                                          |
| 16        | 1.33 / 0.00 | 1.32 / -0.01        | 7.42 / -0.01 | 5.91 / 0.02    | 1.53 / 0.00        | 1.53 / 0.02            | 10                                          |

The net change stayed between -0.05 and +0.05 on every table taking a part every ten
seconds or more; the decision is in
[publication](../architecture/storage-authority.md#publication). Runs at 8 and 64 writes
a second were cut short by the host's other load (the 16-process run at 8 served 0.3 a
second) and are not used.

**Extrapolated, and the ceiling hit first.** Each figure grows linearly with what it
reads:

1. **A read scope's vector scan (no vector index)**, at about one million memories in one scope
   (org, namespace, agent, user). At 0.6 KB a row, a search and every write's conflict
   check read 0.6 GB at 1M rows, 6 GB at 10M and 60 GB at 100M, each call: seconds per
   call before 10M. The size of the largest scope sets it, not the total number of
   memories.
2. **Erasure under the ClickHouse authority** is an observation, not a measured
   ceiling: at 200k keys, on a ClickHouse that had already stalled, its mutations of the
   vector table held the server's reads past their deadlines.
3. **One Postgres primary**, at 100M to 1B keys: 6.8 KB a key is 680 GB at 100M and
   6.8 TB at 1B. At the rates above, from tables in the page cache, a vacuum pass over 1B
   heads (1.6 TB) is near an hour and over their revisions (5.1 TB) over an hour, longer
   from disk; a one-org copy at 39 MB/s is half an hour for an org of 10M keys.
4. **ClickHouse storage**: 13.6 KB a key is 1.4 TB at 100M and 13.6 TB at 1B, nearly
   all of it vectors.

Reproduce, on a private ClickHouse and Postgres, with a server from source with background
workers off (for `fleet`, one more process with them on, so the delivery worker drains
what a flush leaves), auth off and the fake embedder (`.env` for the ClickHouse authority,
`.env.pg`, a copy of `.env` that adds `LOOM_STORAGE_AUTHORITY=postgres` and
`LOOM_PG_DSN`). The artifact records each run's setup (shape, size, caps, setting values);
the commands follow this pattern:

```bash
B="env PYTHONPATH=$PWD .venv/bin/python bench/scale_load.py"
$B load-ch --shape single --rows 250000     # or --shape zipf --rows 200000 --tenants 10000 \
                                            #   --orgs 1000 --agents 4 --users 100
$B --env .env.pg load-pg                    # into empty Postgres tables
$B --env .env.pg authority --to postgres    # start a server of that authority, then:
$B --env .env.pg pg --dump-org <org> --out <run>-pg-loaded.json      # vacuum and dump the rows as loaded
$B --env .env.pg measure --base-url <server> --shape single --out <run>-measure.json
$B --env .env.pg erase --base-url <server> --user <org>/<user> --org <org> --out <run>-erase.json
$B --env .env.pg pg --dead-fraction 0.2 --out <run>-pg-dead.json   # then vacuum with dead rows
$B --env .env.pg optimize --base-url <server> --shape single --out <run>-optimize.json
$B --env .env.pg fleet --base-url <server>,<server> --rate 15 --seconds 40 --out <run>-fleet.json
$B --env .env.pg fleet --base-url <server>,... --rate 16 --seconds 120 --settle 30 --org scale-fleet-<run> --out <run>-fleet.json
$B authority --to clickhouse                # then measure and erase without --env .env.pg
```

`authority --to` switches the recorded authority between runs on these private stores,
which a deployment never does. `measure --ops` and `--calls` narrow a run (the bulk peer
read rounds ran `--ops memory.bulk_set,memory.set --calls 100`, alternating the server's
`LOOM_MEMORY_BULK_PEER_READ`), `pg` without `--dead-fraction` times a vacuum of the rows
as loaded, and `load-ch --offset` grows a load (the 500k run grew the 250k one).

### Documents at scale

`bench/documents_scale.py` loads a synthetic document corpus straight into ClickHouse
(`loom.chunks`, `loom.documents`, `loom.chunk_supersessions`), merges each table to one
part per partition, and sends `knowledge.search` through one server built from source.
Each leg sends one search a second for five minutes, `top_k` 10, then ten a second for
five minutes; a search is sent at its time whatever earlier ones are doing, with at most
128 in flight. A leg's bars are fixed in the harness before any run, and a missed bar
exits 1. The elements of a stored vector are equal within a row: the load draws one
random value for a row and stores it in every element. The server embeds each query with
the fake 3072-dimension embedder, so the run measures what a search costs, not what it
ranks.

The corpus, at `--size full` (`--size fifth`, the size published here, divides every
count by five):

- a chunk is about 1.6 KB of text from a 50,000-word vocabulary drawn with a Zipf skew,
  five chunks a document; one chunk of every 10,000 carries four planted literals. A
  query is six words drawn with the same skew, so most queries hold a word that nearly
  every chunk has;
- namespace `a`, the one searched: 300,000 documents in 1,500,000 live chunks, twelve
  sources by `uri_prefix`, the largest 100,000 documents;
- namespace `b`: 60,000 documents of class `imported` in 300,000 live chunks, with two
  retired versions each (600,000 retired chunk rows, 120,000 supersession rows);
  namespace `b0`: the same documents without retired versions;
- namespace `c`: 1,000,000 supersession rows and no chunk.

The run used local containers on a shared host: one machine with 8 cores and 31 GB,
ClickHouse 26.11 capped at 12 GiB, one server process with background workers off and
auth off, other workloads beside them (1-minute load 10 to 53, recorded with every row).
Compare rows of one setup, not absolute times. Every figure below is in
[`bench/results/documents_scale_fifth.json`](../../bench/results/documents_scale_fifth.json).

**Load.** The `fifth` size is 540,000 chunk rows, 84,000 documents and 224,000
supersession rows. It loaded in 177 s into one monthly partition of `loom.chunks` (10
parts as inserted, 45 MiB of text index) and merged in 128 s to one part with no text
index: a merge leaves the two text indexes out.

**One search a second**, 300 searches a leg. A time bar of the `fifth` size is one fifth
of the full bar plus 150 ms; a bar on rows or bytes follows the size's counts (1.1 rows
and 1.0 KB a live chunk the statement may rank):

| Leg                                   | Answered | p50    | p95    | p95 bar | The leg's statement: p95, rows, bytes | Rows bar | Bars held                |
| ------------------------------------- | -------: | ------ | ------ | ------- | ------------------------------------- | -------: | ------------------------ |
| `semantic`, all of `a`                |      300 | 397 ms | 620 ms | 650 ms  | 332 ms, 525,086 rows, 129 MiB         |  330,000 | time and bytes; not rows |
| `semantic-source`, the largest source |      300 | 488 ms | 787 ms | 350 ms  | 319 ms, 325,086 rows, 48 MiB          |  110,000 | none                     |
| `lexical`, ranked, all of `a`         |      130 | 17.0 s | 30.9 s | 650 ms  | 24.6 s, 556,580 rows, 2.64 GiB        |        — | none                     |
| `hybrid`, all of `a`                  |      133 | 15.0 s | 28.2 s | 950 ms  | 1.83 s, 526,172 rows, 139 MiB         |        — | none                     |

The statement is the vector leg's for `semantic`, `semantic-source` and `hybrid`, and
the ranked lexical one for `lexical`. Per search sent, ClickHouse used 456 ms of CPU for
`semantic`, 279 ms for `semantic-source`, 4.1 s for `lexical` and 4.2 s for `hybrid`;
the largest statement held 69 MiB, 68 MiB, 463 MiB and 502 MiB.

- **The codes-first scan holds.** The vector statement reads 452 bytes a live chunk,
  under the 1.0 KB bar; a stored vector is 6 KB. With stored vectors whose elements are
  equal within a row, every chunk is at one of two distances from a query, so the
  candidates the scan keeps all tie and the run does not show the read of full vectors
  that rescoring them takes on real vectors. The vector legs' rows, bytes and times
  leave that read out and are lower bounds.
- **The rows bar is missed by the supersession read.** The vector statement reads
  525,086 rows: the 300,000 live chunks of `a`, to the end of their last granule, and
  the 224,000 rows of `loom.chunk_supersessions`, every one of which belongs to `b` or
  `c`. Inside the largest source the same supersession rows are read beside 100,000
  chunks, and the statement takes as long (319 ms against 332 ms) though it reads 48 MiB
  in place of 129 MiB.
- **Lexical and hybrid search are not sustained at one a second at this size on this
  host.** The ranked lexical statement reads 2.64 GiB, 9.5 KB a live chunk: each
  matching chunk's text and its full vector. Searches queue behind each other, and 170
  of the 300 lexical searches and 167 of the 300 hybrid ones failed, all but six with
  503 `BACKEND_UNAVAILABLE`.

**Ten searches a second**, 3,000 searches a leg, where a leg may take three times its
p95 bar and no search may fail. No leg held:

| Leg               | Answered | 503 `BACKEND_UNAVAILABLE` | Not sent at 128 in flight | p95    | Bar      |
| ----------------- | -------: | ------------------------: | ------------------------: | ------ | -------- |
| `semantic`        |      500 |                     2,500 |                         0 | 6.2 s  | 1,950 ms |
| `semantic-source` |      374 |                     2,626 |                         0 | 6.1 s  | 1,050 ms |
| `lexical`         |      120 |                     2,494 |                       386 | 23.2 s | 1,950 ms |
| `hybrid`          |      126 |                     2,795 |                        79 | 22.1 s | 2,850 ms |

The vector statement stayed at a p95 of 703 ms (`semantic`) and 519 ms
(`semantic-source`). The refusals come from the session-protection check each search
runs: the server log shows its proof passing its five-second deadline, most often while
waiting for its coordination session, and such a search answers 503.

What the result says: on this host one namespace of 300,000 chunks answers a vector
search in 620 ms at p95 at one search a second, a lower bound, and neither lexical nor
hybrid search at that rate, nor any mode at ten a second. The lexical and hybrid legs
miss because the ranked lexical statement reads each matching chunk's text and full
vector, 9.5 KB a live chunk, and most queries hold a word that nearly every chunk has.
At ten a second the searches are refused by the session-protection check, not by the
vector statement, which stayed at a p95 of 703 ms. The vector search inside the largest
source is no faster than the search of the namespace: its statement reads the same
224,000 supersession rows, which do not shrink with the scope. The harness's other legs
(`hit-read`, `date-filter`, `recent`, `literal`, `upload`, `retired`, `purge`,
`backfill`) are not part of this result.

Reproduce, on a private ClickHouse the run may load and merge, with a server from source
with background workers off, auth off and `LOOM_EMBEDDING_MODEL=fake-ngram-3072`. The
first call loads and merges the corpus; `--size full` needs about 60 GB of free disk and
32 GB of memory:

```bash
PYTHONPATH=$PWD .venv/bin/python -m bench.documents_scale --size fifth \
    --leg semantic --leg semantic-source --leg lexical --leg hybrid
```

### Source worker copies

`bench/source_worker_copies.py` sets up owner-only worker sources through the operations a
person calls, then runs a fixed number of `knowledge_source_sync` passes against one Loom
process. Each pass copies due resources through the bundled source worker and checks stored
copies, which must be confirmed every half of `LOOM_KNOWLEDGE_SOURCE_ACL_STALE_SECONDS` to
stay served. The worker reads two owned fixture MCP upstreams, one through `resources/read`
and one through a mapped tool, with 20 ms added to each upstream read and 2 ms to each
credential lookup. After the first pass at whose end every faulted resource holds a copy,
six resources start failing on purpose: one upstream denial, one empty document
(`unsupported`), one read that stalls past the deadline, one 503 and two slow reads, each on
its own source. No model or provider is called: the server runs the `fake-ngram-1024`
embedder and the `fake` LLM.

The metric is whether every source's listing stays younger than the stale window
(`listing.served`, and `lapses` for a source served at one pass and not the next), with
Loom's latency per copy and per check (authority read to the check after the worker's reply,
confirmed requests only), each source's turn time, sources a pass never reached, pass-bound
marks, `overloaded` refusals and the worker's 429s. Percentiles are nearest rank. Each run's
file, as the workflow wrote it but for the harness path, cut to its basename, is in
[`bench/results/source_worker_copies.json`](../../bench/results/source_worker_copies.json)
with its `gh workflow run` command. Each run used one GitHub-hosted `ubuntu-24.04` runner,
holding Loom, ClickHouse, Postgres with a synchronous standby, the worker and the upstreams.
The files record the Loom and worker settings and Python 3.12.16, not the runner's CPU or
memory. No pass timed out, no run stopped early and none recorded a harness error.

**Copy concurrency 1 and 2**, on the workflow defaults: 24 sources of 10 resources over 4
collections, 8 passes 60 s apart, a 180 s pass bound (45 s for the mirrored phase), a 240 s
stale window and 40 copies a pass. The worker allows 8 requests at once, 4 per org. Each
pair ran both settings on one build, pair B on a later build than pair A (the file's
`builds` names each run's commit); a column names the pair and the copy concurrency:

| Over 8 passes              |        A, 1 |        A, 2 |        B, 1 |        B, 2 |
| -------------------------- | ----------: | ----------: | ----------: | ----------: |
| Pass time, all passes (s)  |       196.9 |       133.8 |       151.1 |       132.6 |
| Turn mean / p90 (s)        | 0.96 / 3.05 | 0.61 / 1.96 | 0.71 / 2.46 | 0.60 / 1.94 |
| Turn p99 (s)               |        6.21 |        6.18 |        6.14 |        6.18 |
| Copy p50 / p99 (ms)        |   207 / 262 |   263 / 337 |   164 / 215 |   262 / 342 |
| Check p50 / p99 (ms)       |   262 / 326 |   334 / 409 |   198 / 273 |   326 / 427 |
| Worker requests            |         554 |         520 |         515 |         520 |
| Sources not reached        |           5 |           0 |           0 |           0 |
| Cut passes / marks         |      6 / 61 |      5 / 60 |      5 / 60 |      5 / 60 |
| Failed turns / lapses      |       2 / 1 |       2 / 1 |       2 / 1 |       2 / 1 |
| `overloaded` / worker 429s |       0 / 0 |       0 / 0 |       0 / 0 |       0 / 0 |

Concurrency 2 shortened the total pass time by 32% in pair A and 12% in pair B, and the mean
turn by 37% and 15%. Per-request latency rose in both pairs (copy p50 by 27% and 60%), since
two requests in flight share the runner and the worker. In pair A at concurrency 1, the
seventh pass spent its 45 s mirrored phase before five sources' turns started; every other
pass reached every source. The two committed concurrency-1 runs, on different builds and
runners, differ by 30% in pass time and 26% in copy p50 (151.1 to 196.9 s, 164 to 207 ms):
the same order as the pass-time effect and as pair A's latency rise, below pair B's; the two
concurrency-2 runs differ by under 1% in pass time. This is one run per arm in each pair,
and there is no interval. The p99 turn in every run is the stalled read's turn, about 6 s.
Every run wrote all 240 copies, retired two and lapsed the same source, the one whose
upstream answers 503. Most marks fall in the first five passes, while the 40-copy bound
spreads the 240 initial copies over six passes.

**2,000 resources**, at concurrency 2: 100 sources of 20 resources, 5 passes, a 600 s pass
bound (150 s mirrored phase), a 600 s stale window and 2,000 copies a pass. The first three
passes each spent their mirrored phase after 44, 43 and 51 turns, writing 880, 846 and 260
copies, and in the third the injected upstream denial retired one copy. The fourth pass
wrote the last 14, so all 2,000 resources were copied, one copy then retired. Passes 4 and 5
reached all 100 sources without a cut: 100, then 99, sources served, the one lapse in the
last pass being the injected 503 source. The fourth pass confirmed 500 checks and 377 copy
reads (14 of them first copies), the fifth 19 checks and 382 reads of unchanged copies. Over
the five passes the process made 3,992 worker requests in 659.5 s of pass time, 6.05 a
second (5.62 to 6.54 per pass). Copy latency was 224 ms p50 and 298 ms p99, check latency
283 ms p50 and 388 ms p99, the mean turn 1.86 s, with no `overloaded` refusal or worker 429.
The faults went on after the second pass; the 3 failed turns are the 503 source's and the 8
failed requests are the injected faults.

**Document bound**, at concurrency 2: 100 sources of 20 resources, 4 passes, a 600 s pass
bound, a 1,200 s stale window and 400 copies a pass. Every pass wrote 400 copies and stopped
at the document bound (80, 60, 40 and 20 marked turns), so 80 sources were served after the
fourth pass and 20 never were. No check fell due within the 429 s of passes, and the faults
went on only after the last pass, so no pass ran with them. Copy latency was 304 ms p50 and
407 ms p99, higher than in the 2,000-resource run, on another runner and build; the cause
was not isolated.

**10,000 registered**: 1,000 eligible sources of one resource each and 9,000 `live`
registrations, which a pass reads in its source scan and drops before any worker request,
over 64 collections, with 1,000 copies a pass. Setup, which writes the 1,000 sources through
the operations and seeds the 9,000, and every pass's scan, which read all 10,000 rows and
kept 1,000 usable sources, took:

| 10,000 registered           | Copy 2, turn 1 | Copy 1, turn 1 | Copy 1, turn 4 | Copy 1, turn 4, 4 orgs | 4 orgs, later build |
| --------------------------- | -------------: | -------------: | -------------: | ---------------------: | ------------------: |
| Setup, seeding included (s) |          881.9 |          797.2 |          701.5 |                  803.0 |               887.6 |
| Seeding (s)                 |           34.7 |           27.8 |           25.2 |                   25.9 |                27.7 |
| Scan per pass (s)           |    0.287–0.315 |    0.227–0.274 |    0.214–0.237 |            0.230–0.271 |         0.252–0.259 |
| Selection per pass (s)      |    0.269–0.374 |    0.195–0.228 |    0.175–0.184 |            0.176–0.181 |         0.180–0.203 |

The first run is at copy concurrency 2 and turn concurrency 1, in one org, on a build
without the turn concurrency setting: 4 passes 180 s apart, a 1,200 s stale window and the
default 180 s pass bound, whose mirrored phase is 45 s. Each pass spent its mirrored phase
after 69, 74, 76 and 81 turns, writing 69, 74, 76 and 80 copies, and 68, 141, 217 and 297
sources were served after the four passes. Copy latency was 226 ms p50 and 298 ms p99, the
turn 0.485 s p50 and 0.682 s p99. The faults went on after the second pass, but no later
request reached a faulted resource, and the run recorded no error, `overloaded` refusal,
worker 429 or lapse.

**Turn concurrency 1 and 4**, on one build in one org at copy concurrency 1: 3 passes 600 s
apart, a 600 s pass bound (150 s mirrored phase) and a 2,400 s stale window. The faults went
on after the first pass. Each cell reads turn concurrency 1 / 4:

| Per pass             |    Pass 1 |      Pass 2 |      Pass 3 |
| -------------------- | --------: | ----------: | ----------: |
| Turns                | 268 / 696 | 285 / 1,000 |   273 / 930 |
| Copies written       | 268 / 695 |   285 / 305 |     273 / 0 |
| Copy reads confirmed | 268 / 695 |   285 / 648 |   273 / 457 |
| Checks confirmed     |     0 / 0 |       0 / 0 |     0 / 318 |
| Sources not reached  | 732 / 304 |     715 / 0 |    727 / 70 |
| Marked turns         |     1 / 3 |       1 / 0 |       0 / 3 |
| Cut                  | yes / yes |    yes / no |   yes / yes |
| Served after it      | 267 / 693 | 551 / 1,000 | 824 / 1,000 |

Over the three passes the turn took 0.446 s p50 and 0.615 s p99 at turn concurrency 1, and
0.545 s and 0.935 s at 4; a copy took 210 ms p50 and 265 ms p99, against 297 ms and 438 ms;
a check, made only at 4, took 374 ms p50 and 588 ms p99. The worker received 826 requests at
1 and 2,124 at 4. Turn concurrency 4 wrote 2.6 times as many copies in the first pass (695
against 268) and served every source after the second, the one uncut pass in the pair; at 1,
824 sources were served after the third. Per-request latency rose with it, the copy p50 by
41% and the turn p50 by 22%. At 1 every copy read wrote a first copy and no pass made a
check; at 4, 343 of the second pass's 648 copy reads found an unchanged copy. At 4 the
injected faults failed 6 requests, retired one copy (the upstream denial, in the second
pass) and failed one turn (the 503 source, in the third); the run at 1 recorded no error.
Neither run had an `overloaded` refusal, a worker 429 or a lapse.

**Turn concurrency 4 over 4 orgs**, on a later build with the same inputs but for 4 orgs of
16 collections, each org holding 2,500 registered and 250 eligible sources. The faults went
on after the second pass. Every pass was cut (417, 207 and 59 sources not reached; 3, 2 and
3 marked turns); the passes wrote 580, 417 and 3 copies from 580, 603 and 469 confirmed copy
reads, and the third confirmed 158 checks. Sources served after each pass, by org:

| Served after | Org 1 | Org 2 | Org 3 | Org 4 |   All |
| ------------ | ----: | ----: | ----: | ----: | ----: |
| Pass 1       |   250 |   250 |    80 |     0 |   580 |
| Pass 2       |   250 |   250 |   247 |   250 |   997 |
| Pass 3       |   250 |   250 |   250 |   250 | 1,000 |

In the first pass two orgs were fully served and the fourth got none: on that build, sources
that had never synced ran in registry order, grouped by org. Copy latency was 360 ms p50 and
513 ms p99, check latency 486 ms p50 and 646 ms p99, the turn 0.675 s p50 and 1.112 s p99.
The first pass wrote 580 copies, against 695 in the one-org run at turn concurrency 4, and
over the run the copy p50 was 360 ms against 297 ms; the two runs differ in org count, build
and runner, and the cause was not isolated. The injected faults failed one turn (the 503
source) and retired one copy (the upstream denial), both in the third pass, with no
`overloaded` refusal, worker 429 or lapse.

**Turn concurrency 4 over 4 orgs on a later build**: one run with the same inputs on the
build whose mirrored phase takes sources last synced at the same time, such as those never
synced, in turn across orgs, then namespaces. The faults went on after the first pass. Every
pass was cut (443, 241 and 78 sources not reached; 4, 0 and 1 marked turns); the passes
wrote 553, 443 and 4 copies from 553, 600 and 461 confirmed copy reads, and the third
confirmed 118 of 121 checks. Sources served after each pass, by org:

| Served after | Org 1 | Org 2 | Org 3 | Org 4 |   All |
| ------------ | ----: | ----: | ----: | ----: | ----: |
| Pass 1       |   139 |   138 |   138 |   138 |   553 |
| Pass 2       |   249 |   249 |   249 |   249 |   996 |
| Pass 3       |   250 |   250 |   250 |   250 | 1,000 |

The first pass split the sources it served evenly across the orgs, 139, 138, 138 and 138 of
each org's 250, against 250, 250, 80 and 0 on the earlier build, and served 553 sources in
all against 580. After the second pass 249 of each org's 250 were served (996 against 997),
and after the third all 1,000 in both runs. Copy latency was 393 ms p50 and 592 ms p99,
check latency 494 ms p50 and 611 ms p99, the turn 0.719 s p50 and 1.309 s p99, against 360,
513, 486 and 646 ms and 0.675 and 1.112 s on the earlier build. This is one run on each
build, on different runners, with no interval, so the lower first-pass count and the higher
latencies are not attributed to the change. The injected faults failed two turns (the 503
source, in the second and third passes) and three checks (the upstream denial, the stalled
read and the empty document, in the third), and the denial retired one copy, with no
`overloaded` refusal, worker 429 or lapse.

Exclusions: a run on a build whose capacity driver did not yet wire the composition root; an
earlier concurrency-1 run on a build that predated the copy concurrency setting and other
sync-path changes, and the concurrency-2 run first compared with it, on the build that added
the setting; a concurrency-1 run on the defaults whose concurrency-2 partner ran on the next
build, which leaves it without a same-build pair; and a run of 1,000 single-resource sources
without extra registrations on a build before the `registered` input, which the
10,000-registered runs supersede. The same-build pairs above replace the comparisons among
the earlier of these runs.

Limits: the errors and the lapse in every run come from the injected faults, and a lapse is
the fail-closed result the [stored copies
section](../architecture/mcp-source-worker-boundary.md#stored-copies-and-refresh) describes.
Each run had one Loom process, one worker and fixture upstreams with fixed added latency,
all on one hosted runner. There is no multi-replica or real-upstream measurement, and
nothing here says how many copies a deployment keeps served beyond 2,000 resources under a
600 s window. The 10,000-registered runs are one run per arm with no interval; their 9,000
`live` registrations cost each pass its scan and selection but no worker request, so they
measure what a registry of 10,000 costs a pass, not copies of 10,000 sources, and several
replicas sharing the passes are not measured. See the [workflow and its
inputs](./running.md#source-worker-copy-capacity).

### A cell's org triggers

`bench/cell_trigger_cost.py` measures what a [cell](../architecture/cells.md)'s org
triggers add to writes of a guarded table (`loom.scope_generations`), in a database of
its own on a local Postgres 16 in Docker on a shared host, with the cell in `enforced`
and the written org held. It needs no provider and no server:

```bash
PYTHONPATH=$PWD LOOM_PG_DSN=postgresql://... .venv/bin/python bench/cell_trigger_cost.py
```

| Write                                 | Triggers off      | Triggers on       |
| ------------------------------------- | ----------------- | ----------------- |
| marked single-row insert, p50 / p99   | 3.08 ms / 21.0 ms | 2.38 ms / 14.1 ms |
| unmarked single-row insert, p50 / p99 | 3.26 ms / 19.1 ms | 2.56 ms / 11.7 ms |

| 500,000-row `COPY`, on minus off within a round | Median        | Over 6 rounds    |
| ----------------------------------------------- | ------------- | ---------------- |
| marked session                                  | 0.16 µs a row | −0.36 to 0.49 µs |
| unmarked session                                | 13.4 µs a row | 12.1 to 13.9 µs  |

Each single-row figure is the median of 5 runs of 2,000 inserts, the runs alternating
triggers off and on; the harness checks both triggers are on, at origin, in every run
that says so (after a bulk load an autovacuum can hold the table's lock past `ensure`'s
100 ms, and the harness then tries again, as a later boot would). The commit and a busy
host dominate the single-row figures, so they show no measurable cost, not a gain. Each
`COPY` round times both sessions with the triggers off and on, in an order that rotates,
and the cost is the difference within the round. A marked session, which every Loom
process with `LOOM_CELL` set opens, shows no cost the rounds can tell from zero (the six
rounds' differences range from −0.36 to 0.49 µs a row); an unmarked one pays 12 to 14 µs
a row for the state read and the `loom.tenancy` lookup. These statement timings do not
establish the `memory.set` p99 or delivery-throughput gates. Those require the end-to-end
acceptance workload below. An unmarked session, including a script or older build writing
a cell without the check, pays the measured state-read and tenancy-lookup cost.

A small local diagnostic on an attached first cell records 400 sequential `memory.set`
calls per run and 1,000-row statement inserts from marked and unmarked sessions, three
rounds with org triggers on and off. Its fixture has two server processes, a router,
Postgres 16 with a synchronous standby and ClickHouse in Docker on a shared host under
other load. These are diagnostic figures, not the end-to-end acceptance workload:

| Local, three rounds                 | Triggers on            | Triggers off           |
| ----------------------------------- | ---------------------- | ---------------------- |
| `memory.set` p50                    | 154.4, 99.3, 98.4 ms   | 91.9, 101.2, 101.6 ms  |
| `memory.set` p99                    | 494.0, 291.7, 257.6 ms | 279.2, 244.7, 233.3 ms |
| 1,000-row insert, marked (median)   | 11.0, 9.2, 8.5 ms      | 9.7, 11.1, 10.6 ms     |
| 1,000-row insert, unmarked (median) | 22.1, 21.4, 21.0 ms    | 10.9, 9.6, 11.0 ms     |

The marked statement medians average 9.6 ms on and 10.5 ms off. A statement insert omits
the delivery worker's claim, embedding, publication and settlement work, so these figures
establish no delivery-throughput gate. The API p99 differences within each round are
+214.8, +47.0 and +24.3 ms; another small diagnostic has differences of −71.7, −10.0 and
−42.4 ms. Their opposing signs on the loaded host leave the API gate unresolved. Neither
end-to-end gate is established by these measurements.

`bench/cell_trigger_gate.py` measures the acceptance workload on an independently owned,
attached scratch fixture with explicit fake providers, enforced mode and an already held
org. Its namespace uses `append_only` for independent writes: sibling values do not
rewrite one another's heads. The fixture verifies the stored policy before every arm,
and the row proof requires each exact returned version and active status. This measures
trigger cost for independent writes, not semantic conflict resolution. Each API run has
50 unmeasured warmups and 2,000 sequential measured requests with
4,096-byte values, with five runs per arm in counterbalanced order. Each delivery block
times five complete `pg_delivery.run_pass` calls at the unchanged configured batch size,
with five blocks per arm. The latency gate reads the p99 rise (on minus off) of each
counterbalanced pair after the first. The first pair's on arm runs on the empty namespace,
where latency climbs fastest. `p99_delta_ms` is the rises' mean and `p99_delta_bounds_ms`
their paired bootstrap interval (`bench/bootstrap.py`, `paired_bootstrap`), narrower than
its nominal 95% with four pairs. `latency_verdict` is `fail` when the lower bound is above
10 ms, `pass` when the upper bound is at most 10 ms, and `unresolved` otherwise, which does
not fail the gate. A run's p99 moves by tens of milliseconds from one run to the next, so
one gate run fails a rise reliably only once it exceeds 10 ms by about twice that spread;
the statement timings above bound the triggers' own cost. The throughput gate is
`1 - median(rows_per_second_on) / median(rows_per_second_off) <= 0.10`.
The driver retains every run and raw outcome; it does not substitute statement timings.

```bash
PYTHONPATH=$PWD .venv/bin/python bench/cell_trigger_gate.py \
  --base-url <loopback-server-url> --pg-dsn <cell-dsn> --token <writer-token> \
  --org <held-org> --namespace <namespace> --fixture-manifest <fixture-manifest.json> \
  --launch-manifest <launch-manifest.json> --output <result.jsonl>
```

The fixture owner supplies the exact source, launch, configuration and ownership receipts,
excludes competing controllers and workers, and stops its processes before deleting its
exact scratch databases. The output path must not exist. The driver verifies source,
launch and configuration identities and the live fixture before native setup and every
arm, restores the org triggers within its cleanup bound and emits a final verdict only
after cleanup and artifact sync. It records the ownership-receipt digest supplied by
the fixture owner.
Source tests and the diagnostic figures above are not evidence that this workload passes.

### Local entity and relation extraction

`bench/local_relation_extraction.py` scores extractors that read a short service note and
return what a writer passes to `memory.set` as `entities` and `relations`: four entity
types (service, datastore, team, person) and two relation types (`owned_by`,
`depends_on`). The corpus, `bench/fixtures/service_notes.jsonl`, holds 240 synthetic
notes with fictional names, generated from the harness's templates: 80 plain statements,
40 in inverted word order, 30 with several relations, 40 that deny a relation, 25 with
ambiguous names and 25 that state only relations outside the declared set; 533 labeled
entities and 233 labeled relations. Each note that denies a relation labels it under
`denied`, with its wording under `negation`.

Arms, each in its own process:

- **Writer:** the labels, as a writer that already knows them passes them: the
  reference, at no compute.
- **Rules:** regular expressions written with the corpus templates. They check the
  pipeline end to end; their scores say nothing about notes the templates did not make.
- **GLiNER2 base and large:** `fastino/gliner2-base-v1` and `fastino/gliner2-large-v1`
  (gliner2 2.2.0), one span model for entities and relations, zero-shot on the declared
  types, at thresholds 0.8 and 0.6.
- **Chat:** `qwen2.5:3b` in Ollama, at temperature 0, asked for the declared types as
  JSON. No credential is sent to the model server unless `--chat-token-env` names one.
- **Loom stated:** GLiNER2 large's candidates written through `memory.set` and read back
  with `facts.list`, one namespace per arm and note.
- **Loom extract:** each note through `memory.set_from_messages`, so the server's own
  extractor writes the triples (`LOOM_LLM_PROVIDER=local`, `LOOM_LLM_MODEL=qwen2.5:3b`,
  fake embedder), read back with `facts.list`, one namespace per arm and note.

The graph keeps no entity types and stores names normalised, so a Loom arm reads each
endpoint, written with hyphens, spaces or underscores, as the stated entity it names: GLiNER2's for Loom stated, the labels for Loom
extract, whose entity scores are therefore an upper bound. Every written relation of Loom
stated came back (`round_trip_lost` is empty).

A GLiNER2, chat or Loom stated arm binds a relation's endpoints to the entities its model's
answer lists. A relation of a declared type that names a span of the note the answer lists
as no entity is dropped and counted under `untyped_endpoint_relations`: an endpoint with no
stated type cannot be checked against the types declared for its relation. The chat run's
240 replies hold 12 such relations, so the rule costs the chat arm at most 5.2 points of
relation recall (12 of 233). The GLiNER2 and Loom stated run files hold no candidates and no
count, so theirs is not known. The rule is the benchmark's and not Loom's: `memory.set`
takes names and keeps no entity type, so a relation whose ends are spans of the note can be
written; the harness asks for a typed endpoint because it scores types.

An arm whose model cannot be loaded or reached reports `available: false` with its reason,
coverage 0 and no score. A note an arm skips scores as no candidates and lowers its
coverage.

The GLiNER2 weights and the `gliner2` package are Apache-2.0. `qwen2.5:3b` is under the Qwen
Research licence, which allows research and evaluation and not commercial use. The corpus is
generated by the harness and holds no third-party text. `bench/results/models.json` does
not record these runs' models: each arm's file names its model and package version under
`version`. The Loom stated file names the server's release there (1.3.0) and the Loom
extract file the provider and model of its writes, not the server's build; the retirement
file names its server under `instrument`.

Each model arm ran on one x86_64 machine without a GPU, capped at 8 CPUs: the span
models in a 7 GB container, the chat model's server in a 5 GB one, restarted before each
run so its cold start includes loading the model. A run file's `hardware.cpus` is the
host's CPU count; the CPU cap and the memory limits are the containers' and are not
recorded there. Each of the three
model arms ran three times; quality was identical in every run, as the models are
deterministic on CPU, so only the timings vary. The chat row is a fourth run, with the
current reply parser; it stores each reply in its run file. Its relation scores match the
first three. Those runs skipped four notes whose reply the current parser reads, so their
coverage (0.983), entity scores and corrections differ slightly. They also store no replies
and counted denials with endpoint types (none), so only this run is rescored by edge.

| Measure (240 notes)       | Writer | Rules | GLiNER2 base | GLiNER2 large |  Chat | Loom stated |
| ------------------------- | -----: | ----: | -----------: | ------------: | ----: | ----------: |
| Coverage                  |  1.000 | 1.000 |        1.000 |         1.000 | 1.000 |       1.000 |
| Entity precision          |  1.000 | 0.994 |        0.769 |         0.898 | 0.885 |       0.955 |
| Entity recall             |  1.000 | 0.940 |        0.736 |         0.927 | 0.809 |       0.713 |
| Span accuracy             |  1.000 | 1.000 |        0.945 |         0.996 | 1.000 |       0.997 |
| Relation precision        |  1.000 | 0.941 |        0.636 |         0.733 | 0.815 |       0.767 |
| Relation recall           |  1.000 | 0.687 |        0.292 |         0.661 | 0.511 |       0.691 |
| Wrong-direction relations |      0 |     0 |            0 |            12 |     6 |          12 |
| Corrections per note      |  0.000 | 0.492 |        1.833 |         0.900 | 1.221 |       1.163 |

Loom stated reads back a relation between two names; a name GLiNER2 typed twice takes the
type that fits the relation, which is why its relation scores are above GLiNER2 large's.
Its entities are the endpoints of the relations read back, so its entity recall is lower.
Corrections per note count the edits that turn the candidates into the labels.

One relation is 0.43 points of relation recall over the 233 labeled relations and 1.7
points over the 58 of the 60-note sample; one denied relation is 2.1 points of the 47. No
interval is given: an arm's relation scores are the same in every run, so a difference
between arms is read against the size of one relation.

**Denied relations.** A relation a note denies, once extracted, is a wrong edge in the
graph. Counted apart from the other false relations, by the wording of the denial (47
denied relations, in the 40 negated notes and 7 ambiguous ones):

| Wording                              | Rules | GLiNER2 base | GLiNER2 large | Chat | Loom stated |
| ------------------------------------ | ----: | -----------: | ------------: | ---: | ----------: |
| "no longer depends on"               |     0 |            2 |             2 |    1 |           2 |
| "does not depend on"                 |     0 |            0 |             0 |    0 |           0 |
| "is not the owner of"                |     0 |            0 |             3 |    0 |           3 |
| "stopped reading from"               |     0 |            2 |             8 |    0 |           8 |
| "moved away from"                    |     0 |            1 |             0 |    0 |           0 |
| "owned by X, not Y"                  |     0 |            0 |             0 |    0 |           0 |
| All false relations on negated notes |     0 |            6 |            13 |    1 |          13 |

GLiNER2 large extracts every "stopped reading from" denial at every threshold from 0.3 to
0.8, so a threshold does not remove them; base drops most of its denied edges at 0.8, at
the cost of relation recall (0.395 at 0.5, 0.292 at 0.8; one run per threshold,
`..._gliner2_{base,large}_threshold_<t>.json`). The chat model states one, typing its
endpoint differently from the label.

A denied relation counts by its direction, relation and endpoint spans, whatever types the
endpoints were given; types count in precision only. The chat and Loom extract counts are
rescored that way from the replies and triples their run files store: `--rescore`
recomputes both files' quality fields from that output and reproduces them. The GLiNER2
runs store no candidate spans, and Loom stated stores its triples but not the typed entities
they are read against, so `--rescore` copies those arms unchanged; both were counted with
endpoint types too, so their counts are lower bounds.

**Compute.** Mean over three runs, the range in brackets:

| Measure (8 CPUs)   | GLiNER2 base   | GLiNER2 large    | Chat                                     |
| ------------------ | -------------- | ---------------- | ---------------------------------------- |
| Notes a second     | 2.53 (2.3–3.0) | 0.77 (0.7–0.9)   | 0.123 (one run)                          |
| CPU seconds a note | 3.2 (2.7–3.5)  | 10.7 (9.4–11.4)  | not measured                             |
| Cold start, s      | 7.5 (7.1–8.1)  | 16.2 (13.5–20.0) | 26.6 (19.6–30.5, 4 runs), with the probe |
| Peak memory, MB    | 2,079          | 4,200            | not measured                             |

On the same CPUs GLiNER2 large reads about 6 times as many notes a second as the chat
model, and base about 20 times. The GLiNER2 run files and the first three chat runs record
throughput rounded to 0.1, so these ratios carry that rounding. The chat arm's CPU and
memory are the model server's, which the harness does not measure.

Cold start is an arm's load plus its first note. A GLiNER2 arm's load reads the weights, so
its cold start holds one inference. The chat arm's load sends a one-sentence probe, which
makes the server load the model and answer, so its cold start holds two inferences, the
probe and the first note, and is not the same measure as the span arms'.

Loom stated ran at 0.29 notes a second with a 71 s cold start, on a machine shared with the
ClickHouse and server containers; its time is GLiNER2 large's plus a `memory.set` and a
`facts.list` a note.

**Loom extract** ran on the first 10 notes of each category (60 notes; at 0.018 notes a
second the 240 take about 3.7 hours): recall 0.138, no denied relation, 0.018 notes a second
and a 188 s cold start. 46 of the 60 notes gave no triple at all; none is listed under
`skipped` (coverage 1.000), so every write and read answered. It wrote 16 triples of a
declared relation; the harness
accepts 8, all correct, so its precision of 1.000 is over accepted triples only. It
rejects the other 8. Seven fit no declared signature: they are `own_by` triples that name
the owner, a team or a person, as the subject, which read the other way round are the
labeled relation (`loom_rejected.reversed`: 7). The eighth's subject names no entity in the
note, as it misspells the service (`notifications_service`). The server keeps the direction
a writer passes on `memory.set`, so the reversal is the model's. On the same model it reads
about a seventh as many notes a second as the chat arm (0.018 against 0.123); the run file
records no time per call, so it does not say where the time goes.

**Retiring edges.** `--check-retire` writes each of the 30 notes with several relations
through `memory.set` (labels as `relations`), revises it with `memory.update_by_id` to a
value that states all but one relation, deletes it with `memory.delete` and erases its
namespace with `erasure.request`, reading `facts.list` and `facts.traverse` from the
dropped relation's head after each step, 5 s after the revision and the delete (fake LLM
provider, no extraction). The run file names the server it read under `instrument` and
holds one verdict per note and step under the key in the second column:

| Step                                                        | Key              | Notes passing |
| ----------------------------------------------------------- | ---------------- | ------------: |
| Set: every written relation in the graph                    | `set`            |         30/30 |
| Revise, read at once: dropped relation closed, rest open    | `revise_at_once` |         29/30 |
| Revise, read after 5 s                                      | `revise`         |         30/30 |
| Revise, traversal after 5 s: dropped endpoint not reached   | `revise_walk`    |          0/30 |
| Delete: `facts.list` returns no relation from the note      | `delete`         |      **0/30** |
| Delete: traversal from the seed returns no entity           | `delete_walk`    |      **0/30** |
| Erase: nothing returned by `facts.list` or `facts.traverse` | `erase`          |         30/30 |

A revision closes the relations it drops through a ClickHouse mutation, so a read right
after it can still return them: one note's read at once does, and every one is closed at
the 5 s read.

`facts.traverse` without `labeled` walks co-occurrence edges, not relations, two hops deep
by default, and the run file stores each walk node with its hop. `memory.set` writes an
edge for every pair of the entities its writer declares, so after the write the dropped
relation's endpoint is one hop from the seed in every note. A revision ends the edge
between the two entities of each relation it drops, with the relation: in this run the
read at once still finds the endpoint at hop 1 in 10 notes, the read after 5 s in none. It
ends no other pair of the value it replaces, so the walk still reaches the endpoint in 30
of 30 notes, at hop 2 and as the only node at that hop (`revise_walk_hop`), through another
entity that value named. `memory.update_by_id` takes no `entities`, so the revised value's
entities are mined from its text and a walk after the revision also holds words of that
sentence, such as `depend`.

A delete closes none: after `memory.delete`, `facts.list` still returns the 50 relations
the 30 notes kept after their revision, and the traversal still returns entities from the
seed in every note. The two reads are judged apart, so a change that closes a deleted
row's relations and one that ends its edges each show in a row of their own. An erasure
removes both.

The run file holds the dropped endpoint's hop as a field for the settled read after the
revision only (`revise_walk_hop`). Its hop after the write and at the read at once, that it
is the only node at hop 2, and the 50 relations still listed after the delete are counted
from the reads each note stores under `reads` (`traverse` and `triples`): no field and no
printed line holds them.

**Limits.**

- The corpus is synthetic and templated, and the thresholds were chosen on it: there is
  no held-out split, so the scores rank the arms on these notes and do not predict
  real-world recall.
- One chat model, 3 billion parameters; a larger model may change the chat and Loom
  extract rows.
- A triple carries the server's `llm_model` as its `adapter_name` whichever extractor
  stated it, so triples a client-side extractor passed on `memory.set` cannot be expired
  on their own with `facts.expire_by_adapter`.
- No result carries a source revision. A Loom arm asks `facts.list` for each triple's
  source keys (`include_sources`) and stores none of them, so a run file shows that a
  triple came back, not which row and revision it names.
- The GLiNER2 files and the chat runs 1 to 3 hold aggregates only, so their rows cannot be
  recomputed from a committed file, and no file records which revision of the GLiNER2
  weights it read.

**What the numbers decide.** On these notes no local arm matches a writer that passes its
relations. GLiNER2 large makes the compute case: on the same CPUs it reads about six times
as many notes a second as the 3B chat model asked directly (0.77 against 0.123) and about
forty times as many as Loom's own extraction on that model (0.018, on 60 notes and a machine
shared with its server), and it finds more relations than either (recall 0.661 against 0.511
and 0.138). It does not make the quality case: its precision is below the chat model's
(0.733 against 0.815), it states 12 relations in the wrong direction against the chat
model's 6, and it states at least 13 of the 47 relations the notes deny, 8 of them at every
threshold from 0.3 to 0.8, where the chat model states 1. Each of those is a graph edge that
says the opposite of its source. It costs 4.2 GB of memory and 10.7 CPU seconds a note. Loom
therefore ships no span extractor as a provider: a client runs one beside the writer and
passes its candidates on `memory.set`, and every relation it writes comes back from the
graph (0.767 / 0.691, none lost).
`qwen2.5:3b` is research-licensed, so it is an instrument here and cannot be a recommended
default. A rule that removes the denied and wrong-direction relations at a small cost in
recall, measured on notes the templates did not make, is what would change this.

Artifacts: `bench/results/local_relation_extraction_offline.json` (writer, rules),
`..._gliner2_base_run{1,2,3}.json`, `..._gliner2_large_run{1,2,3}.json`,
`..._chat.json` and `..._chat_run{1,2,3}.json`, `..._loom_stated.json`,
`..._loom_extract.json`, `..._retire.json`, and the threshold sweep
`..._gliner2_{base,large}_threshold_{0.3,0.5,0.6,0.7,0.8}.json`. Each model arm's file names its model and
version under `version`, the machine under `hardware`. `..._chat.json` holds every reply,
`..._loom_extract.json` and `..._loom_stated.json` every note's triples, and
`..._retire.json` every read of every step, each walk node with its hop.

```bash
# offline arms
PYTHONPATH=$PWD .venv/bin/python bench/local_relation_extraction.py --arms writer,rules
# a run file's scores, or a retirement file's verdicts, again from the raw output it stores:
# no model, no server; --out writes the result
PYTHONPATH=$PWD .venv/bin/python bench/local_relation_extraction.py \
    --rescore bench/results/local_relation_extraction_chat.json
PYTHONPATH=$PWD .venv/bin/python bench/local_relation_extraction.py \
    --rescore bench/results/local_relation_extraction_loom_extract.json
PYTHONPATH=$PWD .venv/bin/python bench/local_relation_extraction.py \
    --rescore bench/results/local_relation_extraction_retire.json
# span arms (.venv/bin/python -m pip install "gliner2[local]==2.2.0")
PYTHONPATH=$PWD .venv/bin/python bench/local_relation_extraction.py --arms spans \
    --span-model fastino/gliner2-large-v1 --threshold 0.6
PYTHONPATH=$PWD .venv/bin/python bench/local_relation_extraction.py --arms spans \
    --span-model fastino/gliner2-base-v1 --threshold 0.8
# chat arm (ollama pull qwen2.5:3b)
PYTHONPATH=$PWD .venv/bin/python bench/local_relation_extraction.py --arms chat \
    --chat-base-url http://localhost:11434/v1 --chat-model qwen2.5:3b
# Loom arms, against a server started with LOOM_LLM_PROVIDER=local and LOOM_LLM_MODEL=qwen2.5:3b.
# The token is read from LOOM_API_KEY. Each namespace under --loom-run is registered as a
# bench namespace and erased when the arm ends, which needs an org-admin token
# (--keep-namespaces keeps them)
PYTHONPATH=$PWD .venv/bin/python bench/local_relation_extraction.py --arms loom-stated \
    --span-model fastino/gliner2-large-v1 --threshold 0.6 --loom-url http://localhost:7777
mkdir -p bench/out
python3 - > bench/out/sample60.jsonl <<'SAMPLE'
import collections, json
seen = collections.Counter()
for line in open("bench/fixtures/service_notes.jsonl"):
    category = json.loads(line)["id"].rsplit("-", 1)[0]
    seen[category] += 1
    if seen[category] <= 10:
        print(line, end="")
SAMPLE
PYTHONPATH=$PWD .venv/bin/python bench/local_relation_extraction.py --arms loom-extract \
    --dataset bench/out/sample60.jsonl --loom-url http://localhost:7777
# retirement check, against a server on the fake LLM provider. A note's last step erases its
# namespace, and every namespace the check registered is erased when it ends, fails or is
# interrupted, which needs an org-admin token
PYTHONPATH=$PWD .venv/bin/python bench/local_relation_extraction.py --check-retire \
    --loom-url http://localhost:7777 --out bench/results/local_relation_extraction_retire.json
```

## Reference computations

Deterministic outputs of the scoring code on fixed input, pinned by unit tests. The
methodology rests on them; they do not measure Loom.

### Lexical scoring reference values

`bench/answer_scoring.py` reproduces the published lexical tokenisation. A unit test pins
its output on one item (gold `7 May 2023`):

| Prediction                                                 | Token F1 | BLEU-1 |
| ---------------------------------------------------------- | -------- | ------ |
| `Caroline went to the LGBTQ support group on May 7, 2023.` | 0.3750   | 0.2308 |
| `May 7, 2023` (simplified)                                 | 0.8571   | 0.7500 |
| `8 May 2023` (wrong)                                       | 0.6667   | 0.6667 |

The wrong answer outscores the correct sentence, so lexical columns are computed only
after simplification and never replace the judge.

```bash
.venv/bin/python -m pytest tests/unit/test_answer_scoring.py -q
.venv/bin/python -c "from bench.answer_scoring import token_f1, bleu1
for p in ['Caroline went to the LGBTQ support group on May 7, 2023.', 'May 7, 2023', '8 May 2023']:
    print(round(token_f1(p, '7 May 2023'), 4), round(bleu1(p, '7 May 2023'), 4), p)"
```

### Bootstrap intervals on fixed deltas

The interval widths behind the noise floor: see
[methodology](./methodology.md#how-wide-the-interval-is) for the table and command.

### Majority voting on simulated reader noise

`test_majority_voting_narrows_the_null_band_on_synthetic_reader_noise` in
`tests/unit/test_bench_gate.py` simulates a reader that flips each label with a fixed
probability on 400 items. It asserts that a three-repeat majority narrows a
same-configuration band and more than halves between-arm discordance. This is why gates
use `--repeats 3`.

```bash
.venv/bin/python -m pytest tests/unit/test_bench_gate.py tests/unit/test_bench_bootstrap.py -q
```

## Scorer self-checks

Each runs offline on committed fixtures and exits non-zero when the scorer miscounts. The
printed scores are the ceiling of a perfect synthetic retrieval, not Loom's.

| Command                                                       | Asserts                                                                                                   |
| ------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `make bench-code-intel-dry`                                   | Every lane of `code_intel_qa.jsonl` scores its ceiling under a perfect retrieval                          |
| `.venv/bin/python bench/coding_agent_qa.py --dry`             | R@5, R@10, MRR and fix-reuse compute on the committed lesson set                                          |
| `.venv/bin/python bench/code_plane_ablation.py selftest`      | The ablation scorer gives the expected scores on the arm A / arm C transcripts                            |
| `.venv/bin/python bench/acceptance/code_agent.py --dry`       | The acceptance report passes on synthetic retrievals                                                      |
| `.venv/bin/python -m pytest bench -q`                         | Every harness's scoring core and dataset reader (also run by `make test-unit` and CI)                     |
| `.venv/bin/python -m pytest tests/unit/test_skill_eval.py -q` | The bad replay fails with the expected finding codes, the good one passes ([skill eval](./skill-eval.md)) |

## What is not committed

- **Gate thresholds are not results.** The 0.80 quality floor and the `bench-code-intel`
  floors in the `Makefile` say what a build must clear, not what any build scored.
- **Fixture headers record gate history.** Some JSONL headers (for example
  `code_intel_qa_multilang.jsonl`) state the baseline a gate was accepted at. Reproducing
  it needs a live index of the same repository, so this page does not restate it.
- **Harness docstrings mention measurements** (the null band, flip rates, acceptance
  floors). They explain a default; they are not reproducible from committed artifacts. The
  code's defaults (`DEFAULT_BAND_PP`, `GATE_REPEATS`) are the operative part.
- **Per-run outputs** stay local ([where results land](./running.md#where-results-land)).
- **Consumer replays** need data outside this repository.

## Adding a result

Commit the artifact the harness writes, named after the benchmark, with the models it ran
under (`bench/models_used.py`: embedder and server LLMs, plus the bench's reader and judge)
and a reproduction command. Add both a row to the
[protocol index](#published-benchmark-protocol-index) and a subsection under
[measurements](#measurements). The index row must state:

- the exact task presented to Loom, including anything the evaluator withholds;
- the public corpus, selection method, random seed and number of questions or operations;
- the Loom operation, indexed scope, search mode and retrieval depth;
- the gold label, scoring rule, reader, judge and baseline;
- whether the run measures retrieval, answer quality, an agent outcome or efficiency.

The detailed subsection must link the per-example artifact, model manifest and exact
command, and must report failures, exclusions, uncertainty and material negative results.
A number without this evidence does not go here or in the README.

## Related

- [Running](./running.md) and [methodology](./methodology.md).
- [Code index](../features/code-index/overview.md): where `code.ask` and its cache fit.
