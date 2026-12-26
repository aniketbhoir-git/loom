---
description: Draw a namespace's own sample of mined decisions and documents per origin, by a stated rule, to measure decision mining on the data it serves.
seo:
  title: Deployment decision strata
---

# Deployment decision strata

The [public decision stratum](../../benchmarks/decision-strata.md) measures decision
mining on a shared corpus. A deployment decision stratum measures it on a namespace's own
data: a sample of the decisions the miner wrote and of the documents it read, drawn per
origin (`meeting`, `chat`, `email`, `issue`, `document`) by a rule the sample records. The
namespace admin who draws it, the measurement owner, holds one task at a time; a task
reads back the rule it was drawn by, a sentence that states it, and how far each origin
got.

## The rule and its defaults

A draw takes a rule, every field optional:

| Field                  | Default                              | What it sets                                                              |
| ---------------------- | ------------------------------------ | ------------------------------------------------------------------------- |
| `origins`              | all five                             | the origins drawn                                                         |
| `precision_per_origin` | 100 (at most 500)                    | mined decisions drawn per origin, the precision sample                    |
| `documents_per_origin` | 30 (at most 200)                     | documents drawn per origin, the labelling sample                          |
| `linked`               | `true`                               | each sampled document's set takes up to 3 linked documents                |
| `since`, `until`       | the 90 days before now (at most 366) | the item-time window both samples are drawn from                          |
| `sources`              | every source a draw takes            | the namespace's sources drawn from                                        |
| `seed`                 | a fresh one (at most 2^53 - 1)       | the hash order; the same seed on the same data draws again the same items |

Each origin is drawn by its own share: its first rows in the order of a hash of the seed
and each decision's key or document's address. A small origin is never crowded out by a
large one; when an origin holds fewer items than the rule asks, its `short` count says by
how many. A document's origin is read from its metadata as decision mining reads it, and
that reading tells only `meeting`, `chat` and `document` apart: an email thread and an
issue thread read as `chat` and fill its share, so `email` and `issue` draw nothing and
read short by their whole share. The documents are drawn from the documents alone, never
from what the miner made of them, so the labelling sample is fixed before any mined
decision is shown.

Both samples take their window by item time: a meeting's start when its copy records one,
else the date its source last changed the item. A mined decision is dated by the first
dated item it was said in; a document whose source records no date, by when Loom wrote it.

Both samples are drawn from what the caller's own reads serve. A document the caller's
list leaves out under its label
([lapsed removals](../../architecture/labels.md#lapsed-removals)), or a copy the reads
withhold while its [assigned source](../knowledge.md#a-source-assigned-to-a-worker-subject)
goes unverified, is not drawn, and neither is a mined decision first said in such a
document; each origin's share is taken from the rest. A mined decision whose record the
caller cannot read is left out after its share is taken, and its origin reads short.

A precision item is a mined decision, named by the document it was first said in and that
document's revision. A labelling item is a document pinned at the revision live at the
draw. With `linked`, a sampled document of the namespace takes into its set up to 3
documents of the namespace that its links name and no other set holds, whatever spelling
of the linked address a document is stored at. A link is followed only when the caller's
label admits it, as a document is: a link carries the label of the document that states
it. Every item of a set carries the sampled document's `item_id` as `set_id`.

A draw takes every source that is not rolling and either mines decisions or is mirrored,
and no other: a source that is not mirrored and whose decision mining is off is not drawn.
A mirrored source is never mined, and its per-item documents are drawn so that the sample
also measures the decisions mining leaves in them. A
[rolling source](../../architecture/source-governance.md#rolling-sources) is never drawn:
what it holds expires, and the labels with it.

The rule is answered with the task, with every default filled in, and as one sentence in
`rule_text`, for example:

```text
Per origin (meeting, chat), the first 100 mined decisions and the first 30 documents of
every source that is not rolling and either mines decisions or is mirrored, with item time
from 2027-01-01 to 2027-03-31, in the order of a hash of seed 4821 and each decision's key
or document's address; each sampled document's set adds up to 3 documents linked to it.
```

## Who acts

Every `decision_sample` action takes the admin role on the namespace, as the other suite
operations that read a suite back do, and writes an audit row naming the action, the task
and its state, never an item.

- `draw` draws a new task by the rule. It is refused with 409 `task_open`, naming the
  open task, until that task is closed. A window that is empty or wider than 366 days is
  422 `window`; a source the namespace does not hold is 422 `unknown_source`. While
  another draw of the namespace runs, a draw answers 503 `draw_busy`: retry after
  `retry_after_s`.
- `get` reads a task: the latest when `task_id` is `''` (the open one, else the newest
  closed one). With `include_items` it lists the sampled items, a page at a time. A
  namespace that never drew answers `state: "none"`.
- `close` closes the task and keeps its rule and expiry. Closing a closed task answers it
  unchanged.

Each origin's progress reads the decisions and documents drawn, the linked documents
joined to sets, `short`, and `left`: the items whose address holds no live document now.

## What the measurement owner sees

An item is named by reference only: its address, revision and, for a decision, its memory
id and key, never its text. An item of the namespace is listed to an admin of it whose
reads keep its document, deleted or not, under the document's label, as a list of the
namespace keeps it, and do not withhold its copy. A document the namespace reads through
its own access list (a mirrored source's per-item copy) is listed only when the caller's
access list admits that copy now, by the check a get of the copy runs at its exact
address. It reads as the namespace with `access: per_item`, never as the mirror. A
decision is listed only when the caller's reads also return its record. The page's items
the caller's read does not admit are counted in `hidden_items`.

## Labelling

Writers of the namespace label the sample with `knowledge.suites.decision_label`. A
labeller never needs the task id: `task_id` defaults to the namespace's open task, and
every answer names the task and its state (`open`, `closed`, or `none` when no task is
open). `list` with no open task answers `none`; every other action then answers 409
`task_closed`, as it does for a named task that is closed.

- `claim` takes up to `count` (1 to 10, default 5) sets of `item_kind`: documents to label
  (`labelling`, the default) or mined decisions to review (`precision`). A claim takes a
  whole set, every item of it, and only a set whose every item the caller's own read
  admits: an item of the namespace by the writer role, a per-item item when the
  caller's own list read finds it. No call reads another person's access. A labelling
  set seats two labellers, and a third only while one of its items has two labels that
  disagree, to adjudicate it; a precision item seats one reviewer, and none once a
  person's review of its decision stands. A claim of a set two already hold to label
  holds it to adjudicate, and its holder keeps that role: having seen both labels, they
  never take a labeller's seat that a release frees. Each labeller meets the sets in
  their own order, and a claim reads the set's claims again after writing its own, so
  two labellers racing for the last seat are never both seated. A seat goes by when its
  claim was written, which can be before another claim sees it, so a claim can still
  lose its seat to a racing one; a label or adjudication by a holder past the seats it
  needs answers 409 `not_seated`. A claim reads at most 256 of the sets it may take, in
  the caller's order, and names the set it stopped at in `next_cursor`: pass it as
  `cursor` and the next claim reads on from there, past the sets the caller's read does
  not admit. `none_left` says the claim took nothing and read every set left past
  `cursor`, so nothing there can be taken now. A cursor that names no set of the task
  reads from the first.
- `list` reads the caller's claimed items of `item_kind`, a page of `limit` sets by set
  id (1 to 50, default 20); pass its `next_cursor` as `cursor` for the next page.
- `get`, `label`, `adjudicate` and `release` need `item_id` (422 without it).
- `get` reads one claimed item by reference: its address, revision, set, the turns of
  its pinned revision, and the caller's label with its `label_version`. It never shows
  a mined decision. To the adjudicator it shows the item's adjudication, and while the
  item needs adjudication both labels, in `other_labels`.
- `label` stores the caller's gold decisions for one item: spans of its turns (or of its
  whole text when it has no turn map), the decision maker and owner as spans (a whole
  turn means its speaker), a due date, and pointers to where another item of the set
  states the same decision. The spans are checked against the pinned revision and each
  pointer against the set (422 `invalid_labels`, one line per problem in `lines`); a
  pointer may name an item not labelled yet. `revisions` names the revision each item
  the label is read from was read at, by item id, as `get` and `list` answer it: the
  item's own and that of every item a pointer names; one it does not name is a line of
  `invalid_labels`. A label replaces the caller's earlier one only when `if_version`
  names its version (409 `stale`), and only until the item's other label is in (409
  `both_labelled`): from then on only the adjudicator settles the item, so a labeller
  shown whether the two agree never rewrites theirs to match. A precision item is
  reviewed with `decision.review` instead (422 `review_in_queue`).
- `adjudicate` stores the item's final gold decisions, by the adjudicator of a set whose
  two labels of the item disagree (409 `not_disputed` when they agree), checked as a
  label is. A labeller who adjudicates, or an adjudicator who labels, is refused with
  403 `not_assigned`.
- `release` gives back the set holding the item, every item of it.

Two labels of an item agree when their decisions pair one to one by overlapping support,
and each pair names the same decision maker and owner, the same due date, and points to
the same other items. A span of an item's whole text counts the characters of the text a
read serves, without the passages reads leave out
([hidden text](../knowledge.md#hidden-text)). A span in a turn counts the stored text by
the turn map's offsets, with those passages read as blanks. A `knowledge.get` with
`include_hidden` serves those offsets as its turn ranges; a default read serves each
turn's range in its own `content`, where a passage inside the turn is left out, not
blanked. A name a span marks is read from that text, so none is read from a hidden passage, and a copy the reads withhold
holds no text here. An item's settled gold is its adjudication, else the first of two
labels that agree. Each item reads `claimed`, `labelled` (the caller's label is in),
`agreed`, `needs_adjudication`, `adjudicated`, `reviewed` (a decision a person's review
stands on) or `drifted`.

Every action but `release` reads the caller's sets again. A set with an item the
caller's read no longer admits is released whole, which voids the caller's labels in it,
and the item then answers 403 `not_assigned`, as any item the caller holds no claim on
does, so the refusal says nothing of its access list. A sampled document that moved past
its pinned revision is pinned again while no one labelled it, and reads `drifted` once
someone did, as does one a holder labelled at another revision than its pinned one (a
label written while another read pinned it again): it is out of every figure, and a
label or adjudication of it answers 409 `item_changed`. A sampled decision keeps the
revision it was mined from. A label or adjudication of an item, or with a pointer to
one, now pinned at another revision than its `revisions` names answers 409
`item_changed` too, whoever's read pinned it again, with each pinned revision by item in
`revisions`, since its spans were read in other text: read the item again and label it
at that revision. Every row an action writes names its item's address, and pinning an
item again or marking it drifted copies its row, with the person who drew it. So an
action that would write a row answers 409 `ERASURE_RUNNING` while an erasure of the
namespace or of the item's namespace, or for a copy of the person who drew it, runs or
has finished since the action began. A claim writes its copies and its claims in one
insert, so a claim refused this way claims nothing. A label holds spans, pointers and
dates, never an item's words. The labeller is the person the credential stands for; a
credential with no person behind it is refused with 403 `person_required`. Every other
suite operation that reads a suite back keeps the admin role. Each origin's progress
also counts the items a labeller holds, those both labellers labelled, and those the
set's adjudicator wrote an adjudication of, which still count if the two labels later
agree.

## Expiry, erasure and privacy removal

A task's rows expire 180 days after its draw. An erasure of a user removes the tasks they
drew, and their claims, labels and adjudications: the sets they held return to the pool.
An erasure of the namespace removes its tasks, and one of a mirror it reads through
removes the items drawn from the mirror, with their labels. A privacy removal of a
document deletes the rows pinned to its address, its claims and labels among them, and a
partial removal deletes the rows pinned to a removed revision only. A claim row names the
revision its item was pinned at when the claim was written, after the claim pinned a
moved item again, and keeps it when a later read pins the item again: a partial removal
of that revision takes the claim, and its holder keeps the set by their claims on its
other items, or holds it no more and may claim it again. The erasure census
counts the rows before and after.

`draw`, `close` and every labelling action answer 503 `rollout_incomplete` until every
live server runs the migration that adds the table: an older server's erasure and
privacy removal would miss it. `decision_sample`'s `get` answers throughout.

## Where to use it

- `knowledge.suites.decision_sample`
  ([reference](../../reference/operations/knowledge.md#knowledgesuitesdecision_sample)):
  over HTTP, an SDK, or `loom call knowledge.suites.decision_sample` with the namespace
  and the action; it is not offered over MCP.
- `knowledge.suites.decision_label`
  ([reference](../../reference/operations/knowledge.md#knowledgesuitesdecision_label)):
  over HTTP, an SDK, or `loom call knowledge.suites.decision_label` with the namespace
  and the action, under the labeller's own credential; it is not offered over MCP.
